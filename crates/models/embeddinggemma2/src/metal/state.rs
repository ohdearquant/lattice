//! The EmbeddingGemma 2 Metal state, with the kernels that its vision tower runs.

use metal::{
    Buffer, CommandQueue, ComputeCommandEncoderRef, ComputePipelineState, Device,
    MTLCommandBufferStatus, MTLGPUFamily, MTLSize,
};

use super::VisionTimings;
use super::text::{Input, TextState};
use crate::model::EmbeddingGemma2Model;
use crate::words::WordRows;
use lattice_inference_core::InferenceError;
use lattice_metal_runtime::{
    self as metal_runtime, BufferPolicy, ELEMENT_THREADS, UploadCopy, ZeroLengthPolicy, bind,
    element_dispatch, scalar,
};

#[cfg(all(test, target_os = "macos"))]
mod tests;
mod vision;

const COMMON_SHADERS: &str = metal_runtime::concat_msl!(
    metal_runtime::msl::RMS_REDUCE,
    metal_runtime::msl::FLASH_ATTENTION,
    crate::shaders::EMBEDDINGGEMMA2,
);
const ATTENTION_SHADER: &str = crate::shaders::EMBEDDINGGEMMA2_ATTENTION;
const VISION_SHADER: &str = crate::shaders::EMBEDDINGGEMMA2_VISION;
const GEMM_SG_SHADER: &str = crate::shaders::GEMM_F32_SG;
const ATTENTION_SG_SHADER: &str = crate::shaders::ATTENTION_SG_HD64;
const ATTENTION_ROWS: u64 = 8;
/// Threads of the simdgroup-matrix kernels: four simdgroups.
const MATRIX_THREADS: u64 = 128;
/// Query rows per threadgroup of the simdgroup-matrix attention kernel.
const MATRIX_ATTENTION_ROWS: u64 = 32;
const SIMD_WIDTH: u64 = 32;
/// Attention scaling of this model (queries are already normalized).
const ATTENTION_SCALE: f32 = 1.0;
/// Vision attention head width; its geometry does not change with the checkpoint.
const VISION_HEAD_DIM: usize = 64;

pub(super) fn invalid(message: impl Into<String>) -> InferenceError {
    InferenceError::InvalidInput(format!("embeddinggemma2 Metal: {}", message.into()))
}

pub(super) fn runtime(message: impl Into<String>) -> InferenceError {
    InferenceError::Inference(format!("embeddinggemma2 Metal: {}", message.into()))
}

fn gpu_seconds_or_zero(timing: Result<f64, InferenceError>) -> f64 {
    timing
        .map(|milliseconds| milliseconds / 1_000.0)
        .unwrap_or(0.0)
}

fn elements(name: &str, rows: usize, width: usize) -> Result<usize, InferenceError> {
    metal_runtime::elements(name, rows, width, invalid)
}

// ---------------------------------------------------------------------------
// Device context and buffers
// ---------------------------------------------------------------------------

/// The Metal device, its queue and the Objective-C selectors used to encode one command buffer.
struct Context {
    device: Device,
    queue: CommandQueue,
    command_buffer_selector: objc::runtime::Sel,
    compute_encoder_selector: objc::runtime::Sel,
}

impl Context {
    fn new() -> Result<Self, InferenceError> {
        let device =
            Device::system_default().ok_or_else(|| runtime("no Metal device available"))?;
        let queue_selector = objc::runtime::Sel::register("newCommandQueue");
        // SAFETY: newCommandQueue takes no arguments and returns a nullable owned
        // MTLCommandQueue. Check nil before transferring its +1 ownership to metal-rs.
        let queue = unsafe {
            let raw: *mut metal::MTLCommandQueue =
                objc::Message::send_message(&*device, queue_selector, ())
                    .map_err(|error| runtime(format!("queue creation failed: {error}")))?;
            if raw.is_null() {
                return Err(runtime("queue allocation failed"));
            }
            <CommandQueue as metal::foreign_types::ForeignType>::from_ptr(raw)
        };
        Ok(Self {
            device,
            queue,
            command_buffer_selector: objc::runtime::Sel::register("commandBuffer"),
            compute_encoder_selector: objc::runtime::Sel::register("computeCommandEncoder"),
        })
    }

    /// Encodes with `encode` into one command buffer and one compute encoder, submits it, waits for
    /// it and reports its GPU execution span in seconds. The encoder is always ended; a failed
    /// encode submits nothing.
    ///
    /// The two timestamps are the command buffer's own first-command start and last-command
    /// end, so the span excludes the host wait. It is zero when the driver reports no timestamps.
    fn run_timed(
        &self,
        encode: impl FnOnce(&ComputeCommandEncoderRef) -> Result<(), InferenceError>,
    ) -> Result<f64, InferenceError> {
        // Metal command buffers and encoders are autoreleased even on Rust worker threads.
        objc::rc::autoreleasepool(|| {
            // SAFETY: commandBuffer takes no arguments and returns a nullable,
            // autoreleased MTLCommandBuffer. The checked reference stays inside this
            // pool, which remains alive through command completion.
            let command = unsafe {
                let raw: *mut metal::MTLCommandBuffer =
                    objc::Message::send_message(&*self.queue, self.command_buffer_selector, ())
                        .map_err(|error| runtime(format!("command creation failed: {error}")))?;
                if raw.is_null() {
                    return Err(runtime("command buffer allocation failed"));
                }
                <metal::CommandBufferRef as metal::foreign_types::ForeignTypeRef>::from_ptr(raw)
            };
            // SAFETY: computeCommandEncoder takes no arguments and returns a
            // nullable autoreleased encoder for this command. Nil is rejected before
            // borrowing, and the reference cannot escape the enclosing pool.
            let encoder = unsafe {
                let raw: *mut metal::MTLComputeCommandEncoder =
                    objc::Message::send_message(command, self.compute_encoder_selector, ())
                        .map_err(|error| runtime(format!("encoder creation failed: {error}")))?;
                if raw.is_null() {
                    return Err(runtime("compute encoder allocation failed"));
                }
                <ComputeCommandEncoderRef as metal::foreign_types::ForeignTypeRef>::from_ptr(raw)
            };
            let encoded = encode(encoder);
            encoder.end_encoding();
            encoded?;
            command.commit();
            command.wait_until_completed();
            if command.status() != MTLCommandBufferStatus::Completed {
                return Err(runtime(format!(
                    "command buffer ended with {:?}",
                    command.status()
                )));
            }
            Ok(gpu_seconds_or_zero(
                metal_runtime::completed_command_buffer_gpu_ms(command),
            ))
        })
    }
}

const BUFFER_POLICY: BufferPolicy = BufferPolicy {
    zero_length: ZeroLengthPolicy::MinimumF32,
    invalid,
    runtime,
};

pub(super) fn allocate(
    device: &Device,
    count: usize,
    label: &str,
) -> Result<Buffer, InferenceError> {
    metal_runtime::allocate(device, count, label, BUFFER_POLICY)
}

pub(super) fn upload(
    device: &Device,
    values: &[f32],
    label: &str,
) -> Result<Buffer, InferenceError> {
    metal_runtime::upload(
        device,
        values,
        label,
        BUFFER_POLICY,
        UploadCopy::Checked(write_f32),
    )
}

/// A read-only `f32` view over the first `count` elements of a shared buffer, without a copy.
///
/// The caller must not hold the view across a GPU submission that reads or writes the buffer,
/// and must not take a second live view over the same buffer.
pub(super) fn as_f32(buffer: &Buffer, count: usize) -> Result<&[f32], InferenceError> {
    check_view_len(buffer, count)?;
    // SAFETY: the length check above proves the shared allocation holds at least count aligned,
    // initialized f32 elements, and the caller keeps every GPU submission off this buffer for the
    // lifetime of the view.
    Ok(unsafe { std::slice::from_raw_parts(buffer.contents().cast::<f32>(), count) })
}

/// Refuses a view of `count` elements over a buffer allocated shorter than that, in every build
/// profile, so a sizing mistake surfaces as an error instead of an out-of-bounds slice.
fn check_view_len(buffer: &Buffer, count: usize) -> Result<(), InferenceError> {
    let needed = count
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| runtime("shared buffer view length overflows"))?;
    let available = usize::try_from(buffer.length())
        .map_err(|_| runtime("shared buffer length does not fit in usize"))?;
    if available < needed {
        return Err(runtime(format!(
            "shared buffer holds {available} bytes, a view of {count} f32 elements needs {needed}"
        )));
    }
    Ok(())
}

/// Copies `values` to the start of a shared buffer. Callers pass a buffer allocated for at least
/// `values.len()` elements, with no GPU work in flight on it.
pub(super) fn write_f32(buffer: &Buffer, values: &[f32]) -> Result<(), InferenceError> {
    write_at(buffer, 0, values)
}

/// As [`write_f32`], starting at float `first`.
pub(super) fn write_at(
    buffer: &Buffer,
    first: usize,
    values: &[f32],
) -> Result<(), InferenceError> {
    let end = first
        .checked_add(values.len())
        .ok_or_else(|| runtime("shared buffer offset overflows"))?;
    check_view_len(buffer, end)?;
    let dst = buffer.contents().cast::<f32>().wrapping_add(first);
    // SAFETY: the allocation covers the aligned float range first..end. As for write_f32,
    // the buffer cannot alias the source and has no GPU work in flight.
    unsafe {
        std::ptr::copy_nonoverlapping(values.as_ptr(), dst, values.len());
    }
    Ok(())
}

/// Copies the first `count` elements of a shared buffer after its GPU work has completed.
#[cfg(all(test, target_os = "macos"))]
fn read_f32(buffer: &Buffer, count: usize) -> Result<Vec<f32>, InferenceError> {
    check_view_len(buffer, count)?;
    // SAFETY: the length check above proves the buffer holds at least count aligned f32
    // elements, initialized by the command that completed before this CPU read.
    Ok(unsafe { std::slice::from_raw_parts(buffer.contents().cast::<f32>(), count) }.to_vec())
}

// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct AttentionParams {
    seq_len: u32,
    heads: u32,
    kv_heads: u32,
    window: u32,
    use_window: u32,
    scale: f32,
    pad: [u32; 2],
}

struct Pipelines {
    matmul: ComputePipelineState,
    norm: ComputePipelineState,
    norm_noweight: ComputePipelineState,
    copy: ComputePipelineState,
    add: ComputePipelineState,
    gelu_mul: ComputePipelineState,
    vision_rope: ComputePipelineState,
    attention: Vec<(usize, ComputePipelineState)>,
    matrix: Option<MatrixPipelines>,
}

/// Simdgroup-matrix kernels for the vision tower: an f32 GEMM and bidirectional attention at head
/// width 64. Present only on devices of the Apple7 family or later whose shader compiler built
/// them (their source is guarded by `__METAL_VERSION__ >= 300`); otherwise the tower uses the
/// vector kernels.
struct MatrixPipelines {
    matmul: ComputePipelineState,
    attention_hd64: ComputePipelineState,
}

impl Pipelines {
    fn new(device: &Device, head_dims: &[usize]) -> Result<Self, InferenceError> {
        // The shared attention shader file also defines kernels for other models; its
        // geometry placeholders are given a valid dummy geometry, and none of those kernels
        // is dispatched here. Only matmul_bt, rms_norm, copy_buf and add_buf are used from it.
        let mut source = COMMON_SHADERS
            .replace("__FA_HEAD_DIM__", "128")
            .replace("__FA_GQA_GROUPS__", "1")
            .replace("__FUSED_C_HEAD_DIM__", "128")
            .replace("__FUSED_C_HALF_DIM__", "64")
            .replace("__FUSED_C_THREADS__", "64");
        for head_dim in head_dims {
            source.push_str(&ATTENTION_SHADER.replace("__HD__", &head_dim.to_string()));
        }
        source.push_str(VISION_SHADER);
        source.push_str(GEMM_SG_SHADER);
        source.push_str(ATTENTION_SG_SHADER);
        let library = metal_runtime::compile_library(device, &source, runtime)?;
        let make = |name: &str, threads: u64| -> Result<ComputePipelineState, InferenceError> {
            metal_runtime::make_pipeline(device, &library, name, threads, runtime)
        };
        let attention_threads = ATTENTION_ROWS * SIMD_WIDTH;
        let limits = device.max_threads_per_threadgroup();
        if limits.width < attention_threads.max(ELEMENT_THREADS) || limits.height < 16 {
            return Err(runtime(
                "device threadgroup dimensions cannot support the kernels",
            ));
        }
        let mut attention = Vec::with_capacity(head_dims.len());
        for &head_dim in head_dims {
            let pipeline = make(&format!("eg2_attention_hd{head_dim}"), attention_threads)?;
            if pipeline.thread_execution_width() != SIMD_WIDTH {
                return Err(runtime("attention requires a 32-lane SIMD execution width"));
            }
            attention.push((head_dim, pipeline));
        }
        let matrix = if device.supports_family(MTLGPUFamily::Apple7)
            && library.get_function("gemm_f32_sg", None).is_ok()
            && library.get_function("eg2_attention_sg_hd64", None).is_ok()
        {
            let attention_hd64 = make("eg2_attention_sg_hd64", MATRIX_THREADS)?;
            if attention_hd64.thread_execution_width() != SIMD_WIDTH {
                return Err(runtime("attention requires a 32-lane SIMD execution width"));
            }
            Some(MatrixPipelines {
                matmul: make("gemm_f32_sg", MATRIX_THREADS)?,
                attention_hd64,
            })
        } else {
            None
        };
        Ok(Self {
            matmul: make("matmul_bt", ELEMENT_THREADS)?,
            norm: make("rms_norm", ELEMENT_THREADS)?,
            norm_noweight: make("eg2_rms_norm_noweight", ELEMENT_THREADS)?,
            copy: make("copy_buf", ELEMENT_THREADS)?,
            add: make("add_buf", ELEMENT_THREADS)?,
            gelu_mul: make("eg2_gelu_mul", ELEMENT_THREADS)?,
            vision_rope: make("eg2_vision_axial_rope", ELEMENT_THREADS)?,
            attention,
            matrix,
        })
    }

    /// `c[m, n] = a[m, k] * b[n, k]^T`, with `b` starting `b_offset` bytes into its buffer.
    fn matmul(
        &self,
        enc: &ComputeCommandEncoderRef,
        a: &Buffer,
        b: &Buffer,
        b_offset: u64,
        c: &Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) {
        enc.set_compute_pipeline_state(&self.matmul);
        bind(enc, 0, a);
        enc.set_buffer(1, Some(b), b_offset);
        bind(enc, 2, c);
        scalar(enc, 3, &m);
        scalar(enc, 4, &n);
        scalar(enc, 5, &k);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(n).div_ceil(16), u64::from(m).div_ceil(16), 1),
            MTLSize::new(16, 16, 1),
        );
    }

    /// `c[m, n] = a[m, k] * b[n, k]^T` on simdgroup matrices where the device has them, else
    /// [`Self::matmul`]. The matrix kernel stages operands as float4, so it also needs `k` to be a
    /// multiple of 4 and the weight offset to be 16-byte aligned.
    fn matmul_matrix(
        &self,
        enc: &ComputeCommandEncoderRef,
        a: &Buffer,
        b: &Buffer,
        b_offset: u64,
        c: &Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) {
        let Some(matrix) = self
            .matrix
            .as_ref()
            .filter(|_| k.is_multiple_of(4) && b_offset.is_multiple_of(16))
        else {
            self.matmul(enc, a, b, b_offset, c, m, n, k);
            return;
        };
        enc.set_compute_pipeline_state(&matrix.matmul);
        bind(enc, 0, a);
        enc.set_buffer(1, Some(b), b_offset);
        bind(enc, 2, c);
        scalar(enc, 3, &m);
        scalar(enc, 4, &n);
        scalar(enc, 5, &k);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(n).div_ceil(32), u64::from(m).div_ceil(64), 1),
            MTLSize::new(32, 4, 1),
        );
    }

    /// Row-wise `x * rsqrt(mean(x^2) + eps) * weight` in place.
    fn norm(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        weight: &Buffer,
        rows: u32,
        width: u32,
        eps: f32,
    ) {
        enc.set_compute_pipeline_state(&self.norm);
        bind(enc, 0, x);
        bind(enc, 1, weight);
        scalar(enc, 2, &width);
        scalar(enc, 3, &rows);
        scalar(enc, 4, &eps);
        enc.dispatch_thread_groups(MTLSize::new(u64::from(rows), 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Row-wise `x * rsqrt(mean(x^2) + eps)` in place, with no learned weight.
    fn norm_noweight(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        rows: u32,
        width: u32,
        eps: f32,
    ) {
        enc.set_compute_pipeline_state(&self.norm_noweight);
        bind(enc, 0, x);
        scalar(enc, 1, &width);
        scalar(enc, 2, &rows);
        scalar(enc, 3, &eps);
        enc.dispatch_thread_groups(MTLSize::new(u64::from(rows), 1, 1), MTLSize::new(256, 1, 1));
    }

    fn copy(&self, enc: &ComputeCommandEncoderRef, src: &Buffer, dst: &Buffer, count: u32) {
        enc.set_compute_pipeline_state(&self.copy);
        bind(enc, 0, src);
        bind(enc, 1, dst);
        scalar(enc, 2, &count);
        element_dispatch(enc, count);
    }

    /// `dst += src`.
    fn add(&self, enc: &ComputeCommandEncoderRef, src: &Buffer, dst: &Buffer, count: u32) {
        enc.set_compute_pipeline_state(&self.add);
        bind(enc, 0, src);
        bind(enc, 1, dst);
        scalar(enc, 2, &count);
        element_dispatch(enc, count);
    }

    /// `gate = gelu_tanh(gate) * other`.
    fn gelu_mul(&self, enc: &ComputeCommandEncoderRef, gate: &Buffer, other: &Buffer, count: u32) {
        enc.set_compute_pipeline_state(&self.gelu_mul);
        bind(enc, 0, gate);
        bind(enc, 1, other);
        scalar(enc, 2, &count);
        element_dispatch(enc, count);
    }

    /// Axial (2-D) RoPE over `[tokens, heads, head_dim]`, with one `(x, y)` pair per token and a
    /// `head_dim / 2`-entry inverse-frequency table (the axis-0 block then the axis-1 block).
    fn vision_rope(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        positions: &Buffer,
        inv_freq: &Buffer,
        tokens: u32,
        heads: u32,
        head_dim: u32,
    ) {
        enc.set_compute_pipeline_state(&self.vision_rope);
        bind(enc, 0, x);
        bind(enc, 1, positions);
        bind(enc, 2, inv_freq);
        scalar(enc, 3, &tokens);
        scalar(enc, 4, &heads);
        scalar(enc, 5, &head_dim);
        element_dispatch(enc, tokens * heads * (head_dim / 2));
    }

    /// Bidirectional attention over `[seq, heads, head_dim]` queries and `[seq, kv_heads,
    /// head_dim]` keys and values.
    fn attention(
        &self,
        enc: &ComputeCommandEncoderRef,
        head_dim: usize,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        out: &Buffer,
        seq: u32,
        heads: u32,
        kv_heads: u32,
    ) -> Result<(), InferenceError> {
        let pipeline = self
            .attention
            .iter()
            .find_map(|(dim, pipeline)| (*dim == head_dim).then_some(pipeline))
            .ok_or_else(|| runtime(format!("no attention pipeline for head_dim {head_dim}")))?;
        let params = AttentionParams {
            seq_len: seq,
            heads,
            kv_heads,
            window: 0,
            use_window: 0,
            scale: ATTENTION_SCALE,
            pad: [0; 2],
        };
        enc.set_compute_pipeline_state(pipeline);
        bind(enc, 0, q);
        bind(enc, 1, k);
        bind(enc, 2, v);
        bind(enc, 3, out);
        scalar(enc, 4, &params);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(heads), u64::from(seq).div_ceil(ATTENTION_ROWS), 1),
            MTLSize::new(ATTENTION_ROWS * SIMD_WIDTH, 1, 1),
        );
        Ok(())
    }

    /// [`Self::attention`] on the simdgroup-matrix kernel when the device has it
    /// and the head width is 64; otherwise the vector kernel.
    fn attention_matrix(
        &self,
        enc: &ComputeCommandEncoderRef,
        head_dim: usize,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        out: &Buffer,
        seq: u32,
        heads: u32,
        kv_heads: u32,
    ) -> Result<(), InferenceError> {
        let Some(matrix) = self.matrix.as_ref().filter(|_| head_dim == VISION_HEAD_DIM) else {
            return self.attention(enc, head_dim, q, k, v, out, seq, heads, kv_heads);
        };
        let params = AttentionParams {
            seq_len: seq,
            heads,
            kv_heads,
            window: 0,
            use_window: 0,
            scale: ATTENTION_SCALE,
            pad: [0; 2],
        };
        enc.set_compute_pipeline_state(&matrix.attention_hd64);
        bind(enc, 0, q);
        bind(enc, 1, k);
        bind(enc, 2, v);
        bind(enc, 3, out);
        scalar(enc, 4, &params);
        enc.dispatch_thread_groups(
            MTLSize::new(
                u64::from(heads),
                u64::from(seq).div_ceil(MATRIX_ATTENTION_ROWS),
                1,
            ),
            MTLSize::new(MATRIX_THREADS, 1, 1),
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// The layers of one EmbeddingGemma 2 model on the GPU.
///
/// Create it from a loaded model with [`MetalEmbeddingGemma2State::new`] and use it only with that
/// model, through its methods whose names end in `_metal`. The text layers read the matrices of the
/// model in place, so a state adds little to its memory. They return the same bits as on the CPU,
/// but for a text of 256 to 2,048 tokens on a GPU with matrix units, as [`crate::metal`] says.
/// Input rows, the mean and normalization are computed on the host. On macOS, hold the machine
/// GPU lock for the whole call when measuring or testing.
pub struct MetalEmbeddingGemma2State {
    text: TextState,
    /// Built with the first image.
    vision: Option<Vision>,
}

struct Vision {
    ctx: Context,
    pipelines: Pipelines,
    tower: vision::MetalEmbeddingGemma2VisionState,
}

impl Vision {
    fn new(weights: &crate::vision::VisionWeights) -> Result<Self, InferenceError> {
        let ctx = Context::new()?;
        Ok(Self {
            pipelines: Pipelines::new(&ctx.device, &[VISION_HEAD_DIM])?,
            tower: vision::MetalEmbeddingGemma2VisionState::new(&ctx.device, weights)?,
            ctx,
        })
    }
}

impl MetalEmbeddingGemma2State {
    /// Prepares the text layers of a loaded model for the GPU.
    ///
    /// # Errors
    /// Returns an error when there is no Metal device or it cannot build the kernels.
    pub fn new(model: &EmbeddingGemma2Model) -> Result<Self, InferenceError> {
        Ok(Self {
            text: TextState::new(model.text_pass())?,
            vision: None,
        })
    }

    /// Runs the vision tower on the GPU for `prepared`, uploading its weights on first use.
    ///
    /// The patch embed, pooling and bridge stay on the host. `should_cancel` is polled between
    /// vision layers; a device failure returns an error and is never replayed on the host.
    pub(crate) fn vision_forward(
        &mut self,
        weights: &crate::vision::VisionWeights,
        prepared: &crate::image::PreparedImage,
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<(crate::vision::VisionStages, VisionTimings), InferenceError> {
        let Vision {
            ctx,
            pipelines,
            tower,
        } = match &mut self.vision {
            Some(vision) => vision,
            none => none.insert(Vision::new(weights)?),
        };
        if should_cancel() {
            return Err(InferenceError::Inference(
                "EmbeddingGemma 2 vision: cancelled before the patch embed".to_string(),
            ));
        }
        let patch = weights.patch_embed(prepared)?;
        let positions = prepared.positions();
        let (mut stages, timings) =
            tower.tower_forward(ctx, pipelines, weights, &patch, positions, should_cancel)?;
        if should_cancel() {
            return Err(InferenceError::Inference(
                "EmbeddingGemma 2 vision: cancelled before pooling".to_string(),
            ));
        }
        let (pooler_values, pooler_occupancy) = weights.pool(&stages.encoder, positions)?;
        let soft_rows = prepared.soft_rows();
        if pooler_values.len() != soft_rows * weights.config.hidden_size {
            return Err(InferenceError::Inference(
                "EmbeddingGemma 2 vision: pooled rows do not match the prepared soft-row count"
                    .to_string(),
            ));
        }
        let projected = weights.bridge(&pooler_values, soft_rows)?;
        stages.patch = patch;
        Ok((
            weights
                .finish_encoding(
                    stages,
                    pooler_values,
                    pooler_occupancy,
                    projected,
                    soft_rows,
                )
                .stages,
            timings,
        ))
    }

    /// Rejects a model other than the one this state was built from.
    pub(crate) fn check_model(&self, model: &EmbeddingGemma2Model) -> Result<(), InferenceError> {
        if self.text.runs(model.text_pass()) {
            return Ok(());
        }
        Err(invalid(
            "this state was built from a different model; build one per model",
        ))
    }

    /// For each text the sum of its output rows in their first `width` columns. `rows` holds the
    /// input rows of the texts back to back, and `lengths` how many each text has. Each text gets
    /// the bits it would get alone.
    ///
    /// The sums are returned only after every output value was checked to be finite. There is no CPU
    /// fallback.
    pub(crate) fn sums(
        &mut self,
        rows: &[f32],
        lengths: &[usize],
        width: usize,
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        self.text.sums(rows, lengths, width)
    }

    /// As [`Self::sums`], but one text alone of at least [`Self::quick_from`] tokens can differ from
    /// the CPU in its last bits.
    pub(crate) fn quick_sums(
        &mut self,
        rows: WordRows<'_>,
        lengths: &[usize],
        width: usize,
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        self.text.quick_sums(Input::Words(rows), lengths, width)
    }

    pub(crate) fn finish_text(&mut self, peak: usize) {
        self.text.finish_request(peak);
    }

    /// The least length of a text that is faster alone than in a pass with others.
    pub(crate) fn quick_from(&self) -> usize {
        self.text.quick_from()
    }

    /// Every output row of one text, `[tokens, embedding_dim]`, checked as in [`Self::sums`].
    pub(crate) fn states(&mut self, rows: WordRows<'_>) -> Result<Vec<f32>, InferenceError> {
        self.text.states(Input::Words(rows))
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn row_states(&mut self, rows: &[f32]) -> Result<Vec<f32>, InferenceError> {
        self.text.states(Input::Values(rows))
    }
}
