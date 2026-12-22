//! Direct Metal compute shader forward pass for Qwen3-Embedding-0.6B.
//!
//! Bypasses wgpu abstraction for lower per-dispatch overhead on Apple Silicon.
//! All buffers use `StorageModeShared` for zero-copy unified memory access.
//! The entire 28-layer forward pass is encoded into a single `MTLCommandBuffer`.

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
mod inner {
    use crate::QwenConfig;
    use crate::weight_loading::OwnedQwenWeights;
    use lattice_weights::aligned_f32::AlignedF32;
    use lattice_weights::{QwenLayerWeights, QwenWeights};
    use metal::*;

    // ---------------------------------------------------------------------------
    // MSL Compute Shaders
    // ---------------------------------------------------------------------------

    // #854: the shared RMS-norm reduction helper is assembled as a prefix
    // fragment ahead of the kernel bodies that call it (Metal requires the
    // callee be visible textually before its call sites in the same
    // translation unit).
    const MSL_TEMPLATE: &str = lattice_metal_runtime::concat_msl!(
        lattice_metal_runtime::msl::RMS_REDUCE,
        lattice_metal_runtime::msl::FLASH_ATTENTION,
        lattice_metal_runtime::msl::GEMM_F32_SG,
        lattice_metal_runtime::msl::GEMM_F32_SG_LIVE,
        include_str!("../shaders/packed.metal")
    );

    // ---------------------------------------------------------------------------
    // Weight and Activation Buffer Structs
    // ---------------------------------------------------------------------------

    struct MetalLayerWeights {
        q_proj_weight: WeightView,
        k_proj_weight: WeightView,
        v_proj_weight: WeightView,
        o_proj_weight: WeightView,
        q_norm_weight: Buffer,
        k_norm_weight: Buffer,
        input_layernorm_weight: Buffer,
        gate_proj_weight: WeightView,
        up_proj_weight: WeightView,
        down_proj_weight: WeightView,
        post_attention_layernorm_weight: Buffer,
    }

    /// A projection matrix bound at `offset` bytes into `buffer`.
    struct WeightView {
        buffer: Buffer,
        offset: u64,
    }

    impl WeightView {
        fn copied(device: &Device, data: &[f32], label: &str) -> Self {
            Self {
                buffer: make_buffer(device, data, label),
                offset: 0,
            }
        }

        #[cfg(test)]
        fn address(&self) -> usize {
            self.buffer.contents() as usize + self.offset as usize
        }
    }

    /// Params for fused QK-norm + RoPE kernel.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FusedQkNormRopeParams {
        seq_len: u32,
        q_heads: u32,
        k_heads: u32,
        q_stride: u32,
        k_stride: u32,
        eps: f32,
    }

    struct MetalActivations {
        hidden: Buffer,
        residual: Buffer,
        q: Buffer,
        k: Buffer,
        v: Buffer,
        attn_out: Buffer,
        gate: Buffer,
        up: Buffer,
        ffn_out: Buffer,
    }

    /// Configuration mirroring QwenConfig but with pre-computed derived values.
    #[derive(Clone)]
    struct Qwen3GpuConfig {
        hidden_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        intermediate_size: usize,
        rms_norm_eps: f32,
        q_dim: usize,
        kv_dim: usize,
        max_seq_len: usize,
        /// Debug-only layer limit (from METAL_LAYERS env var at init time).
        layer_limit: Option<usize>,
    }

    const FUSED_ATTENTION_SIMD_WIDTH: usize = 32;

    /// Validate model shape for Metal fused kernels and return the GQA group count.
    ///
    /// Enforces the exact head_dim required by the kernel's one-SIMD-lane-per-float4
    /// mapping, as well as nonzero and float4 divisibility checks, nonzero kv_heads,
    /// and q_heads divisible by kv_heads. Values are injected into the MSL source
    /// at compile time via `msl_source_for`.
    fn validate_fused_kernel_shape(config: &QwenConfig) -> Result<usize, String> {
        if config.head_dim == 0 {
            return Err("Metal fused attention requires nonzero head_dim".to_string());
        }
        if !config.head_dim.is_multiple_of(4) {
            return Err(format!(
                "Metal fused attention requires head_dim divisible by 4 (for float4 ops); got {}",
                config.head_dim
            ));
        }
        if config.head_dim / 4 != FUSED_ATTENTION_SIMD_WIDTH {
            let required_head_dim = 4 * FUSED_ATTENTION_SIMD_WIDTH;
            return Err(format!(
                "Metal fused attention supports head_dim={required_head_dim} only (one SIMD lane per float4, {FUSED_ATTENTION_SIMD_WIDTH} lanes); got {}",
                config.head_dim
            ));
        }
        if config.num_key_value_heads == 0 {
            return Err("Metal fused attention requires nonzero num_key_value_heads".to_string());
        }
        if !config
            .num_attention_heads
            .is_multiple_of(config.num_key_value_heads)
        {
            return Err(format!(
                "Metal fused attention requires num_attention_heads divisible by num_key_value_heads; got {}/{}",
                config.num_attention_heads, config.num_key_value_heads
            ));
        }
        let gqa_groups = config.num_attention_heads / config.num_key_value_heads;
        Ok(gqa_groups)
    }

    /// Produce MSL source with model-specific constants substituted in.
    ///
    /// Derived values injected:
    /// - `half_dim = head_dim / 2`  (RoPE rotation pairs, also threadgroup size)
    ///   `FA_HEAD_DIM4` is derived from `FA_HEAD_DIM` inside the MSL, not injected separately.
    fn msl_source_for(head_dim: usize, gqa_groups: usize) -> String {
        let half_dim = head_dim / 2;
        let threads = head_dim / 2;
        MSL_TEMPLATE
            .replace("__FA_HEAD_DIM__", &head_dim.to_string())
            .replace("__FA_GQA_GROUPS__", &gqa_groups.to_string())
            .replace("__FUSED_C_HEAD_DIM__", &head_dim.to_string())
            .replace("__FUSED_C_HALF_DIM__", &half_dim.to_string())
            .replace("__FUSED_C_THREADS__", &threads.to_string())
    }

    /// Rows of the output one `gemm_f32_sg` threadgroup covers (the kernel's `BM`).
    const MATRIX_ROW_TILE: u32 = 64;

    /// Largest row count `dispatch_matmul` sends to `gemm_f32_sg_live`, which skips the 8-row
    /// blocks past `m` and writes the same bits as `gemm_f32_sg`. Measured on an Apple M4 over the
    /// five Qwen3-Embedding-0.6B projection shapes: the short kernel is faster on every shape up to
    /// 16 rows and slower on most from 18, and 8 is the largest row count where it is at least 5%
    /// faster on every shape in every round (ADR-107 Amendment 2).
    const SHORT_MATRIX_KERNEL_MAX_ROWS: u32 = 8;

    /// Whether a projection over `m` rows runs on `gemm_f32_sg_live` rather than `gemm_f32_sg`.
    fn uses_short_matrix_kernel(m: u32) -> bool {
        m <= SHORT_MATRIX_KERNEL_MAX_ROWS
    }

    /// The simdgroup-matrix projection kernels, built together where the device has simdgroup
    /// matrices (Apple7 or later).
    struct MatrixMatmul {
        /// `gemm_f32_sg`.
        full: ComputePipelineState,
        /// `gemm_f32_sg_live`, dispatched at up to [`SHORT_MATRIX_KERNEL_MAX_ROWS`] rows.
        short: ComputePipelineState,
    }

    /// Encodes `c = a . b^T` on one of the [`MatrixMatmul`] kernels. Both take the same buffers
    /// and the same grid.
    #[allow(clippy::too_many_arguments)]
    fn encode_matrix_matmul(
        enc: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        a: &Buffer,
        b: &WeightView,
        c: &Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) {
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(a), 0);
        enc.set_buffer(1, Some(&b.buffer), b.offset);
        enc.set_buffer(2, Some(c), 0);
        enc.set_bytes(3, 4, &m as *const u32 as *const _);
        enc.set_bytes(4, 4, &n as *const u32 as *const _);
        enc.set_bytes(5, 4, &k as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(
                u64::from(n).div_ceil(32),
                u64::from(m).div_ceil(u64::from(MATRIX_ROW_TILE)),
                1,
            ),
            MTLSize::new(32, 4, 1),
        );
    }

    /// Direct Metal forward pass for Qwen3-Embedding.
    ///
    /// All weight buffers are persistent in unified memory (`StorageModeShared`).
    /// Activation buffers are pre-allocated for `max_seq_len`.
    /// A single `MTLCommandBuffer` encodes all 28 layers per forward call.
    pub struct MetalForwardPass {
        #[allow(dead_code)]
        // Device handle kept alive for GPU lifetime management (the MTLDevice must
        // outlive the command queue/pipelines it created). Not yet tracked by a
        // filed issue.
        device: Device,
        queue: CommandQueue,
        matmul_pipeline: ComputePipelineState,
        matrix_matmul: Option<MatrixMatmul>,
        rms_norm_pipeline: ComputePipelineState,
        fused_attention_pipeline: ComputePipelineState,
        fused_qk_norm_rope_pipeline: ComputePipelineState,
        fused_attention_segmented_pipeline: ComputePipelineState,
        fused_qk_norm_rope_segmented_pipeline: ComputePipelineState,
        silu_mul_pipeline: ComputePipelineState,
        copy_pipeline: ComputePipelineState,
        add_pipeline: ComputePipelineState,
        layer_weights: Vec<MetalLayerWeights>,
        final_norm_weight: Buffer,
        rope_cos: Buffer,
        rope_sin: Buffer,
        /// The first row of each row's sequence, `max_seq_len` u32 values, written by
        /// [`MetalForwardPass::forward_segments`].
        seg_start: Buffer,
        activations: MetalActivations,
        config: Qwen3GpuConfig,
        // Declared last, so it records only after every buffer above is released.
        #[cfg(test)]
        _drop_probe: crate::weight_loading::drop_log::Probe,
    }

    // Helper: create a Metal buffer from a float slice.
    fn make_buffer(device: &Device, data: &[f32], label: &str) -> Buffer {
        let byte_len = std::mem::size_of_val(data) as u64;
        let buf = device.new_buffer_with_data(
            data.as_ptr() as *const _,
            byte_len,
            MTLResourceOptions::StorageModeShared,
        );
        buf.set_label(label);
        buf
    }

    // Helper: create a zero-filled buffer of `num_floats` capacity.
    fn make_zero_buffer(device: &Device, num_floats: usize, label: &str) -> Buffer {
        let byte_len = (num_floats * std::mem::size_of::<f32>()) as u64;
        let buf = device.new_buffer(byte_len, MTLResourceOptions::StorageModeShared);
        buf.set_label(label);
        buf
    }

    /// Wrap `storage` in a shared buffer over the same memory, without copying it.
    ///
    /// # Safety
    ///
    /// `storage` must stay alive, and unwritten, until the returned buffer and
    /// every clone of it have been released.
    unsafe fn no_copy_buffer(
        device: &Device,
        storage: &AlignedF32,
        label: &str,
    ) -> Result<Buffer, String> {
        let ptr = storage.as_ptr();
        let bytes = storage.allocation_bytes() as u64;
        // SAFETY: forwarded from this function's contract.
        let buf = unsafe { wrap_no_copy(device, ptr.cast(), bytes, label)? };
        if buf.contents().cast::<f32>().cast_const() != ptr {
            return Err(format!("Metal did not wrap {label} in place"));
        }
        Ok(buf)
    }

    /// `newBufferWithBytesNoCopy:length:options:deallocator:` with no deallocator.
    ///
    /// Metal answers nil for memory it cannot wrap, and metal-rs's `Buffer` is
    /// non-null, so the message is sent raw and nil becomes an error before any
    /// `Buffer` exists.
    ///
    /// # Safety
    ///
    /// The `bytes` bytes at `ptr` must stay alive, and unwritten, until the
    /// returned buffer and every clone of it have been released.
    unsafe fn wrap_no_copy(
        device: &Device,
        ptr: *const std::ffi::c_void,
        bytes: u64,
        label: &str,
    ) -> Result<Buffer, String> {
        if bytes > device.max_buffer_length() {
            return Err(format!(
                "{label} ({bytes} bytes) exceeds the device buffer capacity"
            ));
        }
        let selector =
            objc::runtime::Sel::register("newBufferWithBytesNoCopy:length:options:deallocator:");
        // SAFETY: the selector takes a pointer, an NSUInteger length, resource
        // options and a nullable block, and returns a nullable owned object; the
        // raw return keeps nil until it is checked.
        let raw: *mut MTLBuffer = unsafe {
            objc::Message::send_message(
                &**device,
                selector,
                (
                    ptr,
                    bytes,
                    MTLResourceOptions::StorageModeShared,
                    std::ptr::null::<std::ffi::c_void>(),
                ),
            )
        }
        .map_err(|error| format!("{label} wrap message failed: {error}"))?;
        if raw.is_null() {
            return Err(format!(
                "Metal refused to wrap the {bytes} bytes of {label} in place"
            ));
        }
        // SAFETY: Metal returned a non-null owned (+1) MTLBuffer; ownership moves
        // to `Buffer` exactly once, paired with its release on drop.
        let buf = unsafe { <Buffer as metal::foreign_types::ForeignType>::from_ptr(raw) };
        if buf.length() != bytes {
            return Err(format!(
                "Metal did not wrap the {bytes} bytes of {label} in place"
            ));
        }
        buf.set_label(label);
        Ok(buf)
    }

    /// One layer's weights: `projections` in q, k, v, o, gate, up, down order,
    /// and copies of the layer's norm vectors.
    fn layer_weights(
        device: &Device,
        i: usize,
        lw: &QwenLayerWeights<'_>,
        projections: [WeightView; 7],
    ) -> MetalLayerWeights {
        let [q, k, v, o, gate, up, down] = projections;
        MetalLayerWeights {
            q_proj_weight: q,
            k_proj_weight: k,
            v_proj_weight: v,
            o_proj_weight: o,
            q_norm_weight: make_buffer(device, lw.q_norm_weight.data, &format!("L{i}.q_norm")),
            k_norm_weight: make_buffer(device, lw.k_norm_weight.data, &format!("L{i}.k_norm")),
            input_layernorm_weight: make_buffer(
                device,
                lw.input_layernorm_weight.data,
                &format!("L{i}.in_norm"),
            ),
            gate_proj_weight: gate,
            up_proj_weight: up,
            down_proj_weight: down,
            post_attention_layernorm_weight: make_buffer(
                device,
                lw.post_attention_layernorm_weight.data,
                &format!("L{i}.post_norm"),
            ),
        }
    }

    // Helper: ceil-divide.
    fn div_ceil(a: u64, b: u64) -> u64 {
        a.div_ceil(b)
    }

    impl MetalForwardPass {
        /// Whether this instance executes every configured transformer layer.
        #[doc(hidden)]
        pub fn executes_all_layers(&self) -> bool {
            self.config
                .layer_limit
                .is_none_or(|limit| limit >= self.config.num_hidden_layers)
        }

        /// Each layer's seven projection addresses as the GPU binds them, q to down.
        #[cfg(test)]
        fn projection_addresses(&self) -> Vec<[usize; 7]> {
            self.layer_weights
                .iter()
                .map(|lw| {
                    [
                        &lw.q_proj_weight,
                        &lw.k_proj_weight,
                        &lw.v_proj_weight,
                        &lw.o_proj_weight,
                        &lw.gate_proj_weight,
                        &lw.up_proj_weight,
                        &lw.down_proj_weight,
                    ]
                    .map(WeightView::address)
                })
                .collect()
        }

        /// Create from CPU weights, copying every weight into unified memory buffers.
        ///
        /// `max_seq_len` caps the pre-allocated activation buffer size.
        /// For embedding workloads, 512 is typically sufficient.
        pub fn new(
            config: &QwenConfig,
            weights: &QwenWeights<'_>,
            max_seq_len: usize,
        ) -> Result<Self, String> {
            let mut pass = Self::without_layers(config, weights, max_seq_len)?;
            for (i, lw) in weights.layers.iter().enumerate() {
                let device = &pass.device;
                let projections = [
                    WeightView::copied(device, lw.q_proj_weight.data, &format!("L{i}.q_proj")),
                    WeightView::copied(device, lw.k_proj_weight.data, &format!("L{i}.k_proj")),
                    WeightView::copied(device, lw.v_proj_weight.data, &format!("L{i}.v_proj")),
                    WeightView::copied(device, lw.o_proj_weight.data, &format!("L{i}.o_proj")),
                    WeightView::copied(device, lw.gate_proj_weight.data, &format!("L{i}.gate")),
                    WeightView::copied(device, lw.up_proj_weight.data, &format!("L{i}.up")),
                    WeightView::copied(device, lw.down_proj_weight.data, &format!("L{i}.down")),
                ];
                pass.layer_weights
                    .push(layer_weights(device, i, lw, projections));
            }
            Ok(pass)
        }

        /// Create over the owner's page-aligned projection storage without copying it.
        ///
        /// Each layer's fused Q/K/V storage is one buffer that Q, K and V bind at
        /// their row offsets, and fused gate/up is one buffer the same way; O and
        /// down are one buffer each. Norm vectors and RoPE tables are copied.
        ///
        /// # Safety
        ///
        /// Every forward reads `owner`'s projection memory through the returned
        /// pass. The caller keeps `owner` alive, and does not write its tensors,
        /// until the pass is dropped.
        pub(crate) unsafe fn with_owned_weights(
            config: &QwenConfig,
            owner: &OwnedQwenWeights,
            max_seq_len: usize,
        ) -> Result<Self, String> {
            let weights = owner.assemble_borrowed_weights();
            let projections = owner.layer_projections();
            if projections.len() != config.num_hidden_layers {
                return Err(format!(
                    "weight owner holds {} layers where the config has {}",
                    projections.len(),
                    config.num_hidden_layers
                ));
            }
            let hidden = config.hidden_size;
            let q_len = config.q_dim() * hidden;
            let kv_len = config.kv_dim() * hidden;
            let ffn_len = config.intermediate_size * hidden;
            let f32_bytes = std::mem::size_of::<f32>() as u64;

            let mut pass = Self::without_layers(config, &weights, max_seq_len)?;
            for (i, (lw, p)) in weights.layers.iter().zip(&projections).enumerate() {
                let lengths = [p.qkv.len(), p.o.len(), p.gate_up.len(), p.down.len()];
                let expected = [q_len + 2 * kv_len, q_len, 2 * ffn_len, ffn_len];
                if lengths != expected {
                    return Err(format!(
                        "layer {i} projection lengths {lengths:?} do not match the config's {expected:?}"
                    ));
                }
                let device = &pass.device;
                // SAFETY: the caller keeps `owner` alive and unwritten until the pass is dropped.
                let (qkv, o, gate_up, down) = unsafe {
                    (
                        no_copy_buffer(device, p.qkv, &format!("L{i}.qkv"))?,
                        no_copy_buffer(device, p.o, &format!("L{i}.o_proj"))?,
                        no_copy_buffer(device, p.gate_up, &format!("L{i}.gate_up"))?,
                        no_copy_buffer(device, p.down, &format!("L{i}.down"))?,
                    )
                };
                let projections = [
                    WeightView {
                        buffer: qkv.clone(),
                        offset: 0,
                    },
                    WeightView {
                        buffer: qkv.clone(),
                        offset: q_len as u64 * f32_bytes,
                    },
                    WeightView {
                        buffer: qkv,
                        offset: (q_len + kv_len) as u64 * f32_bytes,
                    },
                    WeightView {
                        buffer: o,
                        offset: 0,
                    },
                    WeightView {
                        buffer: gate_up.clone(),
                        offset: 0,
                    },
                    WeightView {
                        buffer: gate_up,
                        offset: ffn_len as u64 * f32_bytes,
                    },
                    WeightView {
                        buffer: down,
                        offset: 0,
                    },
                ];
                pass.layer_weights
                    .push(layer_weights(device, i, lw, projections));
            }
            Ok(pass)
        }

        /// Everything but the per-layer weights, which the caller pushes in layer order.
        fn without_layers(
            config: &QwenConfig,
            weights: &QwenWeights<'_>,
            max_seq_len: usize,
        ) -> Result<Self, String> {
            let device =
                Device::system_default().ok_or_else(|| "No Metal device found".to_string())?;

            tracing::info!(
                name = device.name(),
                "Metal GPU initialized for Qwen3 forward pass"
            );

            let queue = device.new_command_queue();

            // Validate model shape and extract GQA group count before shader compilation.
            let gqa_groups = validate_fused_kernel_shape(config)?;

            // Compile shaders with model-specific constants substituted in.
            let opts = CompileOptions::new();
            let msl = msl_source_for(config.head_dim, gqa_groups);
            let library = device
                .new_library_with_source(&msl, &opts)
                .map_err(|e| format!("Metal shader compilation failed: {e}"))?;

            let make_pipeline = |name: &str| -> Result<ComputePipelineState, String> {
                let func = library
                    .get_function(name, None)
                    .map_err(|e| format!("function '{name}' not found: {e}"))?;
                device
                    .new_compute_pipeline_state_with_function(&func)
                    .map_err(|e| format!("pipeline for '{name}' failed: {e}"))
            };

            let matmul_pipeline = make_pipeline("matmul_bt")?;
            let matrix_matmul = if device.supports_family(MTLGPUFamily::Apple7)
                && library.get_function("gemm_f32_sg", None).is_ok()
                && library.get_function("gemm_f32_sg_live", None).is_ok()
            {
                Some(MatrixMatmul {
                    full: make_pipeline("gemm_f32_sg")?,
                    short: make_pipeline("gemm_f32_sg_live")?,
                })
            } else {
                None
            };
            let rms_norm_pipeline = make_pipeline("rms_norm")?;
            let fused_attention_pipeline = make_pipeline("fused_attention")?;
            let fused_qk_norm_rope_pipeline = make_pipeline("fused_qk_norm_rope")?;
            let fused_attention_segmented_pipeline = make_pipeline("fused_attention_segmented")?;
            let fused_qk_norm_rope_segmented_pipeline =
                make_pipeline("fused_qk_norm_rope_segmented")?;
            let silu_mul_pipeline = make_pipeline("silu_mul")?;
            let copy_pipeline = make_pipeline("copy_buf")?;
            let add_pipeline = make_pipeline("add_buf")?;

            let q_dim = config.q_dim();
            let kv_dim = config.kv_dim();
            // Read METAL_LAYERS env var once at init (not per-forward).
            let layer_limit = std::env::var("METAL_LAYERS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok());

            let gpu_config = Qwen3GpuConfig {
                hidden_size: config.hidden_size,
                num_hidden_layers: config.num_hidden_layers,
                num_attention_heads: config.num_attention_heads,
                num_key_value_heads: config.num_key_value_heads,
                head_dim: config.head_dim,
                intermediate_size: config.intermediate_size,
                rms_norm_eps: config.rms_norm_eps,
                q_dim,
                kv_dim,
                max_seq_len,
                layer_limit,
            };

            let final_norm_weight = make_buffer(&device, weights.norm_weight.data, "final_norm");

            // Build and upload RoPE tables.
            let rope_max = max_seq_len.min(config.max_position_embeddings);
            let (cos_data, sin_data) =
                build_rope_flat(config.head_dim, rope_max, config.rope_theta);
            let rope_cos = make_buffer(&device, &cos_data, "rope_cos");
            let rope_sin = make_buffer(&device, &sin_data, "rope_sin");

            // Allocate activation buffers for max_seq_len.
            let s = max_seq_len;
            // A u32 per row; zeroed f32 storage is zeroed u32 storage of the same size.
            let seg_start = make_zero_buffer(&device, s, "seg_start");
            let activations = MetalActivations {
                hidden: make_zero_buffer(&device, s * config.hidden_size, "act_hidden"),
                residual: make_zero_buffer(&device, s * config.hidden_size, "act_residual"),
                q: make_zero_buffer(&device, s * q_dim, "act_q"),
                k: make_zero_buffer(&device, s * kv_dim, "act_k"),
                v: make_zero_buffer(&device, s * kv_dim, "act_v"),
                attn_out: make_zero_buffer(&device, s * q_dim, "act_attn_out"),
                gate: make_zero_buffer(&device, s * config.intermediate_size, "act_gate"),
                up: make_zero_buffer(&device, s * config.intermediate_size, "act_up"),
                ffn_out: make_zero_buffer(&device, s * config.hidden_size, "act_ffn_out"),
            };

            Ok(Self {
                device,
                queue,
                matmul_pipeline,
                matrix_matmul,
                rms_norm_pipeline,
                fused_attention_pipeline,
                fused_qk_norm_rope_pipeline,
                fused_attention_segmented_pipeline,
                fused_qk_norm_rope_segmented_pipeline,
                silu_mul_pipeline,
                copy_pipeline,
                add_pipeline,
                layer_weights: Vec::with_capacity(config.num_hidden_layers),
                final_norm_weight,
                rope_cos,
                rope_sin,
                seg_start,
                activations,
                config: gpu_config,
                #[cfg(test)]
                _drop_probe: crate::weight_loading::drop_log::Probe(
                    crate::weight_loading::drop_log::METAL_PASS,
                ),
            })
        }

        /// Run the forward pass on GPU.
        ///
        /// `hidden_input` is `[seq_len, hidden_size]` — the result of CPU embedding gather.
        /// Returns `[seq_len, hidden_size]` hidden states after all transformer layers + final norm.
        ///
        /// Takes `&mut self` because activation buffers are written via unified memory pointers.
        pub fn forward(
            &mut self,
            hidden_input: &[f32],
            seq_len: usize,
        ) -> Result<Vec<f32>, String> {
            objc::rc::autoreleasepool(|| self.forward_dispatch(hidden_input, seq_len, false))
        }

        /// Run the forward pass over `segments.len()` sequences packed back to back in
        /// `hidden_input`, `segments[i]` rows each. RoPE positions restart at each
        /// sequence and attention never crosses from one sequence into another, so
        /// each sequence's rows match a [`Self::forward`] of that sequence alone up to
        /// the order of floating-point sums.
        pub fn forward_segments(
            &mut self,
            hidden_input: &[f32],
            segments: &[usize],
        ) -> Result<Vec<f32>, String> {
            if segments.is_empty() || segments.contains(&0) {
                return Err("every packed sequence needs at least one row".to_string());
            }
            let seq_len = segments
                .iter()
                .try_fold(0usize, |total, &len| total.checked_add(len))
                .ok_or_else(|| "the packed sequence lengths overflow".to_string())?;
            if seq_len > self.config.max_seq_len {
                return Err(format!(
                    "seq_len {seq_len} out of range [1, {}]",
                    self.config.max_seq_len
                ));
            }
            // SAFETY: `seg_start` is a StorageModeShared buffer of `max_seq_len` u32
            // slots, `seq_len <= max_seq_len`, and `&mut self` gives exclusive access;
            // no command buffer reads it outside `forward_dispatch`, which waits for
            // completion before returning.
            unsafe {
                let dst = self.seg_start.contents() as *mut u32;
                let mut row = 0usize;
                for &len in segments {
                    for offset in 0..len {
                        *dst.add(row + offset) = row as u32;
                    }
                    row += len;
                }
            }
            objc::rc::autoreleasepool(|| self.forward_dispatch(hidden_input, seq_len, true))
        }

        /// The most rows one forward pass takes.
        pub fn max_seq_len(&self) -> usize {
            self.config.max_seq_len
        }

        // lattice#1630: same autorelease contract as the Qwen3.5 engine's dispatch paths
        // (lattice#1584) — `new_command_buffer` returns a borrowed reference to an
        // autoreleased, unretained object that survives until the calling thread's
        // outermost pool drains. `forward` above pools the single command buffer this
        // dispatch creates for the whole 28-layer pass; the readback below copies the
        // result into an owned `Vec<f32>` before the pool closes, so nothing Metal-owned
        // escapes it.
        fn forward_dispatch(
            &mut self,
            hidden_input: &[f32],
            seq_len: usize,
            segmented: bool,
        ) -> Result<Vec<f32>, String> {
            let hidden = self.config.hidden_size;
            if seq_len == 0 || seq_len > self.config.max_seq_len {
                return Err(format!(
                    "seq_len {seq_len} out of range [1, {}]",
                    self.config.max_seq_len
                ));
            }
            if hidden_input.len() != seq_len * hidden {
                return Err(format!(
                    "hidden_input length {} != seq_len({seq_len}) * hidden_size({hidden})",
                    hidden_input.len()
                ));
            }

            let cfg = &self.config;
            let q_dim = cfg.q_dim as u32;
            let kv_dim = cfg.kv_dim as u32;
            let num_heads = cfg.num_attention_heads as u32;
            let num_kv_heads = cfg.num_key_value_heads as u32;
            let hidden_u = cfg.hidden_size as u32;
            let inter_u = cfg.intermediate_size as u32;
            let seq_u = seq_len as u32;
            let eps = cfg.rms_norm_eps;
            let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

            let hidden_elems = (seq_len * hidden) as u32;
            let inter_elems = (seq_len * cfg.intermediate_size) as u32;

            // SAFETY: `self.activations.hidden` is a Metal buffer with StorageModeShared,
            // giving us a CPU-accessible pointer to GPU-visible unified memory. We have
            // exclusive access through `&mut self`, and the buffer was allocated with at
            // least `max_seq_len * hidden_size` f32s in `new()`.
            unsafe {
                let dst = self.activations.hidden.contents() as *mut f32;
                std::ptr::copy_nonoverlapping(hidden_input.as_ptr(), dst, hidden_input.len());
            }

            let cmd = self.queue.new_command_buffer();

            let layer_limit = cfg.layer_limit.unwrap_or(cfg.num_hidden_layers);

            for layer_idx in 0..layer_limit.min(cfg.num_hidden_layers) {
                let lw = &self.layer_weights[layer_idx];
                let enc = cmd.new_compute_command_encoder();

                // 1. Copy hidden -> residual
                self.dispatch_copy(
                    enc,
                    &self.activations.hidden,
                    &self.activations.residual,
                    hidden_elems,
                );

                // 2. Input LayerNorm (in-place on hidden)
                self.dispatch_rms_norm(
                    enc,
                    &self.activations.hidden,
                    &lw.input_layernorm_weight,
                    hidden_u,
                    seq_u,
                    eps,
                );

                // 3-5. Q/K/V projections
                self.dispatch_matmul(
                    enc,
                    &self.activations.hidden,
                    &lw.q_proj_weight,
                    &self.activations.q,
                    seq_u,
                    q_dim,
                    hidden_u,
                );
                self.dispatch_matmul(
                    enc,
                    &self.activations.hidden,
                    &lw.k_proj_weight,
                    &self.activations.k,
                    seq_u,
                    kv_dim,
                    hidden_u,
                );
                self.dispatch_matmul(
                    enc,
                    &self.activations.hidden,
                    &lw.v_proj_weight,
                    &self.activations.v,
                    seq_u,
                    kv_dim,
                    hidden_u,
                );
                // 6-9. Fused QK-norm + RoPE (4 dispatches → 1)
                self.dispatch_fused_qk_norm_rope(
                    enc,
                    seq_u,
                    num_heads,
                    num_kv_heads,
                    q_dim,
                    kv_dim,
                    eps,
                    &lw.q_norm_weight,
                    &lw.k_norm_weight,
                    segmented,
                );

                // 10-12. Fused attention: Q@K^T + causal softmax + scores@V
                // Replaces 3 separate dispatches with 1 fused kernel.
                // Online softmax in registers, no global scores buffer.
                self.dispatch_fused_attention(
                    enc,
                    seq_u,
                    q_dim,
                    kv_dim,
                    num_kv_heads,
                    scale,
                    segmented,
                );

                // 13. O projection
                self.dispatch_matmul(
                    enc,
                    &self.activations.attn_out,
                    &lw.o_proj_weight,
                    &self.activations.hidden,
                    seq_u,
                    hidden_u,
                    q_dim,
                );

                // 14. Add residual: hidden += residual
                self.dispatch_add(
                    enc,
                    &self.activations.residual,
                    &self.activations.hidden,
                    hidden_elems,
                );

                // 15. Copy hidden -> residual (for FFN residual)
                self.dispatch_copy(
                    enc,
                    &self.activations.hidden,
                    &self.activations.residual,
                    hidden_elems,
                );

                // 16. Post-attention LayerNorm (in-place on hidden)
                self.dispatch_rms_norm(
                    enc,
                    &self.activations.hidden,
                    &lw.post_attention_layernorm_weight,
                    hidden_u,
                    seq_u,
                    eps,
                );

                // 17. Gate projection
                self.dispatch_matmul(
                    enc,
                    &self.activations.hidden,
                    &lw.gate_proj_weight,
                    &self.activations.gate,
                    seq_u,
                    inter_u,
                    hidden_u,
                );
                // 18. Up projection
                self.dispatch_matmul(
                    enc,
                    &self.activations.hidden,
                    &lw.up_proj_weight,
                    &self.activations.up,
                    seq_u,
                    inter_u,
                    hidden_u,
                );
                // 19. Fused SiLU(gate) * up -> gate
                self.dispatch_silu_mul(enc, inter_elems);
                // 20. Down projection
                self.dispatch_matmul(
                    enc,
                    &self.activations.gate,
                    &lw.down_proj_weight,
                    &self.activations.ffn_out,
                    seq_u,
                    hidden_u,
                    inter_u,
                );

                // 21. hidden = residual + ffn_out
                // Copy residual to hidden, then add ffn_out.
                self.dispatch_copy(
                    enc,
                    &self.activations.residual,
                    &self.activations.hidden,
                    hidden_elems,
                );
                self.dispatch_add(
                    enc,
                    &self.activations.ffn_out,
                    &self.activations.hidden,
                    hidden_elems,
                );

                enc.end_encoding();
            }

            // Final RMSNorm.
            {
                let enc = cmd.new_compute_command_encoder();
                self.dispatch_rms_norm(
                    enc,
                    &self.activations.hidden,
                    &self.final_norm_weight,
                    hidden_u,
                    seq_u,
                    eps,
                );
                enc.end_encoding();
            }

            // Submit and wait.
            cmd.commit();
            cmd.wait_until_completed();

            // SAFETY: Read back from the same unified memory buffer we wrote to above.
            // The GPU command buffer has completed (wait_until_completed), so the data
            // is coherent. Buffer size >= max_seq_len * hidden_size from allocation.
            let out_len = seq_len * hidden;
            let mut output = vec![0.0f32; out_len];
            // SAFETY: out_len is within the allocated hidden activation buffer and
            // output has the same number of f32 slots.
            unsafe {
                let src = self.activations.hidden.contents() as *const f32;
                std::ptr::copy_nonoverlapping(src, output.as_mut_ptr(), out_len);
            }
            Ok(output)
        }

        // -----------------------------------------------------------------------
        // Dispatch helpers
        // -----------------------------------------------------------------------

        fn dispatch_matmul(
            &self,
            enc: &ComputeCommandEncoderRef,
            a: &Buffer,
            b: &WeightView,
            c: &Buffer,
            m: u32,
            n: u32,
            k: u32,
        ) {
            // The simdgroup-matrix kernels stage operands as float4, so they need k to be a
            // multiple of 4 and a 16-byte aligned weight offset. Whether they run depends on the
            // device and the weight only. Which of the two runs depends on m, and they write the
            // same bits: `gemm_f32_sg_live` skips the 8-row blocks past m and computes every
            // written element from the same staged operands in the same order as `gemm_f32_sg`. So a sequence gets the same arithmetic whether it runs alone or
            // packed with others (ADR-107 Amendment 2).
            if let Some(matrix) = self
                .matrix_matmul
                .as_ref()
                .filter(|_| k.is_multiple_of(4) && b.offset.is_multiple_of(16))
            {
                let pipeline = if uses_short_matrix_kernel(m) {
                    &matrix.short
                } else {
                    &matrix.full
                };
                encode_matrix_matmul(enc, pipeline, a, b, c, m, n, k);
                return;
            }
            enc.set_compute_pipeline_state(&self.matmul_pipeline);
            enc.set_buffer(0, Some(a), 0);
            enc.set_buffer(1, Some(&b.buffer), b.offset);
            enc.set_buffer(2, Some(c), 0);
            enc.set_bytes(3, 4, &m as *const u32 as *const _);
            enc.set_bytes(4, 4, &n as *const u32 as *const _);
            enc.set_bytes(5, 4, &k as *const u32 as *const _);
            // Must use dispatch_thread_groups (not dispatch_threads) because
            // the tiled GEMM needs ALL threads in each threadgroup to fill the
            // shared tA/tB tiles. dispatch_threads creates non-uniform TGs at
            // edges, leaving tB partially uninitialized.
            let tile = 16u64;
            enc.dispatch_thread_groups(
                MTLSize::new((n as u64).div_ceil(tile), (m as u64).div_ceil(tile), 1),
                MTLSize::new(tile, tile, 1),
            );
        }

        /// Fused QK-norm + RoPE: replaces 4 dispatches (Q-norm, K-norm, RoPE-Q, RoPE-K) with 1.
        #[allow(clippy::too_many_arguments)]
        fn dispatch_fused_qk_norm_rope(
            &self,
            enc: &ComputeCommandEncoderRef,
            seq_len: u32,
            num_heads: u32,
            num_kv_heads: u32,
            q_dim: u32,
            kv_dim: u32,
            eps: f32,
            q_norm_weight: &Buffer,
            k_norm_weight: &Buffer,
            segmented: bool,
        ) {
            let params = FusedQkNormRopeParams {
                seq_len,
                q_heads: num_heads,
                k_heads: num_kv_heads,
                q_stride: q_dim,
                k_stride: kv_dim,
                eps,
            };

            enc.set_compute_pipeline_state(if segmented {
                &self.fused_qk_norm_rope_segmented_pipeline
            } else {
                &self.fused_qk_norm_rope_pipeline
            });
            if segmented {
                enc.set_buffer(7, Some(&self.seg_start), 0);
            }
            enc.set_buffer(0, Some(&self.activations.q), 0);
            enc.set_buffer(1, Some(&self.activations.k), 0);
            enc.set_buffer(2, Some(q_norm_weight), 0);
            enc.set_buffer(3, Some(k_norm_weight), 0);
            enc.set_buffer(4, Some(&self.rope_cos), 0);
            enc.set_buffer(5, Some(&self.rope_sin), 0);
            enc.set_bytes(
                6,
                std::mem::size_of::<FusedQkNormRopeParams>() as u64,
                &params as *const FusedQkNormRopeParams as *const std::ffi::c_void,
            );

            // Grid: (seq_len, max(q_heads, k_heads), 2)
            // z=0 for Q, z=1 for K. Kernel guards against head >= head_count.
            let max_heads = num_heads.max(num_kv_heads);
            let grid = MTLSize::new(seq_len as u64, max_heads as u64, 2);
            let tg = MTLSize::new(64, 1, 1);
            enc.dispatch_thread_groups(grid, tg);
        }

        fn dispatch_rms_norm(
            &self,
            enc: &ComputeCommandEncoderRef,
            x: &Buffer,
            gamma: &Buffer,
            row_len: u32,
            num_rows: u32,
            eps: f32,
        ) {
            enc.set_compute_pipeline_state(&self.rms_norm_pipeline);
            enc.set_buffer(0, Some(x), 0);
            enc.set_buffer(1, Some(gamma), 0);
            enc.set_bytes(2, 4, &row_len as *const u32 as *const _);
            enc.set_bytes(3, 4, &num_rows as *const u32 as *const _);
            enc.set_bytes(4, 4, &eps as *const f32 as *const _);

            // One threadgroup per row. Shader uses threadgroup_position_in_grid
            // as the row index and thread_position_in_threadgroup for strided access.
            let wg = 256u64;
            let grid = MTLSize::new(num_rows as u64, 1, 1);
            let tg = MTLSize::new(wg, 1, 1);
            enc.dispatch_thread_groups(grid, tg);
        }

        /// Fused attention: Q@K^T + causal softmax + scores@V in one kernel.
        /// Eliminates the global scores buffer. Online softmax in registers.
        #[allow(clippy::too_many_arguments)]
        fn dispatch_fused_attention(
            &self,
            enc: &ComputeCommandEncoderRef,
            seq_len: u32,
            q_dim: u32,
            kv_dim: u32,
            num_kv_heads: u32,
            scale: f32,
            segmented: bool,
        ) {
            if seq_len == 0 {
                return;
            }

            #[repr(C)]
            struct Params {
                seq_len: u32,
                q_dim4: u32,
                kv_dim4: u32,
                num_kv_heads: u32,
                scale: f32,
                _pad0: u32,
                _pad1: u32,
                _pad2: u32,
            }

            let params = Params {
                seq_len,
                q_dim4: q_dim / 4,
                kv_dim4: kv_dim / 4,
                num_kv_heads,
                scale,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };

            const TILE_Q: u32 = 4;
            let gqa_groups: u32 =
                (self.config.num_attention_heads / self.config.num_key_value_heads) as u32;
            const SIMD_WIDTH: u32 = 32;
            let threads_per_tg: u64 = (TILE_Q * gqa_groups * SIMD_WIDTH) as u64;

            let q_blocks = div_ceil(seq_len as u64, TILE_Q as u64);

            enc.set_compute_pipeline_state(if segmented {
                &self.fused_attention_segmented_pipeline
            } else {
                &self.fused_attention_pipeline
            });
            if segmented {
                enc.set_buffer(5, Some(&self.seg_start), 0);
            }
            enc.set_buffer(0, Some(&self.activations.q), 0);
            enc.set_buffer(1, Some(&self.activations.k), 0);
            enc.set_buffer(2, Some(&self.activations.v), 0);
            enc.set_buffer(3, Some(&self.activations.attn_out), 0);
            enc.set_bytes(
                4,
                std::mem::size_of::<Params>() as u64,
                &params as *const Params as *const _,
            );

            // 2D grid: x = kv_head, y = query block
            let tg_count = MTLSize::new(num_kv_heads as u64, q_blocks, 1);
            let tg_size = MTLSize::new(threads_per_tg, 1, 1);
            enc.dispatch_thread_groups(tg_count, tg_size);
        }

        fn dispatch_silu_mul(&self, enc: &ComputeCommandEncoderRef, count: u32) {
            enc.set_compute_pipeline_state(&self.silu_mul_pipeline);
            enc.set_buffer(0, Some(&self.activations.gate), 0);
            enc.set_buffer(1, Some(&self.activations.up), 0);
            enc.set_bytes(2, 4, &count as *const u32 as *const _);

            let wg = 256u64;
            let grid = MTLSize::new(div_ceil(count as u64, wg) * wg, 1, 1);
            let tg = MTLSize::new(wg, 1, 1);
            enc.dispatch_threads(grid, tg);
        }

        fn dispatch_copy(
            &self,
            enc: &ComputeCommandEncoderRef,
            src: &Buffer,
            dst: &Buffer,
            count: u32,
        ) {
            enc.set_compute_pipeline_state(&self.copy_pipeline);
            enc.set_buffer(0, Some(src), 0);
            enc.set_buffer(1, Some(dst), 0);
            enc.set_bytes(2, 4, &count as *const u32 as *const _);

            let wg = 256u64;
            let grid = MTLSize::new(div_ceil(count as u64, wg) * wg, 1, 1);
            let tg = MTLSize::new(wg, 1, 1);
            enc.dispatch_threads(grid, tg);
        }

        fn dispatch_add(
            &self,
            enc: &ComputeCommandEncoderRef,
            src: &Buffer,
            dst: &Buffer,
            count: u32,
        ) {
            enc.set_compute_pipeline_state(&self.add_pipeline);
            enc.set_buffer(0, Some(src), 0);
            enc.set_buffer(1, Some(dst), 0);
            enc.set_bytes(2, 4, &count as *const u32 as *const _);

            let wg = 256u64;
            let grid = MTLSize::new(div_ceil(count as u64, wg) * wg, 1, 1);
            let tg = MTLSize::new(wg, 1, 1);
            enc.dispatch_threads(grid, tg);
        }
    }

    /// Build flat cos/sin RoPE tables: [max_seq_len * half_dim] each.
    fn build_rope_flat(head_dim: usize, max_seq_len: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
        let half_dim = head_dim / 2;
        let mut cos = Vec::with_capacity(max_seq_len * half_dim);
        let mut sin = Vec::with_capacity(max_seq_len * half_dim);

        for pos in 0..max_seq_len {
            for i in 0..half_dim {
                let freq = 1.0 / theta.powf(2.0 * i as f64 / head_dim as f64);
                let angle = pos as f64 * freq;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }

        (cos, sin)
    }

    /// An owner read through the loader's own path, for tests that build a pass over it.
    #[cfg(test)]
    pub(crate) mod test_fixtures {
        use crate::QwenConfig;
        use crate::weight_loading::{OwnedQwenWeights, read_owned_weights};
        use lattice_inference_core::InferenceError;
        use lattice_weights::TensorSource;
        use std::collections::HashMap;

        /// Two layers at the one head_dim the fused attention kernel accepts.
        pub(crate) fn config() -> QwenConfig {
            QwenConfig {
                vocab_size: 8,
                hidden_size: 32,
                num_hidden_layers: 2,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 128,
                intermediate_size: 48,
                max_position_embeddings: 32,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
            }
        }

        struct MemorySource(HashMap<String, (Vec<f32>, Vec<usize>)>);

        impl crate::weight_loading::ProjectionSource for MemorySource {}

        impl TensorSource for MemorySource {
            fn has_tensor(&mut self, name: &str) -> Result<bool, InferenceError> {
                Ok(self.0.contains_key(name))
            }

            fn tensor_shape(&mut self, name: &str) -> Result<Option<Vec<usize>>, InferenceError> {
                Ok(self.0.get(name).map(|(_, shape)| shape.clone()))
            }

            fn get_f32_tensor_owned(
                &mut self,
                name: &str,
            ) -> Result<(Vec<f32>, Vec<usize>), InferenceError> {
                self.0
                    .remove(name)
                    .ok_or_else(|| InferenceError::MissingTensor(name.to_string()))
            }
        }

        /// Seeded values for every tensor of `config`; norm vectors are positive.
        pub(crate) fn owned_weights(config: &QwenConfig, seed: u64) -> OwnedQwenWeights {
            let mut state = seed;
            let mut values = |len: usize, positive: bool| -> Vec<f32> {
                (0..len)
                    .map(|_| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let x = ((state >> 32) as u32 as f32 / u32::MAX as f32 - 0.5) * 0.2;
                        if positive { 0.5 + x.abs() } else { x }
                    })
                    .collect()
            };
            let hidden = config.hidden_size;
            let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
            let ffn = config.intermediate_size;
            let mut tensors = HashMap::new();
            let mut put = |name: String, shape: Vec<usize>, positive: bool| {
                let len = shape.iter().product();
                tensors.insert(name, (values(len, positive), shape));
            };
            put(
                "embed_tokens.weight".into(),
                vec![config.vocab_size, hidden],
                false,
            );
            put("norm.weight".into(), vec![hidden], true);
            for i in 0..config.num_hidden_layers {
                let p = format!("layers.{i}");
                put(
                    format!("{p}.self_attn.q_proj.weight"),
                    vec![q_dim, hidden],
                    false,
                );
                put(
                    format!("{p}.self_attn.k_proj.weight"),
                    vec![kv_dim, hidden],
                    false,
                );
                put(
                    format!("{p}.self_attn.v_proj.weight"),
                    vec![kv_dim, hidden],
                    false,
                );
                put(
                    format!("{p}.self_attn.o_proj.weight"),
                    vec![hidden, q_dim],
                    false,
                );
                put(
                    format!("{p}.self_attn.q_norm.weight"),
                    vec![config.head_dim],
                    true,
                );
                put(
                    format!("{p}.self_attn.k_norm.weight"),
                    vec![config.head_dim],
                    true,
                );
                put(format!("{p}.input_layernorm.weight"), vec![hidden], true);
                put(
                    format!("{p}.mlp.gate_proj.weight"),
                    vec![ffn, hidden],
                    false,
                );
                put(format!("{p}.mlp.up_proj.weight"), vec![ffn, hidden], false);
                put(
                    format!("{p}.mlp.down_proj.weight"),
                    vec![hidden, ffn],
                    false,
                );
                put(
                    format!("{p}.post_attention_layernorm.weight"),
                    vec![hidden],
                    true,
                );
            }
            read_owned_weights(
                &mut MemorySource(tensors),
                config.num_hidden_layers,
                hidden,
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
                ffn,
            )
            .expect("fixture tensors match the config")
            .0
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use lattice_metal_runtime::measurement::gpu_test_lock;
        use lattice_weights::{QwenLayerWeights, Tensor1D, Tensor2D};

        fn pass_or_skip(
            context: &str,
            pass: Result<MetalForwardPass, String>,
        ) -> Option<MetalForwardPass> {
            match pass {
                Ok(pass) => Some(pass),
                Err(err) => {
                    let enforce = std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_some();
                    assert!(
                        !enforce,
                        "LATTICE_METAL_TEST_ENFORCE=1 but pass construction failed ({context}): {err}"
                    );
                    eprintln!(
                        "[METAL_TEST_SKIP] context={context} reason=forward_pass_construct_failed \
                         error={err}"
                    );
                    None
                }
            }
        }

        /// A nil answer from Metal comes back as an error, never as a buffer. An
        /// empty region is a request Metal answers with nil.
        #[test]
        fn wrap_turns_a_nil_answer_into_an_error() {
            let _lock = gpu_test_lock();
            let Some(device) = metal_test_device("no_copy_wrap_nil") else {
                return;
            };
            let storage = AlignedF32::zeroed(4096).expect("one page");
            // SAFETY: `storage` outlives both calls; the second buffer is released
            // before it.
            let (empty, page) = unsafe {
                (
                    wrap_no_copy(&device, storage.as_ptr().cast(), 0, "empty"),
                    wrap_no_copy(&device, storage.as_ptr().cast(), 16 * 1024, "page"),
                )
            };
            match empty {
                Err(err) => assert!(err.starts_with("Metal refused to wrap"), "{err}"),
                Ok(_) => panic!("an empty region is not a buffer"),
            }
            assert_eq!(page.err(), None);
        }

        /// The owner-backed pass binds every projection at the owner's own memory;
        /// the copying pass, the control, binds none of them there.
        #[test]
        fn owned_weights_pass_binds_every_projection_at_the_owner_memory() {
            let _lock = gpu_test_lock();
            let context = "owned_weights_no_copy_witness";
            let Some(_device) = metal_test_device(context) else {
                return;
            };
            let config = test_fixtures::config();
            let owner = test_fixtures::owned_weights(&config, 0x0DDB_A11C);
            let weights = owner.assemble_borrowed_weights();
            let expected: Vec<[usize; 7]> = weights
                .layers
                .iter()
                .map(|lw| {
                    [
                        lw.q_proj_weight.data,
                        lw.k_proj_weight.data,
                        lw.v_proj_weight.data,
                        lw.o_proj_weight.data,
                        lw.gate_proj_weight.data,
                        lw.up_proj_weight.data,
                        lw.down_proj_weight.data,
                    ]
                    .map(|data| data.as_ptr() as usize)
                })
                .collect();
            assert_eq!(expected.len(), config.num_hidden_layers);

            // SAFETY: `owner` is declared before the pass, so it is dropped after it.
            let owned = unsafe { MetalForwardPass::with_owned_weights(&config, &owner, 8) };
            let Some(owned) = pass_or_skip(context, owned) else {
                return;
            };
            assert_eq!(owned.projection_addresses(), expected);

            let Some(copied) = pass_or_skip(context, MetalForwardPass::new(&config, &weights, 8))
            else {
                return;
            };
            for (layer, addresses) in copied.projection_addresses().iter().enumerate() {
                for (slot, address) in addresses.iter().enumerate() {
                    assert_ne!(*address, expected[layer][slot], "layer {layer} slot {slot}");
                }
            }
        }

        /// Binding the owner in place computes the same bits as copying it.
        #[test]
        fn owned_weights_pass_matches_the_copying_pass_bit_for_bit() {
            let _lock = gpu_test_lock();
            let context = "owned_weights_no_copy_parity";
            let Some(_device) = metal_test_device(context) else {
                return;
            };
            let config = test_fixtures::config();
            let owner = test_fixtures::owned_weights(&config, 0x5EED_0B0E);
            let weights = owner.assemble_borrowed_weights();
            let seq_len = 5;
            let hidden_input: Vec<f32> = (0..seq_len * config.hidden_size)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 100.0)
                .collect();

            let Some(mut copied) =
                pass_or_skip(context, MetalForwardPass::new(&config, &weights, 8))
            else {
                return;
            };
            // SAFETY: `owner` is declared before the pass, so it is dropped after it.
            let owned = unsafe { MetalForwardPass::with_owned_weights(&config, &owner, 8) };
            let Some(mut owned) = pass_or_skip(context, owned) else {
                return;
            };
            let expected = copied
                .forward(&hidden_input, seq_len)
                .expect("copying pass forward");
            let actual = owned
                .forward(&hidden_input, seq_len)
                .expect("owner-backed pass forward");
            assert!(expected.iter().all(|v| v.is_finite()));
            assert!(expected.iter().any(|v| *v != 0.0));
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&actual), bits(&expected));
        }

        /// Each sequence packed into one pass computes the rows it computes alone; the
        /// same rows run as one sequence, the control, do not.
        #[test]
        fn packed_sequences_match_each_sequence_run_alone() {
            let _lock = gpu_test_lock();
            let context = "packed_sequences_parity";
            let Some(_device) = metal_test_device(context) else {
                return;
            };
            let config = test_fixtures::config();
            let owner = test_fixtures::owned_weights(&config, 0x9AC4_ED01);
            let weights = owner.assemble_borrowed_weights();
            let Some(mut pass) =
                pass_or_skip(context, MetalForwardPass::new(&config, &weights, 32))
            else {
                return;
            };
            let hidden = config.hidden_size;
            let segments = [5usize, 3, 6, 1];
            let rows: usize = segments.iter().sum();
            let hidden_input: Vec<f32> = (0..rows * hidden)
                .map(|i| ((i * 53 % 97) as f32 - 48.0) / 64.0)
                .collect();

            let packed = pass
                .forward_segments(&hidden_input, &segments)
                .expect("packed forward");
            let joined = pass.forward(&hidden_input, rows).expect("joined forward");
            assert_eq!(packed.len(), rows * hidden);
            assert!(packed.iter().all(|v| v.is_finite()));

            let mut start = 0;
            for (index, &len) in segments.iter().enumerate() {
                let range = start * hidden..(start + len) * hidden;
                let alone = pass
                    .forward(&hidden_input[range.clone()], len)
                    .expect("forward alone");
                for (position, (a, b)) in packed[range.clone()].iter().zip(&alone).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-5 * (1.0 + b.abs()),
                        "segment {index} value {position}: packed {a} alone {b}"
                    );
                }
                if index > 0 {
                    let gap = joined[range.clone()]
                        .iter()
                        .zip(&alone)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        gap > 1e-3,
                        "segment {index}: one sequence matched alone, gap {gap}"
                    );
                }
                start += len;
            }
        }

        /// A sequence that starts on a key-tile boundary walks the same tiles packed as
        /// alone, so with its positions restarted its rows are the same bits.
        #[test]
        fn a_tile_aligned_packed_sequence_matches_alone_bit_for_bit() {
            let _lock = gpu_test_lock();
            let context = "packed_sequences_tile_aligned";
            let Some(_device) = metal_test_device(context) else {
                return;
            };
            let config = test_fixtures::config();
            let owner = test_fixtures::owned_weights(&config, 0x9AC4_ED03);
            let weights = owner.assemble_borrowed_weights();
            let Some(mut pass) =
                pass_or_skip(context, MetalForwardPass::new(&config, &weights, 32))
            else {
                return;
            };
            let hidden = config.hidden_size;
            let hidden_input: Vec<f32> = (0..21 * hidden)
                .map(|i| ((i * 29 % 89) as f32 - 44.0) / 48.0)
                .collect();
            let packed = pass
                .forward_segments(&hidden_input, &[16, 5])
                .expect("packed forward");
            let alone = pass
                .forward(&hidden_input[16 * hidden..], 5)
                .expect("forward alone");
            assert!(alone.iter().any(|v| *v != 0.0));
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&packed[16 * hidden..]), bits(&alone));
        }

        /// A packed pass refuses an empty list, an empty sequence and more rows than it holds.
        #[test]
        fn packed_forward_refuses_empty_and_oversized_lists() {
            let _lock = gpu_test_lock();
            let context = "packed_sequences_refusal";
            let Some(_device) = metal_test_device(context) else {
                return;
            };
            let config = test_fixtures::config();
            let owner = test_fixtures::owned_weights(&config, 0x9AC4_ED02);
            let weights = owner.assemble_borrowed_weights();
            let Some(mut pass) = pass_or_skip(context, MetalForwardPass::new(&config, &weights, 8))
            else {
                return;
            };
            let hidden_input = vec![0.25f32; 9 * config.hidden_size];
            for segments in [&[][..], &[2, 0][..], &[5, 4][..]] {
                assert!(
                    pass.forward_segments(&hidden_input, segments).is_err(),
                    "{segments:?}"
                );
            }
            assert!(
                pass.forward_segments(&hidden_input[..8 * config.hidden_size], &[5, 3])
                    .is_ok()
            );
        }

        /// `c = a . w^T` through [`MetalForwardPass::dispatch_matmul`].
        fn run_matmul(
            pass: &MetalForwardPass,
            a: &[f32],
            w: &[f32],
            m: usize,
            n: usize,
            k: usize,
        ) -> Vec<f32> {
            let a_buf = make_buffer(&pass.device, a, "test_a");
            let w_view = WeightView::copied(&pass.device, w, "test_w");
            let c_buf = make_zero_buffer(&pass.device, m * n, "test_c");
            let cb = pass.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            pass.dispatch_matmul(enc, &a_buf, &w_view, &c_buf, m as u32, n as u32, k as u32);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            // SAFETY: `c_buf` holds `m * n` f32 values and the command buffer has completed.
            unsafe { std::slice::from_raw_parts(c_buf.contents() as *const f32, m * n) }.to_vec()
        }

        fn seeded(seed: u64, len: usize) -> Vec<f32> {
            let mut state = seed;
            (0..len)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                })
                .collect()
        }

        /// The projection matmul matches an f64 reference on every row and column, on
        /// partial tiles in both dimensions and on the `k % 4 != 0` fallback, and a row's
        /// bits do not depend on its position among the rows. Devices with simdgroup
        /// matrices run the matrix kernel here.
        #[test]
        fn projection_matmul_matches_reference_and_is_row_position_independent() {
            let _lock = gpu_test_lock();
            let context = "projection_matmul";
            let Some(device) = metal_test_device(context) else {
                return;
            };
            let config = test_fixtures::config();
            let owner = test_fixtures::owned_weights(&config, 0x0A7E_5EED);
            let weights = owner.assemble_borrowed_weights();
            let Some(pass) = pass_or_skip(context, MetalForwardPass::new(&config, &weights, 8))
            else {
                return;
            };
            assert_eq!(
                pass.matrix_matmul.is_some(),
                device.supports_family(MTLGPUFamily::Apple7)
            );
            for (m, n, k) in [(3, 48, 32), (70, 40, 32), (21, 33, 68), (5, 17, 30)] {
                let a = seeded(0x1000 + m as u64, m * k);
                let w = seeded(0x2000 + n as u64, n * k);
                let c = run_matmul(&pass, &a, &w, m, n, k);
                for row in 0..m {
                    for col in 0..n {
                        let want: f64 = (0..k)
                            .map(|i| f64::from(a[row * k + i]) * f64::from(w[col * k + i]))
                            .sum();
                        let got = f64::from(c[row * n + col]);
                        assert!(
                            (got - want).abs() <= 1e-5 * (1.0 + want.abs()),
                            "m={m} n={n} k={k} row={row} col={col}: {got} vs {want}"
                        );
                    }
                }
            }
            let (n, k) = (40, 32);
            let w = seeded(0x3000, n * k);
            let alone_rows = seeded(0x4000, 5 * k);
            let alone = run_matmul(&pass, &alone_rows, &w, 5, n, k);
            let mut packed_rows = seeded(0x5000, 70 * k);
            for start in [16, 60] {
                packed_rows[start * k..(start + 5) * k].copy_from_slice(&alone_rows);
            }
            let packed = run_matmul(&pass, &packed_rows, &w, 70, n, k);
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            for start in [16, 60] {
                assert_eq!(
                    bits(&packed[start * n..(start + 5) * n]),
                    bits(&alone),
                    "rows at {start}"
                );
            }
        }

        /// `dispatch_matmul` sends up to [`SHORT_MATRIX_KERNEL_MAX_ROWS`] rows, and no more, to
        /// `gemm_f32_sg_live`.
        #[test]
        fn short_matrix_kernel_dispatch_stops_at_its_row_limit() {
            assert!(uses_short_matrix_kernel(1));
            assert!(uses_short_matrix_kernel(SHORT_MATRIX_KERNEL_MAX_ROWS));
            assert!(!uses_short_matrix_kernel(SHORT_MATRIX_KERNEL_MAX_ROWS + 1));
            assert!(!uses_short_matrix_kernel(MATRIX_ROW_TILE));
        }

        /// `gemm_f32_sg_live` writes the same bits as `gemm_f32_sg` at every row count from 1 to
        /// 65 and at 127, 128, 129 and 532, on the q and down projection shapes of
        /// Qwen3-Embedding-0.6B. `dispatch_matmul` picks between the two by row count, so this
        /// equality is what keeps a sequence's result the same whether it runs alone or packed
        /// with others (ADR-107 Amendment 2).
        #[test]
        fn short_matrix_kernel_matches_the_full_kernel_bit_for_bit() {
            let _lock = gpu_test_lock();
            let context = "short_matrix_kernel";
            if metal_test_device(context).is_none() {
                return;
            }
            let config = test_fixtures::config();
            let owner = test_fixtures::owned_weights(&config, 0x0A7E_5EED);
            let weights = owner.assemble_borrowed_weights();
            let Some(pass) = pass_or_skip(context, MetalForwardPass::new(&config, &weights, 8))
            else {
                return;
            };
            let Some(matrix) = pass.matrix_matmul.as_ref() else {
                eprintln!("[METAL_TEST_SKIP] context={context} reason=no_simdgroup_matrices");
                return;
            };
            let rows: Vec<usize> = (1..=65).chain([127, 128, 129, 532]).collect();
            let max_rows = 532;
            for (n, k) in [(2048, 1024), (1024, 3072)] {
                let a_all = seeded(0x6000 + k as u64, max_rows * k);
                let w = seeded(0x7000 + n as u64, n * k);
                let w_view = WeightView::copied(&pass.device, &w, "test_w");
                for &m in &rows {
                    let a_buf = make_buffer(&pass.device, &a_all[..m * k], "test_a");
                    let run = |pipeline: &ComputePipelineState| {
                        let c_buf = make_zero_buffer(&pass.device, m * n, "test_c");
                        let cb = pass.queue.new_command_buffer();
                        let enc = cb.new_compute_command_encoder();
                        let (m, n, k) = (m as u32, n as u32, k as u32);
                        encode_matrix_matmul(enc, pipeline, &a_buf, &w_view, &c_buf, m, n, k);
                        enc.end_encoding();
                        cb.commit();
                        cb.wait_until_completed();
                        let len = (m * n) as usize;
                        // SAFETY: `c_buf` holds `m * n` f32 values and the command buffer has
                        // completed.
                        unsafe { std::slice::from_raw_parts(c_buf.contents() as *const f32, len) }
                            .to_vec()
                    };
                    let full = run(&matrix.full);
                    let short = run(&matrix.short);
                    let differing = full
                        .iter()
                        .zip(&short)
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    assert_eq!(
                        differing,
                        0,
                        "n={n} k={k} m={m}: {differing} of {} elements differ",
                        m * n
                    );
                }
            }
        }

        #[test]
        fn validate_fused_kernel_shape_rejects_head_dim_other_than_128() {
            let mut config = QwenConfig {
                vocab_size: 8,
                hidden_size: 32,
                num_hidden_layers: 1,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 128,
                intermediate_size: 48,
                max_position_embeddings: 32,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
            };
            assert_eq!(validate_fused_kernel_shape(&config), Ok(2));

            for head_dim in [64, 256] {
                config.head_dim = head_dim;
                let err = validate_fused_kernel_shape(&config).unwrap_err();
                assert!(err.contains("head_dim=128"), "{err}");
                assert!(err.contains(&head_dim.to_string()), "{err}");
            }
        }

        /// ADR-066 D3.1 / ADR-080 C1 (PR #794): a capability-gated
        /// Metal test must report a distinct skip or fail closed when
        /// `LATTICE_METAL_TEST_ENFORCE=1` is set, never silently early-return `ok` —
        /// otherwise a runner that loses its Metal device (or never had one) greens every
        /// gate that depends on this module without ever executing the Metal path.
        /// Mirrors the `forward::metal_qwen35` enforce convention already used by the Q4
        /// and grammar fail-closed CI steps.
        fn metal_test_device(context: &str) -> Option<Device> {
            match Device::system_default() {
                Some(device) => Some(device),
                None => {
                    let enforce = std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_some();
                    assert!(
                        !enforce,
                        "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device present ({context})"
                    );
                    eprintln!("[METAL_TEST_SKIP] context={context} reason=no_metal_device");
                    None
                }
            }
        }

        /// Guards the `flash_attention.metal` extraction: the file loaded via
        /// `include_str!` and run through `msl_source_for`'s token substitution must
        /// still produce a complete, compilable shader library. Mutation-sensitive —
        /// corrupting the `.metal` file or dropping a `.replace()` fails this test.
        #[test]
        fn msl_template_assembles_and_compiles() {
            // Representative Qwen3-Embedding dims (head_dim=128, gqa_groups=2).
            let msl = msl_source_for(128, 2);
            // Every injected placeholder must be substituted — no token may leak into MSL.
            // `__METAL_VERSION__` is the compiler's own macro, read by the matrix GEMM's guard.
            assert!(
                !msl.replace("__METAL_VERSION__", "").contains("__"),
                "unsubstituted placeholder token remains in assembled MSL"
            );
            // Compile the assembled shader and confirm every pipeline function resolves.
            // Fails closed under LATTICE_METAL_TEST_ENFORCE=1 if no Metal device is present
            // (see `metal_test_device`); otherwise reports a distinct skip.
            let Some(device) = metal_test_device("msl_template_assembles_and_compiles") else {
                return;
            };
            let opts = CompileOptions::new();
            let library = device
                .new_library_with_source(&msl, &opts)
                .expect("assembled flash_attention.metal must compile");
            for name in [
                "matmul_bt",
                "rms_norm",
                "fused_attention",
                "fused_qk_norm_rope",
                "fused_attention_segmented",
                "fused_qk_norm_rope_segmented",
                "silu_mul",
                "copy_buf",
                "add_buf",
            ] {
                library
                    .get_function(name, None)
                    .unwrap_or_else(|e| panic!("kernel '{name}' missing from library: {e}"));
            }
            if device.supports_family(MTLGPUFamily::Apple7) {
                for name in ["gemm_f32_sg", "gemm_f32_sg_live"] {
                    library
                        .get_function(name, None)
                        .unwrap_or_else(|e| panic!("kernel '{name}' missing from library: {e}"));
                }
            }
            // ADR-080 C1 (#791): attn_scores/attn_softmax/attn_context were dead
            // code (no `make_pipeline` call referenced them, and the dead
            // `attn_softmax` carried the same multiply-through-zero fail-open
            // defect as #789) and were deleted from the shader source. Guard
            // against silently resurrecting them.
            for dead_name in ["attn_scores", "attn_softmax", "attn_context"] {
                assert!(
                    library.get_function(dead_name, None).is_err(),
                    "'{dead_name}' should have been deleted as dead code (ADR-080 C1, #791) \
                     but is present in the assembled MSL"
                );
            }
        }

        /// #854: guards against a reintroduced manual copy of the RMS-norm
        /// reduction tree. `rms_norm` must be the sole call site of the shared
        /// `rms_inv_from_local_sum` helper in the assembled `flash_attention.metal`
        /// translation unit (one definition + one caller).
        #[test]
        fn flash_attention_rms_norm_uses_shared_reduction_helper() {
            let msl = msl_source_for(128, 2);
            let helper_occurrences = msl.matches("rms_inv_from_local_sum(").count();
            assert_eq!(
                helper_occurrences, 2,
                "expected 1 definition (rms_reduce.metal fragment) + 1 call site \
                 (rms_norm) in the assembled flash_attention.metal, got {helper_occurrences}"
            );
            let inline_leftover = msl.matches("shared[lid] = local_sum;").count();
            assert_eq!(
                inline_leftover, 1,
                "expected exactly one occurrence, inside rms_inv_from_local_sum's own \
                 body; any additional occurrence is a reintroduced manual copy of the \
                 reduction tree"
            );
        }

        /// #854 numeric parity fixture (pre-refactor vs. post-refactor): `rms_norm`'s
        /// reduction tree before this PR (frozen verbatim below as
        /// `RMS_NORM_PRE_854_ORACLE`, byte-identical to the body this PR replaced —
        /// see commit history) vs. the live post-refactor kernel that calls
        /// `rms_inv_from_local_sum`. Both run on the same GPU with the same compile
        /// options and identical finite input; the only source difference is
        /// inline-body vs. helper-call, so any numeric drift here would mean the
        /// extraction changed the barrier count, tree order, or rsqrt expression —
        /// exactly the class of regression this PR's bit-exactness constraint
        /// forbids (RMS-norm is a nonlinearity; f32 reduction order is part of the
        /// contract).
        #[test]
        fn rms_norm_matches_pre_854_oracle_on_finite_input() {
            const RMS_NORM_PRE_854_ORACLE: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void rms_norm_pre_854_oracle(
    device float* x           [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    constant uint& row_len    [[buffer(2)]],
    constant uint& num_rows   [[buffer(3)]],
    constant float& eps       [[buffer(4)]],
    uint gid  [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    uint tgs  [[threads_per_threadgroup]])
{
    if (gid >= num_rows) return;
    constexpr uint RMS_WG = 256;
    uint base = gid * row_len;

    threadgroup float shared[RMS_WG];
    float local_sum = 0.0f;
    for (uint i = lid; i < row_len; i += tgs) {
        float v = x[base + i];
        local_sum += v * v;
    }
    shared[lid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tgs / 2; s > 0; s >>= 1) {
        if (lid < s) {
            shared[lid] += shared[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float rms = rsqrt(shared[0] / float(row_len) + eps);

    for (uint i = lid; i < row_len; i += tgs) {
        x[base + i] = x[base + i] * rms * gamma[i];
    }
}
"#;

            let Some(device) = metal_test_device("rms_norm_matches_pre_854_oracle_on_finite_input")
            else {
                return;
            };
            let _gpu = gpu_test_lock();

            fn f32_buf(device: &Device, data: &[f32]) -> Buffer {
                device.new_buffer_with_data(
                    data.as_ptr() as *const _,
                    std::mem::size_of_val(data) as u64,
                    MTLResourceOptions::StorageModeShared,
                )
            }
            fn read_f32(buf: &Buffer, len: usize) -> Vec<f32> {
                // SAFETY: buffer is StorageModeShared, written by a completed
                // command buffer, and sized for `len` f32 elements.
                unsafe { std::slice::from_raw_parts(buf.contents() as *const f32, len).to_vec() }
            }
            fn lcg_vec(seed: u64, n: usize) -> Vec<f32> {
                let mut state = seed;
                (0..n)
                    .map(|_| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (((state >> 32) as u32) as f32 / u32::MAX as f32 - 0.5) * 4.0
                    })
                    .collect()
            }

            /// Builds `num_rows` rows of `row_len` elements each, with row 0 forced to
            /// an exact all-near-zero constant and row 1 forced to the exact smallest
            /// positive f32 subnormal (`f32::from_bits(1)`, ~1.4e-45) — two distinct
            /// epsilon-floor edge cases a whole-row-of-ordinary-magnitude fixture
            /// cannot exercise: the reduction's `rsqrt(sum_sq / width + eps)` is
            /// dominated by `eps` only when `sum_sq` itself is vanishingly small
            /// across the *whole* row, not just one lane. Remaining rows are ordinary
            /// pseudo-random data (regression coverage).
            fn row_batch(seed: u64, row_len: usize, num_rows: usize) -> Vec<f32> {
                let mut v = Vec::with_capacity(row_len * num_rows);
                for r in 0..num_rows {
                    match r {
                        0 => v.extend(std::iter::repeat_n(1e-20f32, row_len)),
                        1 => v.extend(std::iter::repeat_n(f32::from_bits(1), row_len)),
                        _ => v.extend(lcg_vec(seed + r as u64, row_len)),
                    }
                }
                v
            }

            /// Confirms `row_batch`'s row 0 / row 1 actually landed as the exact
            /// near-zero / subnormal constants (construction proof) and prints their
            /// sum-of-squares so a test run makes the new coverage visible, not just
            /// implicit in a later bit-identical comparison.
            fn assert_edge_rows(label: &str, data: &[f32], row_len: usize) {
                let near_zero = &data[0..row_len];
                let subnormal = &data[row_len..2 * row_len];
                assert!(
                    near_zero.iter().all(|v| *v == 1e-20f32),
                    "{label}: row 0 fixture must be the exact all-near-zero constant"
                );
                assert!(
                    subnormal.iter().all(|v| v.to_bits() == 1),
                    "{label}: row 1 fixture must be the exact f32 subnormal (from_bits(1))"
                );
                eprintln!(
                    "[RMS_854_FIXTURE] {label}: row0(near_zero) sum_sq={:.3e} \
                     row1(subnormal) sum_sq={:.3e}",
                    near_zero
                        .iter()
                        .map(|v| (*v as f64) * (*v as f64))
                        .sum::<f64>(),
                    subnormal
                        .iter()
                        .map(|v| (*v as f64) * (*v as f64))
                        .sum::<f64>(),
                );
            }

            fn run(
                device: &Device,
                lib: &metal::Library,
                kernel_name: &str,
                x: &[f32],
                gamma: &[f32],
                row_len: u32,
                num_rows: u32,
                eps: f32,
            ) -> Vec<f32> {
                let func = lib
                    .get_function(kernel_name, None)
                    .unwrap_or_else(|e| panic!("kernel {kernel_name} missing: {e}"));
                let pipe = device
                    .new_compute_pipeline_state_with_function(&func)
                    .unwrap_or_else(|e| panic!("pipeline for {kernel_name} failed: {e}"));
                let x_buf = f32_buf(device, x);
                let gamma_buf = f32_buf(device, gamma);
                let queue = device.new_command_queue();
                let cmd = queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&pipe);
                enc.set_buffer(0, Some(&x_buf), 0);
                enc.set_buffer(1, Some(&gamma_buf), 0);
                enc.set_bytes(2, 4, &row_len as *const u32 as *const _);
                enc.set_bytes(3, 4, &num_rows as *const u32 as *const _);
                enc.set_bytes(4, 4, &eps as *const f32 as *const _);
                enc.dispatch_thread_groups(
                    MTLSize::new(num_rows as u64, 1, 1),
                    MTLSize::new(256, 1, 1),
                );
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                read_f32(&x_buf, x.len())
            }

            // Finite fixture: 4 rows x 130 elements (non-multiple-of-256, exercises the
            // strided accumulation loop's tail). Row 0 = all-near-zero, row 1 =
            // all-f32-subnormal (both dedicated epsilon-floor edge cases), rows 2-3 =
            // ordinary pseudo-random data (includes negative lanes).
            let row_len = 130u32;
            let num_rows = 4u32;
            let x = row_batch(42, row_len as usize, num_rows as usize);
            assert_edge_rows("rms_norm (flash)", &x, row_len as usize);
            let gamma = lcg_vec(7, row_len as usize);
            let eps = 1e-6f32;

            let opts = CompileOptions::new();
            let oracle_lib = device
                .new_library_with_source(RMS_NORM_PRE_854_ORACLE, &opts)
                .expect("frozen pre-#854 oracle must compile");
            let live_lib = device
                .new_library_with_source(&msl_source_for(128, 2), &opts)
                .expect("live post-#854 flash_attention.metal must compile");

            let oracle_out = run(
                &device,
                &oracle_lib,
                "rms_norm_pre_854_oracle",
                &x,
                &gamma,
                row_len,
                num_rows,
                eps,
            );
            let live_out = run(
                &device, &live_lib, "rms_norm", &x, &gamma, row_len, num_rows, eps,
            );

            assert_eq!(
                oracle_out, live_out,
                "rms_norm output diverged from the frozen pre-#854 oracle on a finite \
                 fixture — the reduction-tree extraction must be bit-exact"
            );
        }

        /// ADR-080 C1 (#789) regression fixture: corrupts a single entry of
        /// `q_proj_weight` with `corrupt_value` so one attention head's Q vector
        /// carries that value at every query position (K/V/embeddings/residual stay
        /// completely clean), then runs the live `MetalForwardPass::forward` boundary
        /// and returns its output. Shared by the NaN and +inf invalid-row regressions
        /// below (ADR-066 D2 invariant #1's non-finite-row classes) so both exercise
        /// the identical construction and the identical finalize fix.
        ///
        /// Returns `None` only when there is no Metal device and
        /// `LATTICE_METAL_TEST_ENFORCE` is unset (see `metal_test_device`); with the
        /// enforce var set, a missing device or failed pass construction panics
        /// instead of skipping.
        fn run_fused_attention_with_corrupted_q_lane(
            context: &str,
            corrupt_value: f32,
        ) -> Option<Vec<f32>> {
            let _lock = gpu_test_lock();
            let _device_probe = metal_test_device(context)?;

            let config = QwenConfig {
                vocab_size: 8,
                hidden_size: 32,
                num_hidden_layers: 1,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 128,
                intermediate_size: 48,
                max_position_embeddings: 32,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
            };
            let hidden = config.hidden_size;
            let q_dim = config.q_dim();
            let kv_dim = config.kv_dim();
            let intermediate = config.intermediate_size;

            let mut rng = TestLcg::new(0x5EED_BAAD_F00Du64);
            let embed_tokens_flat = test_random_vec(&mut rng, config.vocab_size * hidden);
            let norm_weight_flat = test_random_positive_vec(&mut rng, hidden);

            // Corrupt one entry of q_proj_weight so a single attention head's
            // Q vector is NaN at every query position, while K/V/embeddings/
            // residual stay completely clean -- isolates the softmax finalize
            // as the only place the NaN could be cured.
            let corrupt_head: usize = 1;
            let corrupt_head_dim: usize = 3;
            let corrupt_out_idx = corrupt_head * config.head_dim + corrupt_head_dim;
            let corrupt_in_idx = 5usize;

            let mut q_proj_flat = test_random_vec(&mut rng, q_dim * hidden);
            q_proj_flat[corrupt_out_idx * hidden + corrupt_in_idx] = corrupt_value;
            let k_proj_flat = test_random_vec(&mut rng, kv_dim * hidden);
            let v_proj_flat = test_random_vec(&mut rng, kv_dim * hidden);
            let o_proj_flat = test_random_vec(&mut rng, hidden * q_dim);
            let q_norm_flat = test_random_positive_vec(&mut rng, config.head_dim);
            let k_norm_flat = test_random_positive_vec(&mut rng, config.head_dim);
            let input_ln_flat = test_random_positive_vec(&mut rng, hidden);
            let gate_proj_flat = test_random_vec(&mut rng, intermediate * hidden);
            let up_proj_flat = test_random_vec(&mut rng, intermediate * hidden);
            let down_proj_flat = test_random_vec(&mut rng, hidden * intermediate);
            let post_ln_flat = test_random_positive_vec(&mut rng, hidden);

            let layer = QwenLayerWeights {
                q_proj_weight: Tensor2D {
                    data: &q_proj_flat,
                    rows: q_dim,
                    cols: hidden,
                },
                k_proj_weight: Tensor2D {
                    data: &k_proj_flat,
                    rows: kv_dim,
                    cols: hidden,
                },
                v_proj_weight: Tensor2D {
                    data: &v_proj_flat,
                    rows: kv_dim,
                    cols: hidden,
                },
                o_proj_weight: Tensor2D {
                    data: &o_proj_flat,
                    rows: hidden,
                    cols: q_dim,
                },
                q_norm_weight: Tensor1D {
                    data: &q_norm_flat,
                    len: config.head_dim,
                },
                k_norm_weight: Tensor1D {
                    data: &k_norm_flat,
                    len: config.head_dim,
                },
                input_layernorm_weight: Tensor1D {
                    data: &input_ln_flat,
                    len: hidden,
                },
                gate_proj_weight: Tensor2D {
                    data: &gate_proj_flat,
                    rows: intermediate,
                    cols: hidden,
                },
                up_proj_weight: Tensor2D {
                    data: &up_proj_flat,
                    rows: intermediate,
                    cols: hidden,
                },
                down_proj_weight: Tensor2D {
                    data: &down_proj_flat,
                    rows: hidden,
                    cols: intermediate,
                },
                post_attention_layernorm_weight: Tensor1D {
                    data: &post_ln_flat,
                    len: hidden,
                },
                fused_qkv: vec![0.0f32; (q_dim + 2 * kv_dim) * hidden].into(),
                qkv_out_dim: q_dim + 2 * kv_dim,
                fused_gate_up: vec![0.0f32; (2 * intermediate) * hidden].into(),
                gate_up_out_dim: 2 * intermediate,
            };
            let weights = QwenWeights {
                embed_tokens: Tensor2D {
                    data: &embed_tokens_flat,
                    rows: config.vocab_size,
                    cols: hidden,
                }
                .into(),
                norm_weight: Tensor1D {
                    data: &norm_weight_flat,
                    len: hidden,
                },
                layers: vec![layer],
            };

            let input_ids: Vec<u32> = vec![1, 3, 2, 5, 6];
            let seq_len = input_ids.len();

            let mut hidden_input = vec![0.0f32; seq_len * hidden];
            for (i, &tok) in input_ids.iter().enumerate() {
                let tok = tok as usize;
                hidden_input[i * hidden..(i + 1) * hidden]
                    .copy_from_slice(&embed_tokens_flat[tok * hidden..(tok + 1) * hidden]);
            }

            let pass = MetalForwardPass::new(&config, &weights, 8);
            let mut pass = match pass {
                Ok(pass) => pass,
                Err(err) => {
                    let enforce = std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_some();
                    assert!(
                        !enforce,
                        "LATTICE_METAL_TEST_ENFORCE=1 but MetalForwardPass::new failed \
                         ({context}): {err}"
                    );
                    eprintln!(
                        "[METAL_TEST_SKIP] context={context} reason=forward_pass_construct_failed \
                         error={err}"
                    );
                    return None;
                }
            };

            let metal_out = pass
                .forward(&hidden_input, seq_len)
                .expect("Metal forward should not itself error");

            Some(metal_out)
        }

        /// ADR-080 C1 (#789) regression, NaN class: the fused_attention finalize must
        /// fail closed by ASSIGNMENT when the online-softmax denominator is
        /// non-positive or non-finite (here: a NaN score from a corrupted Q lane), not
        /// by multiplying the (possibly already-NaN) numerator through a zeroed
        /// reciprocal -- `NaN * 0.0f == NaN` under IEEE-754, so a `* inv_l` finalize
        /// cannot recover a poisoned row.
        ///
        /// Mutation-sensitive: reverting the fix in flash_attention.metal back to
        /// `O4[out_base4] = o_frag * inv_l;` makes this test fail (160/160 NaN
        /// elements instead of 0).
        #[test]
        fn fused_attention_fails_closed_on_nan_q_lane() {
            let Some(metal_out) = run_fused_attention_with_corrupted_q_lane(
                "fused_attention_fails_closed_on_nan_q_lane",
                f32::NAN,
            ) else {
                return;
            };

            let nan_count = metal_out.iter().filter(|v| v.is_nan()).count();
            assert_eq!(
                nan_count,
                0,
                "fused_attention must fail closed (zero output) on a NaN-poisoned \
                 Q lane instead of propagating NaN through the finalize multiply \
                 (ADR-080 C1, #789); got {nan_count}/{} NaN elements",
                metal_out.len()
            );
        }

        /// ADR-080 C1 / ADR-066 D2 invariant #1, +inf class: the same corrupted-Q-lane
        /// construction as the NaN test above, but with the poisoned weight entry set
        /// to `f32::INFINITY` instead of `f32::NAN`. Because only one weight entry is
        /// corrupted and the rest of the accumulation over `hidden` dims is finite, the
        /// resulting Q component for that head goes to +inf or -inf depending on the
        /// sign of the corresponding hidden-input activation at each query position --
        /// both are covered by the `!is_finite()` check below. This reaches the
        /// finalize's non-finite-denominator branch through a distinct arithmetic path
        /// from the NaN test (an infinite accumulator/denominator rather than a NaN
        /// one), so it is not redundant with it.
        ///
        /// Mutation-sensitive by the same finalize revert as the NaN test above (same
        /// shared shader guard).
        #[test]
        fn fused_attention_fails_closed_on_inf_q_lane() {
            let Some(metal_out) = run_fused_attention_with_corrupted_q_lane(
                "fused_attention_fails_closed_on_inf_q_lane",
                f32::INFINITY,
            ) else {
                return;
            };

            let non_finite_count = metal_out.iter().filter(|v| !v.is_finite()).count();
            assert_eq!(
                non_finite_count,
                0,
                "fused_attention must fail closed (zero output) on an inf-poisoned \
                 Q lane instead of propagating inf/NaN through the finalize multiply \
                 (ADR-080 C1, #789; ADR-066 D2 invariant #1); got {non_finite_count}/{} \
                 non-finite elements",
                metal_out.len()
            );
        }

        // ADR-066 D2 invariant #1, all-(-inf) class: NOT covered by a direct
        // kernel-dispatch fixture here, by design, not oversight.
        // `fused_attention` takes no external mask buffer -- the
        // only way a score row goes to all -inf is every Q.K dot product in that row
        // underflowing to -inf, and the live kernel always includes the causal
        // self-key (Q_i . K_i), which stays finite for any finite Q/K pair. Forcing a
        // genuine all-(-inf) row would require injecting -inf directly into the score
        // buffer, i.e. bypassing the live entry point this suite is scoped to (the
        // corrupted-weight construction above always produces a *finite* Q/K pair
        // whose dot product can go to NaN or +-inf, never a row of literal -inf by
        // construction). The finalize guard's arithmetic is the same for this class as
        // for the +inf class above (`l_i` non-positive or non-finite triggers the same
        // zero-assignment branch), so the +inf regression already exercises the shared
        // fail-closed code path; there is no code path reachable from a live forward
        // call that this suite could exercise differently for all-(-inf) specifically.

        struct TestLcg(u64);

        impl TestLcg {
            fn new(seed: u64) -> Self {
                Self(seed)
            }
            fn next_u32(&mut self) -> u32 {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
                (self.0 >> 32) as u32
            }
            fn next_f32(&mut self) -> f32 {
                let x = self.next_u32() as f32 / u32::MAX as f32;
                (x - 0.5) * 0.2
            }
        }

        fn test_random_vec(rng: &mut TestLcg, len: usize) -> Vec<f32> {
            (0..len).map(|_| rng.next_f32()).collect()
        }

        fn test_random_positive_vec(rng: &mut TestLcg, len: usize) -> Vec<f32> {
            (0..len).map(|_| 0.5 + rng.next_f32().abs()).collect()
        }
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub use inner::MetalForwardPass;
#[cfg(all(test, target_os = "macos", feature = "metal-gpu"))]
pub(crate) use inner::test_fixtures;

// Stub for non-macOS or non-metal builds.
/// **Unstable**: Metal GPU forward pass; stub on non-macOS; full impl behind metal-gpu feature.
#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
pub struct MetalForwardPass;

#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
impl MetalForwardPass {
    /// Whether this unavailable backend can execute a full forward pass.
    #[doc(hidden)]
    pub fn executes_all_layers(&self) -> bool {
        false
    }

    /// **Unstable**: construct Metal forward pass; always fails without metal-gpu feature.
    pub fn new(
        _config: &crate::QwenConfig,
        _weights: &lattice_weights::QwenWeights<'_>,
        _max_seq_len: usize,
    ) -> Result<Self, String> {
        Err("Metal GPU not available (requires macOS + metal-gpu feature)".into())
    }

    /// Construct over an owner's weights; always fails without the metal-gpu feature.
    ///
    /// # Safety
    ///
    /// Nothing is required of the caller: this stub never reads `_owner`.
    pub(crate) unsafe fn with_owned_weights(
        _config: &crate::QwenConfig,
        _owner: &crate::weight_loading::OwnedQwenWeights,
        _max_seq_len: usize,
    ) -> Result<Self, String> {
        Err("Metal GPU not available (requires macOS + metal-gpu feature)".into())
    }

    /// **Unstable**: run Metal forward pass; always fails without metal-gpu feature.
    pub fn forward(&mut self, _hidden_input: &[f32], _seq_len: usize) -> Result<Vec<f32>, String> {
        Err("Metal GPU not available".into())
    }

    /// **Unstable**: run a packed Metal forward pass; always fails without metal-gpu feature.
    pub fn forward_segments(
        &mut self,
        _hidden_input: &[f32],
        _segments: &[usize],
    ) -> Result<Vec<f32>, String> {
        Err("Metal GPU not available".into())
    }

    /// The most rows one forward pass takes; none without the metal-gpu feature.
    pub fn max_seq_len(&self) -> usize {
        0
    }
}
