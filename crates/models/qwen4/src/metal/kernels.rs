//! The shader library, and the kernels that only this decoder has.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::attention::{ChosenAttention, HistoryFormat};
use lattice_metal_runtime::conv::ConvKernel;
use lattice_metal_runtime::dense::{GemmBf16, GemvDense};
use lattice_metal_runtime::experts::{ExpertKernels, GroupedExperts};
use lattice_metal_runtime::half::HalfGemmQ4;
use lattice_metal_runtime::norm::GroupNormKernel;
use lattice_metal_runtime::q4::{GemmQ4, GemvQ4};
use lattice_metal_runtime::{
    At, ELEMENT_THREADS, SIMD_LANES, bind, compile_library, concat_msl, element_dispatch,
    make_pipeline, msl, scalar, simd_pipeline,
};
use metal::{
    Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, MTLGPUFamily, MTLSize,
};

use super::invalid;
use crate::config::LinearAttentionConfig;

fn runtime(message: String) -> InferenceError {
    InferenceError::Inference(message)
}

const COLUMNS: usize = 4;

const SOURCE: &str = concat_msl!(
    msl::GEMV_Q4,
    msl::EXPERTS,
    msl::CHOSEN_ATTENTION,
    msl::GEMV_DENSE,
    msl::CAUSAL_CONV,
    msl::GROUP_NORM,
    include_str!("../../shaders/decoder.metal"),
);

const GROUPED: &str = concat_msl!(SOURCE, msl::GEMM, msl::GROUPED_EXPERTS);

pub(super) struct Products {
    pub(super) q4: GemmQ4,
    /// Takes the place of `q4` where the GPU has matrix units.
    pub(super) half: Option<HalfGemmQ4>,
    pub(super) dense: GemmBf16,
    pub(super) experts: GroupedExperts,
}

/// Largest supported head of the linear attention.
pub(super) const MAX_LINEAR_WIDTH: usize = 256;

/// Rows of values, as the shader counts them.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
pub(super) struct Rows {
    pub(super) width: u32,
    pub(super) rows: u32,
    pub(super) count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
pub(super) struct LinearParams {
    pub(super) epsilon: f32,
    pub(super) silu_gate: u32,
    pub(super) count: u32,
}

/// The kernels in this file do not check sizes: their buffers are the decoder's own.
pub(super) struct Kernels {
    pub(super) q4: GemvQ4,
    pub(super) dense: GemvDense,
    pub(super) norm: GroupNormKernel,
    pub(super) conv: ConvKernel,
    pub(super) experts: ExpertKernels,
    pub(super) attention: ChosenAttention,
    pub(super) products: Option<Products>,
    copy: ComputePipelineState,
    prepare: ComputePipelineState,
    scan: ComputePipelineState,
    scan_grid: MTLSize,
    finish: ComputePipelineState,
    silu_mean: ComputePipelineState,
    mix: ComputePipelineState,
    inject: ComputePipelineState,
    head_gate: ComputePipelineState,
    ngram_gate: ComputePipelineState,
    ngram_add: ComputePipelineState,
}

impl Kernels {
    pub(super) fn new(
        device: &Device,
        format: HistoryFormat,
        shape: &LinearAttentionConfig,
    ) -> Result<Self, InferenceError> {
        let grouped = device.supports_family(MTLGPUFamily::Apple7);
        let body = if grouped { GROUPED } else { SOURCE };
        let (kw, vw) = (shape.key_head_dim, shape.value_head_dim);
        let (keys, values) = (shape.num_key_heads, shape.num_value_heads);
        let columns = COLUMNS.min(vw);
        let source = format!(
            "#define QWEN4_COLUMNS {columns}u\n\
             #define QWEN4_LANES {SIMD_LANES}u\n\
             #define QWEN4_KEY_WIDTH {kw}u\n\
             #define QWEN4_VALUE_WIDTH {vw}u\n\
             #define QWEN4_KEY_HEADS {keys}u\n\
             #define QWEN4_VALUE_HEADS {values}u\n{body}"
        );
        let library = &compile_library(device, &source, runtime)?;
        let linear = |name| simd_pipeline(device, library, name, SIMD_LANES, runtime);
        let element = |name: &str| make_pipeline(device, library, name, ELEMENT_THREADS, runtime);
        Ok(Self {
            products: if grouped {
                let half = HalfGemmQ4::new(device, runtime)?;
                let experts = GroupedExperts::new(device, library, runtime)?;
                Some(Products {
                    q4: GemmQ4::new(device, library, runtime)?,
                    dense: GemmBf16::new(device, library, runtime)?,
                    experts: match &half {
                        Some(half) => experts.with_half(half),
                        None => experts,
                    },
                    half,
                })
            } else {
                None
            },
            copy: element("attention_store_f32")?,
            prepare: linear("qwen4_linear_prepare")?,
            scan: linear("qwen4_linear_scan")?,
            scan_grid: MTLSize::new(vw.div_ceil(columns) as u64, values as u64, 1),
            finish: linear("qwen4_linear_finish")?,
            q4: GemvQ4::new(device, library, runtime)?,
            dense: GemvDense::new(device, library, runtime)?,
            norm: GroupNormKernel::new(device, library, runtime)?,
            conv: ConvKernel::new(device, library, runtime)?,
            experts: ExpertKernels::new(device, library, runtime)?,
            attention: ChosenAttention::new(device, library, format, runtime)?,
            silu_mean: element("qwen4_silu_mean")?,
            mix: element("qwen4_mix")?,
            inject: element("qwen4_inject")?,
            head_gate: element("qwen4_head_gate")?,
            ngram_gate: simd_pipeline(device, library, "qwen4_ngram_gate", SIMD_LANES, runtime)?,
            ngram_add: element("qwen4_ngram_add")?,
        })
    }

    /// Whether prompts round the factors of their 4-bit products to half precision.
    pub(super) fn round(&self) -> bool {
        let products = self.products.as_ref();
        products.is_some_and(|products| products.half.is_some())
    }

    pub(super) fn copy(
        &self,
        enc: &ComputeCommandEncoderRef,
        from: At<'_>,
        to: At<'_>,
        values: usize,
    ) -> Result<(), InferenceError> {
        let count = u32::try_from(values).map_err(|_| invalid("copy length exceeds u32".into()))?;
        let fits = |x: At<'_>| {
            x.offset.is_multiple_of(4)
                && x.offset
                    .checked_add(4 * u64::from(count))
                    .is_some_and(|end| end <= x.buffer.length())
        };
        if count == 0 || !fits(from) || !fits(to) || std::ptr::eq(&**from.buffer, &**to.buffer) {
            return Err(invalid("invalid decoder copy".into()));
        }
        enc.set_compute_pipeline_state(&self.copy);
        enc.set_buffer(0, Some(from.buffer), from.offset);
        enc.set_buffer(1, Some(to.buffer), to.offset);
        scalar(enc, 2, &count);
        element_dispatch(enc, count);
        Ok(())
    }

    /// `values = silu(values / rows)` for each token.
    pub(super) fn silu_mean(&self, enc: &ComputeCommandEncoderRef, values: &Buffer, rows: Rows) {
        arguments(enc, &self.silu_mean, &[values], &rows);
        element_dispatch(enc, rows.width * rows.count);
    }

    /// `mixed` is the mean over the rows of `sigmoid(gates) * values`.
    pub(super) fn mix(
        &self,
        enc: &ComputeCommandEncoderRef,
        [values, gates]: [&Buffer; 2],
        mixed: &Buffer,
        rows: Rows,
    ) {
        arguments(enc, &self.mix, &[values, gates, mixed], &rows);
        element_dispatch(enc, rows.width * rows.count);
    }

    /// Adds `output` to every row of `values`, times twice the sigmoid of the row's weight.
    pub(super) fn inject(
        &self,
        enc: &ComputeCommandEncoderRef,
        values: &Buffer,
        [output, weights]: [&Buffer; 2],
        rows: Rows,
    ) {
        arguments(enc, &self.inject, &[values, output, weights], &rows);
        element_dispatch(enc, rows.width * rows.rows * rows.count);
    }

    /// `query` holds the query of each head followed by its gates.
    pub(super) fn head_gate(
        &self,
        enc: &ComputeCommandEncoderRef,
        attended: &Buffer,
        query: &Buffer,
        heads: Rows,
    ) {
        arguments(enc, &self.head_gate, &[attended, query], &heads);
        element_dispatch(enc, heads.width * heads.rows * heads.count);
    }

    /// Every row of `gated` is `value` times a gate from the row's key and query.
    pub(super) fn ngram_gate(
        &self,
        enc: &ComputeCommandEncoderRef,
        [keys, queries, value]: [&Buffer; 3],
        gated: &Buffer,
        rows: Rows,
    ) {
        arguments(enc, &self.ngram_gate, &[keys, queries, value, gated], &rows);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(rows.rows * rows.count), 1, 1),
            MTLSize::new(SIMD_LANES, 1, 1),
        );
    }

    /// `values += gated + filtered`
    pub(super) fn ngram_add(
        &self,
        enc: &ComputeCommandEncoderRef,
        values: &Buffer,
        [gated, filtered]: [&Buffer; 2],
        rows: Rows,
    ) {
        arguments(enc, &self.ngram_add, &[values, gated, filtered], &rows);
        element_dispatch(enc, rows.width * rows.rows * rows.count);
    }

    #[cfg(test)]
    pub(super) fn scan_threads(&self) -> u64 {
        self.scan.max_total_threads_per_threadgroup()
    }

    /// Preparation consumes qkv, alpha and beta in place, even for a single token.
    pub(super) fn linear_attention(
        &self,
        enc: &ComputeCommandEncoderRef,
        buffers: [&Buffer; 9],
        params: &LinearParams,
    ) {
        let [qkv, z, a, b, rate, bias, scale, memory, out] = buffers;
        let heads = self.scan_grid.height;
        let grid = MTLSize::new(heads, u64::from(params.count), 1);
        let simd = MTLSize::new(SIMD_LANES, 1, 1);
        buffers_only(enc, &self.prepare, &[qkv, a, b, rate, bias]);
        enc.dispatch_thread_groups(grid, simd);
        arguments(enc, &self.scan, &[qkv, a, b, memory, out], params);
        enc.dispatch_thread_groups(self.scan_grid, simd);
        arguments(enc, &self.finish, &[out, z, scale], params);
        enc.dispatch_thread_groups(grid, simd);
    }
}

/// Select a pipeline and bind its buffers, then its parameters after them.
fn arguments<T: bytemuck::NoUninit>(
    enc: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    buffers: &[&Buffer],
    params: &T,
) {
    buffers_only(enc, pipeline, buffers);
    scalar(enc, buffers.len() as u64, params);
}

fn buffers_only(
    enc: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    buffers: &[&Buffer],
) {
    enc.set_compute_pipeline_state(pipeline);
    for (index, buffer) in (0..).zip(buffers) {
        bind(enc, index, buffer);
    }
}
