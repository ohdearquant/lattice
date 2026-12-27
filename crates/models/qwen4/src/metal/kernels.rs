//! The shader library, and the kernels that only this decoder has.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::attention::{ChosenAttention, HistoryFormat};
use lattice_metal_runtime::conv::ConvKernel;
use lattice_metal_runtime::dense::GemvDense;
use lattice_metal_runtime::experts::ExpertKernels;
use lattice_metal_runtime::norm::GroupNormKernel;
use lattice_metal_runtime::q4::GemvQ4;
use lattice_metal_runtime::{
    ELEMENT_THREADS, SIMD_LANES, bind, compile_library, concat_msl, element_dispatch,
    make_pipeline, msl, scalar, simd_pipeline,
};
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, MTLSize};

use super::context::runtime;

const SOURCE: &str = concat_msl!(
    msl::GEMV_Q4,
    msl::EXPERTS,
    msl::CHOSEN_ATTENTION,
    msl::GEMV_DENSE,
    msl::CAUSAL_CONV,
    msl::GROUP_NORM,
    include_str!("../../shaders/decoder.metal"),
);

/// Threads that share one head of the linear attention.
const LINEAR_THREADS: u64 = 4 * SIMD_LANES;

/// The largest head of the linear attention, as the shader has room for it.
pub(super) const MAX_LINEAR_WIDTH: usize = 256;

/// Rows of values, as the shader counts them.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
pub(super) struct Rows {
    pub(super) width: u32,
    pub(super) rows: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
pub(super) struct LinearParams {
    pub(super) key_width: u32,
    pub(super) value_width: u32,
    pub(super) key_heads: u32,
    pub(super) value_heads: u32,
    pub(super) epsilon: f32,
    pub(super) silu_gate: u32,
}

/// The kernels in this file do not check sizes: their buffers are the decoder's own.
pub(super) struct Kernels {
    pub(super) q4: GemvQ4,
    pub(super) dense: GemvDense,
    pub(super) norm: GroupNormKernel,
    pub(super) conv: ConvKernel,
    pub(super) experts: ExpertKernels,
    pub(super) attention: ChosenAttention,
    silu_mean: ComputePipelineState,
    mix: ComputePipelineState,
    inject: ComputePipelineState,
    head_gate: ComputePipelineState,
    ngram_gate: ComputePipelineState,
    ngram_add: ComputePipelineState,
    linear_attention: ComputePipelineState,
}

impl Kernels {
    pub(super) fn new(device: &Device, format: HistoryFormat) -> Result<Self, InferenceError> {
        let library = &compile_library(device, SOURCE, runtime)?;
        let element = |name: &str| make_pipeline(device, library, name, ELEMENT_THREADS, runtime);
        Ok(Self {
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
            linear_attention: simd_pipeline(
                device,
                library,
                "qwen4_linear_attention",
                LINEAR_THREADS,
                runtime,
            )?,
        })
    }

    /// `values = silu(values / rows)` for one row of values.
    pub(super) fn silu_mean(&self, enc: &ComputeCommandEncoderRef, values: &Buffer, rows: Rows) {
        arguments(enc, &self.silu_mean, &[values], &rows);
        element_dispatch(enc, rows.width);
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
        element_dispatch(enc, rows.width);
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
        element_dispatch(enc, rows.width * rows.rows);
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
        element_dispatch(enc, heads.width * heads.rows);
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
            MTLSize::new(u64::from(rows.rows), 1, 1),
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
        element_dispatch(enc, rows.width * rows.rows);
    }

    /// `buffers` are the arguments of the shader in order: seven inputs, the memory and the output.
    pub(super) fn linear_attention(
        &self,
        enc: &ComputeCommandEncoderRef,
        buffers: [&Buffer; 9],
        params: &LinearParams,
    ) {
        arguments(enc, &self.linear_attention, &buffers, params);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(params.value_heads), 1, 1),
            MTLSize::new(LINEAR_THREADS, 1, 1),
        );
    }
}

/// Select a pipeline and bind its buffers, then its parameters after them.
fn arguments<T: bytemuck::NoUninit>(
    enc: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    buffers: &[&Buffer],
    params: &T,
) {
    enc.set_compute_pipeline_state(pipeline);
    for (index, buffer) in (0..).zip(buffers) {
        bind(enc, index, buffer);
    }
    scalar(enc, buffers.len() as u64, params);
}
