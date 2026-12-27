//! The shader library, and the kernels that only this decoder has.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::attention::HistoryFormat;
use lattice_metal_runtime::conv::{ConvKernel, ConvMode};
use lattice_metal_runtime::dense::GemvDense;
use lattice_metal_runtime::experts::PackedExpertKernels;
use lattice_metal_runtime::mixture::MixtureKernel;
use lattice_metal_runtime::norm::{GroupNormKernel, NormScale};
use lattice_metal_runtime::{
    At, ELEMENT_THREADS, SIMD_LANES, compile_library, concat_msl, element_dispatch, make_pipeline,
    msl, scalar, simd_pipeline,
};
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLSize};

use super::invalid;

pub(super) fn runtime(message: String) -> InferenceError {
    InferenceError::Inference(message)
}

const SOURCE: &str = concat_msl!(
    msl::GEMV_Q4,
    msl::EXPERTS,
    msl::GEMV_PACKED,
    msl::PACKED_EXPERTS,
    msl::CHOSEN_ATTENTION,
    msl::RUN_ATTENTION,
    msl::GEMV_DENSE,
    msl::CAUSAL_CONV,
    msl::GROUP_NORM,
    msl::STATE_MIXTURE,
    include_str!("../../shaders/decoder.metal"),
);

pub(super) fn library(device: &Device) -> Result<Library, InferenceError> {
    compile_library(device, SOURCE, runtime)
}

/// A count of values, as the shader counts them.
pub(super) fn count(values: usize) -> Result<u32, InferenceError> {
    u32::try_from(values).map_err(|_| invalid(format!("{values} values exceed 32 bits")))
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
pub(super) struct ClipParams {
    pub(super) width: u32,
    pub(super) threshold: f32,
    pub(super) scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
pub(super) struct BiasParams {
    pub(super) heads: u32,
    pub(super) depth: u32,
    pub(super) extent: u32,
    pub(super) distances: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
struct CapParams {
    count: u32,
    cap: f32,
}

/// The kernels in this file do not check sizes: their buffers are the decoder's own.
pub(super) struct Kernels {
    pub(super) product: GemvDense,
    pub(super) mixture: MixtureKernel,
    /// With a learned weight.
    pub(super) norm: GroupNormKernel,
    /// Without one.
    pub(super) unit_norm: GroupNormKernel,
    pub(super) conv: ConvKernel,
    /// Some of the taps come from the token.
    pub(super) token_conv: ConvKernel,
    pub(super) experts: PackedExpertKernels,
    clip: ComputePipelineState,
    scaled_clip: ComputePipelineState,
    distance_bias: ComputePipelineState,
    message_gate: ComputePipelineState,
    output_gate: ComputePipelineState,
    add: ComputePipelineState,
    softcap: ComputePipelineState,
    store: ComputePipelineState,
}

impl Kernels {
    pub(super) fn new(
        device: &Device,
        library: &Library,
        format: HistoryFormat,
    ) -> Result<Self, InferenceError> {
        let head = |name| simd_pipeline(device, library, name, SIMD_LANES, runtime);
        let element = |name| make_pipeline(device, library, name, ELEMENT_THREADS, runtime);
        Ok(Self {
            product: GemvDense::new(device, library, runtime)?,
            mixture: MixtureKernel::new(device, library, runtime)?,
            norm: GroupNormKernel::with_scale(device, library, NormScale::Direct, runtime)?,
            unit_norm: GroupNormKernel::with_scale(device, library, NormScale::Unit, runtime)?,
            conv: ConvKernel::with_mode(device, library, ConvMode::Skip, runtime)?,
            token_conv: ConvKernel::with_mode(
                device,
                library,
                ConvMode::TokenTapsAndSkip,
                runtime,
            )?,
            experts: PackedExpertKernels::new(device, library, runtime)?,
            clip: head("inkling2_clip")?,
            scaled_clip: head("inkling2_scaled_clip")?,
            distance_bias: element("inkling2_distance_bias")?,
            message_gate: element("inkling2_message_gate")?,
            output_gate: element("inkling2_output_gate")?,
            add: element("inkling2_add")?,
            softcap: element("inkling2_softcap")?,
            store: element(match format {
                HistoryFormat::F16 => "attention_store_f16",
                HistoryFormat::F32 => "attention_store_f32",
            })?,
        })
    }

    /// Multiply `heads` heads by `weights` if given, limit the length of each and scale it.
    pub(super) fn clip(
        &self,
        enc: &ComputeCommandEncoderRef,
        values: &Buffer,
        weights: Option<&Buffer>,
        heads: usize,
        params: ClipParams,
    ) {
        let pipeline = match weights {
            Some(_) => &self.scaled_clip,
            None => &self.clip,
        };
        let weights = weights.unwrap_or(values);
        arguments(enc, pipeline, &[values.into(), weights.into()], &params);
        enc.dispatch_thread_groups(
            MTLSize::new(heads as u64, 1, 1),
            MTLSize::new(SIMD_LANES, 1, 1),
        );
    }

    /// The bias of every head at the nearest `distances` positions.
    pub(super) fn distance_bias(
        &self,
        enc: &ComputeCommandEncoderRef,
        [relative, profiles, bias]: [&Buffer; 3],
        params: BiasParams,
    ) {
        let buffers = [relative.into(), profiles.into(), bias.into()];
        arguments(enc, &self.distance_bias, &buffers, &params);
        element_dispatch(enc, params.heads * params.distances);
    }

    /// `output = (1 - tanh(forget)) * state + tanh(gain) * message`
    pub(super) fn message_gate(
        &self,
        enc: &ComputeCommandEncoderRef,
        [state, message]: [At<'_>; 2],
        [forget, gain]: [&Buffer; 2],
        output: At<'_>,
        count: u32,
    ) {
        let buffers = [state, message, forget.into(), gain.into(), output];
        arguments(enc, &self.message_gate, &buffers, &count);
        element_dispatch(enc, count);
    }

    /// `values *= sigmoid(gates)`
    pub(super) fn output_gate(
        &self,
        enc: &ComputeCommandEncoderRef,
        values: &Buffer,
        gates: &Buffer,
        count: u32,
    ) {
        arguments(
            enc,
            &self.output_gate,
            &[values.into(), gates.into()],
            &count,
        );
        element_dispatch(enc, count);
    }

    pub(super) fn add(
        &self,
        enc: &ComputeCommandEncoderRef,
        values: At<'_>,
        addend: At<'_>,
        count: u32,
    ) {
        arguments(enc, &self.add, &[values, addend], &count);
        element_dispatch(enc, count);
    }

    /// `values = cap * tanh(values / cap)`
    pub(super) fn softcap(
        &self,
        enc: &ComputeCommandEncoderRef,
        values: &Buffer,
        cap: f32,
        count: u32,
    ) {
        arguments(
            enc,
            &self.softcap,
            &[values.into()],
            &CapParams { count, cap },
        );
        element_dispatch(enc, count);
    }

    /// Write `values` into a history in its format.
    pub(super) fn store(
        &self,
        enc: &ComputeCommandEncoderRef,
        values: &Buffer,
        history: At<'_>,
        count: u32,
    ) {
        arguments(enc, &self.store, &[values.into(), history], &count);
        element_dispatch(enc, count);
    }
}

/// Select a pipeline and bind its buffers, then its parameters after them.
fn arguments<T: bytemuck::NoUninit>(
    enc: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    buffers: &[At<'_>],
    params: &T,
) {
    enc.set_compute_pipeline_state(pipeline);
    for (index, at) in (0..).zip(buffers) {
        enc.set_buffer(index, Some(at.buffer), at.offset);
    }
    scalar(enc, buffers.len() as u64, params);
}
