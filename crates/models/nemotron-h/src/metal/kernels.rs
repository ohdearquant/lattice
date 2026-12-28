use lattice_inference_core::InferenceError;
use lattice_metal_runtime::conv::{ConvKernel, ConvMode};
use lattice_metal_runtime::dense::{GemmBf16, GemvDense};
use lattice_metal_runtime::norm::{GroupNormKernel, NormScale};
use lattice_metal_runtime::u8_blocks::{GemmU8, GemvU8};
use lattice_metal_runtime::{
    SIMD_LANES, bind, compile_library, concat_msl, msl, scalar, simd_pipeline,
};
use metal::{
    Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, MTLGPUFamily, MTLSize,
};

const SOURCE: &str = concat_msl!(
    msl::GEMV_Q4,
    msl::GEMV_U8,
    msl::GEMV_DENSE,
    msl::CAUSAL_CONV,
    msl::GROUP_NORM,
    include_str!("../../shaders/mamba.metal"),
);
const GROUPED: &str = concat_msl!(SOURCE, msl::GEMM, msl::GEMM_U8);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(super) struct Params {
    pub width: u32,
    pub channels: u32,
    pub heads: u32,
    pub head_width: u32,
    pub groups: u32,
    pub columns: u32,
    pub count: u32,
}

pub(super) struct Kernels {
    pub blocks: GemvU8,
    pub dense: GemvDense,
    pub grouped: Option<(GemmU8, GemmBf16)>,
    pub conv: ConvKernel,
    pub norm: GroupNormKernel,
    scan: ComputePipelineState,
    #[cfg(test)]
    pub products: std::cell::Cell<usize>,
}

impl Kernels {
    pub fn new(device: &Device) -> Result<Self, InferenceError> {
        let grouped = device.supports_family(MTLGPUFamily::Apple7);
        let error = InferenceError::Inference;
        let lib = &compile_library(device, if grouped { GROUPED } else { SOURCE }, error)?;
        Ok(Self {
            #[cfg(test)]
            products: std::cell::Cell::new(0),
            blocks: GemvU8::new(device, lib, error)?,
            dense: GemvDense::new(device, lib, error)?,
            grouped: if grouped {
                Some((
                    GemmU8::new(device, lib, error)?,
                    GemmBf16::new(device, lib, error)?,
                ))
            } else {
                None
            },
            conv: ConvKernel::with_mode(device, lib, ConvMode::Bias, error)?,
            norm: GroupNormKernel::with_scale(device, lib, NormScale::Direct, error)?,
            scan: simd_pipeline(device, lib, "mamba_scan", SIMD_LANES, error)?,
        })
    }

    pub fn scan(&self, enc: &ComputeCommandEncoderRef, buffers: [&Buffer; 7], params: &Params) {
        enc.set_compute_pipeline_state(&self.scan);
        for (i, buffer) in buffers.into_iter().enumerate() {
            bind(enc, i as u64, buffer);
        }
        scalar(enc, 7, params);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(params.width), 1, 1),
            MTLSize::new(SIMD_LANES, 1, 1),
        );
    }
}
