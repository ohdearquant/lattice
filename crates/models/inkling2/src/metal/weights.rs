//! From the weights of the CPU decoder to buffers of the device. What is uploaded is dropped, so
//! loading needs the memory of one layer twice, not of the model.

use lattice_arch::inkling2_config::Inkling2TextConfig;
use lattice_inference_core::InferenceError;
use lattice_metal_runtime::conv::{CausalConv, ConvActivation, ConvSizes};
use lattice_metal_runtime::dense::{DenseFormat, DenseMatrix};
use lattice_metal_runtime::experts::{
    CappedExperts, CappedOptions, ExpertEncoding, ExpertLayer, PackedSlots, SlotMatrices,
};
use lattice_metal_runtime::norm::{GroupNorm, NormScale};
use lattice_metal_runtime::upload_bytes;
use metal::{Buffer, Device};

use super::invalid;
use crate::tensor::{DenseMatrix as StoredMatrix, Elements, ExpertBank, Packed};
use crate::weights::MoeWeights;

pub(super) struct Loader<'a> {
    pub(super) device: &'a Device,
    pub(super) config: &'a Inkling2TextConfig,
}

impl Loader<'_> {
    pub(super) fn epsilon(&self) -> f32 {
        self.config.rms_norm_eps as f32
    }

    fn upload<T: bytemuck::NoUninit>(
        &self,
        label: &str,
        values: &[T],
    ) -> Result<Buffer, InferenceError> {
        let bytes: &[u8] = bytemuck::cast_slice(values);
        upload_bytes(self.device, bytes.len(), label, [Ok(bytes)])
            .map_err(InferenceError::Inference)
    }

    pub(super) fn floats(&self, label: &str, values: &[f32]) -> Result<Buffer, InferenceError> {
        self.upload(label, values)
    }

    /// The first `rows` rows of a matrix, in the format it is stored in.
    pub(super) fn rows(
        &self,
        label: &str,
        matrix: &StoredMatrix,
        rows: usize,
    ) -> Result<DenseMatrix, InferenceError> {
        let shape = [rows, matrix.cols()];
        let values = rows * matrix.cols();
        let (buffer, format) = match matrix.elements() {
            Elements::F32(all) => (self.upload(label, &all[..values])?, DenseFormat::F32),
            Elements::Bf16(all) => (self.upload(label, &all[..values])?, DenseFormat::Bf16),
        };
        DenseMatrix::new(&buffer, 0, shape, format)
    }

    pub(super) fn matrix(
        &self,
        label: &str,
        matrix: StoredMatrix,
    ) -> Result<DenseMatrix, InferenceError> {
        self.rows(label, &matrix, matrix.rows())
    }

    /// A matrix as f32 values, for the kernels that read nothing else.
    pub(super) fn widened(
        &self,
        label: &str,
        matrix: &StoredMatrix,
    ) -> Result<Buffer, InferenceError> {
        let mut values = vec![0.0f32; matrix.rows() * matrix.cols()];
        for (row, out) in values.chunks_exact_mut(matrix.cols()).enumerate() {
            matrix.row_into(row, out);
        }
        self.floats(label, &values)
    }

    /// The norm of a hidden state with a learned weight.
    pub(super) fn norm(&self, label: &str, weight: &[f32]) -> Result<GroupNorm, InferenceError> {
        let weight = self.floats(label, weight)?;
        GroupNorm::with_scale(
            NormScale::Direct,
            Some(&weight),
            [1, self.config.hidden_size],
            self.epsilon(),
        )
    }

    /// A convolution over the latest tokens. `taps` has a row per channel, oldest token first.
    pub(super) fn conv(
        &self,
        label: &str,
        taps: &[f32],
        channels: usize,
    ) -> Result<CausalConv, InferenceError> {
        let sizes = ConvSizes {
            channels,
            taps: self.config.conv_kernel_size,
            dilation: 1,
        };
        CausalConv::new(&self.floats(label, taps)?, sizes, ConvActivation::None)
    }

    /// All experts of a layer.
    pub(super) fn experts(
        &self,
        label: &str,
        moe: MoeWeights,
    ) -> Result<ExpertLayer<CappedExperts>, InferenceError> {
        let config = self.config;
        let options = CappedOptions {
            width: config.moe_intermediate_size,
            slots: config.n_routed_experts,
            chosen: config.num_experts_per_tok,
            route_scale: config.route_scale as f32,
            gate_cap: config.mlp_gate_softcap as f32,
            up_cap: config.mlp_up_softcap as f32,
        };
        let (gate_up, first) = self.bank(&format!("{label} gate and up"), moe.gate_up)?;
        let (down, second) = self.bank(&format!("{label} down"), moe.down)?;
        let pairs: Vec<[f32; 2]>;
        let encoding = match (first, second) {
            (Some(first), Some(second)) => {
                pairs = first.into_iter().zip(second).map(Into::into).collect();
                ExpertEncoding::Nvfp4(&pairs)
            }
            (None, None) => ExpertEncoding::Mxfp8,
            _ => {
                return Err(invalid(format!(
                    "{label}: the projections have different formats"
                )));
            }
        };
        let router = self.matrix(&format!("{label} router"), moe.router)?;
        ExpertLayer::packed(
            self.device,
            router,
            options,
            &moe.selection_bias,
            [gate_up, down],
            encoding,
        )
    }

    /// One projection of all experts, and its multipliers if the format has them.
    fn bank(
        &self,
        label: &str,
        bank: ExpertBank,
    ) -> Result<(PackedSlots, Option<Vec<f32>>), InferenceError> {
        // The kernels decode these bytes as numbers.
        let (codes, scales, multipliers) = match bank.packed() {
            Packed::Nvfp4 {
                codes,
                scales,
                multipliers,
            } => {
                if let Some(index) = scales.iter().position(|&scale| scale == 0x7f) {
                    return Err(invalid(format!("{label}: scale {index} is not a number")));
                }
                (codes, scales, Some(multipliers.clone()))
            }
            Packed::Mxfp8 { values, scales } => {
                if let Some(index) = values.iter().position(|&value| value & 0x7f == 0x7f) {
                    return Err(invalid(format!("{label}: element {index} is not a number")));
                }
                (values, scales, None)
            }
        };
        let slots = |bytes: &[u8]| {
            Ok::<_, InferenceError>(SlotMatrices {
                buffer: self.upload(label, bytes)?,
                offset: 0,
                stride: (bytes.len() / bank.experts()) as u64,
            })
        };
        let slots = PackedSlots {
            codes: slots(codes)?,
            scales: slots(scales)?,
        };
        Ok((slots, multipliers))
    }
}
