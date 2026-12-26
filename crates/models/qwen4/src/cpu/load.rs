//! Reads tensors by name and checks their shapes.

use lattice_compute::forward::cpu::weight_matrix::{CpuWeightStore, WeightMatrix};
use lattice_inference_core::InferenceError;
use lattice_weights::TensorSource;

use super::ops::{Linear, RmsNorm};
use crate::config::Qwen4TextConfig;

pub(super) struct Loader<'a> {
    source: &'a mut dyn TensorSource,
    /// How the matrices are held. Vectors are always 32-bit floats.
    store: CpuWeightStore,
    pub(super) norm_epsilon: f32,
}

fn checked<T>(
    name: &str,
    shape: &[usize],
    (data, stored): (Vec<T>, Vec<usize>),
) -> Result<Vec<T>, InferenceError> {
    if stored == shape {
        return Ok(data);
    }
    Err(InferenceError::ShapeMismatch {
        name: name.to_string(),
        expected: shape.to_vec(),
        actual: stored,
    })
}

impl<'a> Loader<'a> {
    pub(super) fn new(
        config: &Qwen4TextConfig,
        source: &'a mut dyn TensorSource,
        store: CpuWeightStore,
    ) -> Self {
        Self {
            source,
            store,
            norm_epsilon: config.rms_norm_eps as f32,
        }
    }

    pub(super) fn values(
        &mut self,
        name: &str,
        shape: &[usize],
    ) -> Result<Vec<f32>, InferenceError> {
        checked(name, shape, self.source.get_f32_tensor_owned(name)?)
    }

    pub(super) fn matrix(
        &mut self,
        name: &str,
        shape: &[usize],
    ) -> Result<WeightMatrix, InferenceError> {
        if self.store == CpuWeightStore::Bf16
            && let Some(bits) = self.source.get_bf16_bits_owned(name)?
        {
            return Ok(WeightMatrix::Bf16(checked(name, shape, bits)?));
        }
        Ok(WeightMatrix::F32(self.values(name, shape)?))
    }

    pub(super) fn linear(
        &mut self,
        name: &str,
        outputs: usize,
        inputs: usize,
    ) -> Result<Linear, InferenceError> {
        let weight = self.matrix(name, &[outputs, inputs])?;
        Ok(Linear::new(weight, outputs, inputs))
    }

    /// Split one tensor into consecutive matrices of `outputs` rows. The stored shape is
    /// `[count, rows, inputs]`, where `outputs` divides `rows`.
    pub(super) fn linears(
        &mut self,
        name: &str,
        [count, rows, inputs]: [usize; 3],
        outputs: usize,
    ) -> Result<Vec<Linear>, InferenceError> {
        let len = outputs * inputs;
        let matrices: Vec<WeightMatrix> = match self.matrix(name, &[count, rows, inputs])? {
            WeightMatrix::F32(values) => values
                .chunks_exact(len)
                .map(|matrix| WeightMatrix::F32(matrix.to_vec()))
                .collect(),
            WeightMatrix::Bf16(bits) => bits
                .chunks_exact(len)
                .map(|matrix| WeightMatrix::Bf16(matrix.to_vec()))
                .collect(),
        };
        Ok(matrices
            .into_iter()
            .map(|weight| Linear::new(weight, outputs, inputs))
            .collect())
    }

    /// A norm of `width` values that treats every `group` of them on its own.
    pub(super) fn norm(
        &mut self,
        name: &str,
        width: usize,
        group: usize,
    ) -> Result<RmsNorm, InferenceError> {
        let weight = self.values(name, &[width])?;
        Ok(RmsNorm::new(weight, group, self.norm_epsilon))
    }
}
