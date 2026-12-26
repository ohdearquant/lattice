//! Reads tensors by name into the matrices and norms the kernels take.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::dense::{DenseFormat, DenseMatrix};
use lattice_metal_runtime::norm::GroupNorm;
use lattice_metal_runtime::q4::Q4Matrix;
use metal::{Buffer, Device};

use crate::config::Qwen4TextConfig;

/// Where a decoder takes its weights from.
///
/// Tensors go by their names in the published checkpoint, and `shape` is the shape stored there. An
/// implementation refuses a tensor that has another one. The buffers are shared memory on the
/// device of the decoder, which only reads them.
pub trait MetalWeights {
    /// The 4-bit blocks of a tensor, and the bytes in the buffer before the first of them.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is absent, is not stored in 4 bits or has another shape.
    fn q4(&mut self, name: &str, shape: &[usize]) -> Result<(Buffer, u64), InferenceError>;

    /// The BF16 values of a tensor, from the start of the buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is absent, is not stored as BF16 or has another shape.
    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<Buffer, InferenceError>;

    /// The values of a tensor stored as BF16, as f32 values from the start of the buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is absent, is not stored as BF16 or has another shape.
    fn f32(&mut self, name: &str, shape: &[usize]) -> Result<Buffer, InferenceError>;
}

pub(super) struct Loader<'a> {
    pub(super) device: &'a Device,
    pub(super) source: &'a mut dyn MetalWeights,
    pub(super) epsilon: f32,
}

impl<'a> Loader<'a> {
    pub(super) fn new(
        device: &'a Device,
        config: &Qwen4TextConfig,
        source: &'a mut dyn MetalWeights,
    ) -> Self {
        Self {
            device,
            source,
            epsilon: config.rms_norm_eps as f32,
        }
    }

    pub(super) fn q4(
        &mut self,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> Result<Q4Matrix, InferenceError> {
        let (buffer, offset) = self.source.q4(name, &[rows, columns])?;
        Q4Matrix::new(&buffer, offset, rows, columns)
    }

    pub(super) fn bf16(
        &mut self,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> Result<DenseMatrix, InferenceError> {
        let buffer = self.source.bf16(name, &[rows, columns])?;
        DenseMatrix::new(&buffer, 0, [rows, columns], DenseFormat::Bf16)
    }

    pub(super) fn f32(&mut self, name: &str, shape: &[usize]) -> Result<Buffer, InferenceError> {
        self.source.f32(name, shape)
    }

    /// A norm that treats every `width` values on their own.
    pub(super) fn norm(
        &mut self,
        name: &str,
        groups: usize,
        width: usize,
    ) -> Result<GroupNorm, InferenceError> {
        let weight = self.f32(name, &[groups * width])?;
        GroupNorm::new(&weight, [groups, width], self.epsilon)
    }
}
