//! Reads tensors by name into the matrices and norms the kernels take.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::dense::{DenseFormat, DenseMatrix};
use lattice_metal_runtime::experts::{ExpertBank, SlotMatrices};
use lattice_metal_runtime::half::HalfGemmQ4;
use lattice_metal_runtime::norm::GroupNorm;
use lattice_metal_runtime::q4::Q4Matrix;
use lattice_metal_runtime::{At, GemmGroup};
use metal::{Buffer, Device};

use super::Pass;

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

enum Matrix {
    Q4 {
        blocks: Q4Matrix,
        /// Whether the products of the decoder may round the weights to half precision.
        half: bool,
    },
    Bf16(DenseMatrix),
}

/// The same projection can use standalone tiles or consecutive vector products.
pub(super) struct Projection {
    matrix: Matrix,
    rows: usize,
    columns: usize,
}

impl Projection {
    pub(super) fn encode<'a>(
        &self,
        pass: &Pass<'_>,
        input: &Buffer,
        output: impl Into<At<'a>>,
    ) -> Result<(), InferenceError> {
        let (k, enc, to) = (pass.kernels, pass.enc, output.into());
        if let Some(group) = GemmGroup::standalone(self.rows, pass.count)?
            && let Some(products) = &k.products
        {
            return match (&self.matrix, &products.half, &pass.streams.rounded) {
                (Matrix::Q4 { blocks, half: true }, Some(half), Some(rounded)) => {
                    half.encode(enc, blocks, input, to, pass.count, rounded)
                }
                (Matrix::Q4 { blocks, .. }, ..) => {
                    products.q4.encode(enc, blocks, input, to, group)
                }
                (Matrix::Bf16(m), ..) => products.dense.encode(enc, m, input, to, group),
            };
        }
        for i in 0..pass.count {
            let x = At {
                buffer: input,
                offset: (i * self.columns * 4) as u64,
            };
            let y = At {
                offset: to.offset + (i * self.rows * 4) as u64,
                ..to
            };
            match &self.matrix {
                Matrix::Q4 { blocks, .. } => k.q4.encode(enc, blocks, x, y)?,
                Matrix::Bf16(m) => k.dense.encode(enc, m, x, y)?,
            }
        }
        Ok(())
    }
}

pub(super) struct Loader<'a> {
    pub(super) device: &'a Device,
    pub(super) source: &'a mut dyn MetalWeights,
    pub(super) epsilon: f32,
    /// Whether the decoder has the kernels that round weights to half precision.
    pub(super) half: bool,
}

impl<'a> Loader<'a> {
    pub(super) fn new(
        device: &'a Device,
        config: &Qwen4TextConfig,
        source: &'a mut dyn MetalWeights,
        half: bool,
    ) -> Self {
        Self {
            device,
            source,
            epsilon: config.rms_norm_eps as f32,
            half,
        }
    }

    pub(super) fn q4(
        &mut self,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> Result<Projection, InferenceError> {
        let (buffer, offset) = self.source.q4(name, &[rows, columns])?;
        let blocks = Q4Matrix::new(&buffer, offset, rows, columns)?;
        // SAFETY: a source hands out buffers that nothing writes any more.
        let half = self.half && unsafe { HalfGemmQ4::fits(&blocks) }?;
        Ok(Projection {
            matrix: Matrix::Q4 { blocks, half },
            rows,
            columns,
        })
    }

    /// The gate, up and down matrices of `slots` experts.
    pub(super) fn bank(
        &self,
        shape: [usize; 2],
        slots: usize,
        [gate, up, down]: [SlotMatrices; 3],
    ) -> Result<ExpertBank, InferenceError> {
        let mut bank = ExpertBank::new(shape, slots, gate, up, down)?;
        if self.half {
            // SAFETY: as for the blocks of a projection.
            unsafe { bank.round_weights() }?;
        }
        Ok(bank)
    }

    pub(super) fn dense(
        &mut self,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> Result<Projection, InferenceError> {
        let matrix = Matrix::Bf16(self.bf16(name, rows, columns)?);
        Ok(Projection {
            matrix,
            rows,
            columns,
        })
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
