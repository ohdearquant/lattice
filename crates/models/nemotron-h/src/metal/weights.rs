use lattice_metal_runtime::dense::{DenseFormat, DenseMatrix};
use lattice_metal_runtime::q4::{Q4Matrix, q4_matrix_bytes};
use lattice_metal_runtime::{At, GemmGroup};
use metal::{Buffer, ComputeCommandEncoderRef};

use super::kernels::Kernels;
use super::{Result, invalid};

/// A read-only, row-major projection on the device of the workspace.
pub enum Matrix {
    /// Lattice Q4 blocks starting at the specified byte offset.
    Q4(Buffer, u64),
    /// BF16 weights from the start of the buffer.
    Bf16(Buffer),
}

/// A source must check both the checkpoint name and its original shape.
/// Matrices must remain immutable while a block holds them.
pub trait MetalWeights {
    /// Obtain the packed or BF16 matrix without expanding its rows.
    ///
    /// # Errors
    ///
    /// Return an error for a missing tensor, a wrong shape or unsupported storage.
    fn matrix(&mut self, name: &str, shape: [usize; 2]) -> Result<Matrix>;

    /// Decode a small tensor in row-major order.
    ///
    /// # Errors
    ///
    /// Return an error for a missing tensor or an incompatible shape or type.
    fn values(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>>;
}

enum Product {
    Q4(Q4Matrix),
    Bf16(DenseMatrix),
}

pub(super) struct Projection {
    product: Product,
    rows: usize,
    columns: usize,
}

impl Matrix {
    // Each range shares the fused input matrix. Separate contiguous destinations let the
    // convolution read a batch without a gather or a second copy of the input weights.
    pub(super) fn view(
        &self,
        device_id: u64,
        start: usize,
        rows: usize,
        columns: usize,
    ) -> Result<Projection> {
        let (Self::Q4(buffer, _) | Self::Bf16(buffer)) = self;
        if buffer.device().registry_id() != device_id {
            return Err(invalid("projection belongs to another Metal device"));
        }
        let product = match self {
            Self::Q4(buffer, offset) => {
                let skip = start as u64 * q4_matrix_bytes(1, columns)?;
                let offset = offset
                    .checked_add(skip)
                    .ok_or_else(|| invalid("projection offset overflow"))?;
                Product::Q4(Q4Matrix::new(buffer, offset, rows, columns)?)
            }
            Self::Bf16(buffer) => Product::Bf16(DenseMatrix::new(
                buffer,
                (2 * start * columns) as u64,
                [rows, columns],
                DenseFormat::Bf16,
            )?),
        };
        Ok(Projection {
            product,
            rows,
            columns,
        })
    }
}

impl Projection {
    pub(super) fn encode(
        &self,
        enc: &ComputeCommandEncoderRef,
        kernels: &Kernels,
        input: &Buffer,
        output: &Buffer,
        count: usize,
    ) -> Result<()> {
        if let Some((q4, dense)) = &kernels.grouped
            && let Some(group) = GemmGroup::standalone(self.rows, count)?
        {
            #[cfg(test)]
            kernels.products.set(kernels.products.get() + 1);
            return match &self.product {
                Product::Q4(m) => q4.encode(enc, m, input, output, group),
                Product::Bf16(m) => dense.encode(enc, m, input, output, group),
            };
        }
        for i in 0..count {
            let x = At {
                buffer: input,
                offset: (i * self.columns * 4) as u64,
            };
            let y = At {
                buffer: output,
                offset: (i * self.rows * 4) as u64,
            };
            #[cfg(test)]
            kernels.products.set(kernels.products.get() + 1);
            match &self.product {
                Product::Q4(m) => kernels.q4.encode(enc, m, x, y)?,
                Product::Bf16(m) => kernels.dense.encode(enc, m, x, y)?,
            }
        }
        Ok(())
    }
}
