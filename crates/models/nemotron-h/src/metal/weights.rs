use lattice_inference_core::InferenceError;
use lattice_metal_runtime::blocks::matrix_bytes;
use lattice_metal_runtime::dense::{DenseFormat, DenseMatrix};
use lattice_metal_runtime::experts::SlotMatrices;
use lattice_metal_runtime::u8_blocks::{U8, U8Matrix};
use lattice_metal_runtime::{At, GemmGroup, upload_bytes};
use lattice_weights::half_bits::bf16_bits_to_f32;
use metal::{Buffer, ComputeCommandEncoderRef, Device, MTLStorageMode};

use super::kernels::Kernels;
use super::{Result, invalid};

/// A read-only, row-major projection on the device of the workspace, from the start of a buffer.
pub enum Matrix {
    /// [Blocks](lattice_metal_runtime::u8_blocks) with 8-bit codes.
    U8(Buffer),
    /// BF16 weights.
    Bf16(Buffer),
}

/// A source must check both the checkpoint name and its original shape.
/// Matrices must remain immutable while a block or decoder holds them.
pub trait MetalWeights {
    /// Obtain the packed or BF16 matrix without expanding its rows.
    ///
    /// # Errors
    ///
    /// Return an error for a missing tensor, a wrong shape or unsupported storage.
    fn matrix(&mut self, name: &str, shape: [usize; 2]) -> Result<Matrix>;

    /// Obtain Q4 matrices of one shape from one buffer, a fixed distance apart in the order of
    /// `names`.
    ///
    /// # Errors
    ///
    /// Return an error for a missing tensor, a wrong shape or storage in another order.
    fn slots(&mut self, names: &[String], shape: [usize; 2]) -> Result<SlotMatrices>;

    /// Decode a small tensor in row-major order.
    ///
    /// # Errors
    ///
    /// Return an error for a missing tensor or an incompatible shape or type.
    fn values(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>>;
}

/// Small weights of the expected number, all of them finite.
pub(super) fn finite(
    source: &mut dyn MetalWeights,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>> {
    let data = source.values(name, shape)?;
    if data.len() != shape.iter().product::<usize>() || !data.iter().all(|v| v.is_finite()) {
        return Err(invalid(&format!(
            "wrong length or non-finite data in {name}"
        )));
    }
    Ok(data)
}

pub(super) fn upload(device: &Device, name: &str, values: &[f32]) -> Result<Buffer> {
    let bytes: &[u8] = bytemuck::cast_slice(values);
    upload_bytes(device, bytes.len(), name, [Ok(bytes)]).map_err(InferenceError::Inference)
}

pub(super) fn check_device(buffer: &Buffer, device_id: u64) -> Result<()> {
    if buffer.device().registry_id() != device_id {
        return Err(invalid("weights belong to another Metal device"));
    }
    Ok(())
}

enum Product {
    U8(U8Matrix),
    Bf16(DenseMatrix),
}

pub(super) struct Projection {
    product: Product,
    rows: usize,
    columns: usize,
}

impl Matrix {
    fn buffer(&self) -> &Buffer {
        let (Self::U8(buffer) | Self::Bf16(buffer)) = self;
        buffer
    }

    // Each range shares the fused input matrix. Separate contiguous destinations let the
    // convolution read a batch without a gather or a second copy of the input weights.
    pub(super) fn view(
        &self,
        device_id: u64,
        start: usize,
        rows: usize,
        columns: usize,
    ) -> Result<Projection> {
        check_device(self.buffer(), device_id)?;
        let product = match self {
            Self::U8(buffer) => {
                let offset = start as u64 * matrix_bytes::<U8>(1, columns)?;
                Product::U8(U8Matrix::new(buffer, offset, rows, columns)?)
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

    /// The matrix that scores experts. It must keep its BF16 weights, because a small change of a
    /// score can choose another expert.
    pub(super) fn router(&self, device_id: u64, shape: [usize; 2]) -> Result<DenseMatrix> {
        check_device(self.buffer(), device_id)?;
        match self {
            Self::Bf16(buffer) => DenseMatrix::new(buffer, 0, shape, DenseFormat::Bf16),
            Self::U8(_) => Err(invalid("a router needs BF16 weights")),
        }
    }
}

impl Projection {
    /// Multiply `count` consecutive rows.
    pub(super) fn encode<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        kernels: &Kernels,
        input: &'a Buffer,
        output: impl Into<At<'a>>,
        count: usize,
    ) -> Result<()> {
        let (from, to): (At<'a>, At<'a>) = (input.into(), output.into());
        if let Some((packed, dense)) = &kernels.grouped
            && let Some(group) = GemmGroup::standalone(self.rows, count)?
        {
            #[cfg(test)]
            kernels.products.set(kernels.products.get() + 1);
            return match &self.product {
                Product::U8(m) => packed.encode(enc, m, from, to, group),
                Product::Bf16(m) => dense.encode(enc, m, from, to, group),
            };
        }
        for i in 0..count {
            let row = |at: At<'a>, values: usize| At {
                offset: at.offset + (i * values * 4) as u64,
                ..at
            };
            let (x, y) = (row(from, self.columns), row(to, self.rows));
            #[cfg(test)]
            kernels.products.set(kernels.products.get() + 1);
            match &self.product {
                Product::U8(m) => kernels.blocks.encode(enc, m, x, y)?,
                Product::Bf16(m) => kernels.dense.encode(enc, m, x, y)?,
            }
        }
        Ok(())
    }
}

/// The token embedding. Its rows are read on the CPU, and only those of the tokens in use, so BF16
/// weights cost no time.
pub(super) struct Embedding {
    weights: Buffer,
    columns: usize,
}

impl Embedding {
    pub(super) fn new(matrix: Matrix, device_id: u64, [rows, columns]: [usize; 2]) -> Result<Self> {
        // Refuses a matrix that does not lie in its buffer.
        matrix.view(device_id, 0, rows, columns)?;
        let Matrix::Bf16(weights) = matrix else {
            return Err(invalid("an embedding needs BF16 weights"));
        };
        if weights.storage_mode() != MTLStorageMode::Shared {
            return Err(invalid("the embedding is not in shared memory"));
        }
        Ok(Self { weights, columns })
    }

    /// `token` must be one of the rows.
    pub(super) fn row(&self, token: usize) -> Vec<f32> {
        let bytes = 2 * self.columns;
        // SAFETY: `new` checked that all rows lie in this shared buffer, and nothing writes to
        // weights.
        let row = unsafe {
            let first = self.weights.contents().cast::<u8>();
            std::slice::from_raw_parts(first.add(token * bytes), bytes)
        };
        row.chunks_exact(2)
            .map(|b| bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    }
}
