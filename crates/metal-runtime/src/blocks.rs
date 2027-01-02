//! Matrices stored in blocks of 32 weights, multiplied on the GPU without expanding them.
//!
//! A block holds 32 adjacent weights of one row: a half scale, a half offset and one code for each
//! weight. `weight = code * scale + offset`. Rows are packed without padding. The formats are
//! [`Q4`](crate::q4::Q4) and [`U8`](crate::u8_blocks::U8).

use std::marker::PhantomData;

use lattice_inference_core::InferenceError;
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLSize};

use crate::q4::{Q4_THREADS, check_aligned, check_apart, check_range, invalid, q4_pipeline};
use crate::{At, scalar};

/// Weights of one row that share a scale and an offset.
pub const BLOCK_WEIGHTS: usize = 32;

/// Keeps the formats to those whose bytes the kernels of this crate can read.
pub(crate) mod sealed {
    pub trait Format {}
}

/// The codes of a block, and the kernels that read them. Only this crate implements it.
pub trait BlockFormat: sealed::Format {
    /// Bits of one code.
    const BITS: usize;
    /// Bytes of one block.
    const BLOCK_BYTES: usize = 4 + BLOCK_WEIGHTS * Self::BITS / 8;
    /// The kernels of [`GemvBlocks`]: for all widths and for narrow matrices.
    const GEMV: [&'static str; 2];
    /// The kernels of [`GemmBlocks`]: for tiles of 8 and of 32 vectors.
    const GEMM: [&'static str; 2];
}

/// Bytes of a matrix. Rows are packed without padding.
///
/// # Errors
///
/// Returns an error if a side is zero or too large, or if a row does not fill its last block.
pub fn matrix_bytes<F: BlockFormat>(rows: usize, columns: usize) -> Result<u64, InferenceError> {
    if rows == 0 || columns == 0 || !columns.is_multiple_of(BLOCK_WEIGHTS) {
        return Err(invalid(format!(
            "a {}-bit matrix of {rows} by {columns} needs rows of whole blocks of {BLOCK_WEIGHTS}",
            F::BITS
        )));
    }
    // The kernels count rows, columns and the bytes of a row in 32 bits.
    let row_bytes = (columns / BLOCK_WEIGHTS).checked_mul(F::BLOCK_BYTES);
    let bytes = row_bytes
        .filter(|&bytes| u32::try_from(bytes).is_ok() && u32::try_from(columns).is_ok())
        .filter(|_| u32::try_from(rows).is_ok_and(|rows| rows < u32::MAX))
        .and_then(|bytes| bytes.checked_mul(rows));
    bytes.map(|bytes| bytes as u64).ok_or_else(|| {
        invalid(format!(
            "a {}-bit matrix of {rows} by {columns} is too large",
            F::BITS
        ))
    })
}

/// A matrix of blocks inside a buffer.
#[derive(Debug, Clone)]
pub struct BlockMatrix<F> {
    buffer: Buffer,
    offset: u64,
    size: GemvParams,
    format: PhantomData<F>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
struct GemvParams {
    rows: u32,
    columns: u32,
}

impl<F: BlockFormat> BlockMatrix<F> {
    /// The matrix whose first block starts `offset` bytes into `buffer`.
    ///
    /// # Errors
    ///
    /// Returns an error if the size is not valid ([`matrix_bytes`]), if `offset` is not a
    /// multiple of 4, or if the matrix does not lie in the buffer.
    pub fn new(
        buffer: &Buffer,
        offset: u64,
        rows: usize,
        columns: usize,
    ) -> Result<Self, InferenceError> {
        let bytes = matrix_bytes::<F>(rows, columns)?;
        check_aligned("matrix of blocks", offset)?;
        check_range("matrix of blocks", buffer, offset, bytes)?;
        Ok(Self {
            buffer: buffer.clone(),
            offset,
            size: GemvParams {
                rows: rows as u32,
                columns: columns as u32,
            },
            format: PhantomData,
        })
    }

    /// Where the blocks lie, how many bytes they take, and the rows and columns.
    pub(crate) fn stored(&self) -> Result<(At<'_>, u64, [usize; 2]), InferenceError> {
        let sizes = [self.size.rows as usize, self.size.columns as usize];
        let place = At {
            buffer: &self.buffer,
            offset: self.offset,
        };
        Ok((place, matrix_bytes::<F>(sizes[0], sizes[1])?, sizes))
    }
}

/// Columns that one simdgroup covers: 8 blocks. The kernel for narrow matrices takes no more.
const NARROW_COLUMNS: u32 = 8 * BLOCK_WEIGHTS as u32;

/// A kernel and the rows that one of its threadgroups computes.
#[derive(Clone)]
struct RowKernel {
    pipeline: ComputePipelineState,
    rows: u32,
}

/// Multiplies a matrix of blocks with one vector.
pub struct GemvBlocks<F> {
    wide: RowKernel,
    /// For at most [`NARROW_COLUMNS`] columns. It gives the same bits as `wide`.
    narrow: RowKernel,
    format: PhantomData<F>,
}

impl<F: BlockFormat> GemvBlocks<F> {
    /// Build the kernels from a library that contains [`BlockFormat::GEMV`].
    ///
    /// # Errors
    ///
    /// Returns an error if the library lacks a kernel or the device cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        let kernel = |name, rows| {
            q4_pipeline(device, library, name, runtime).map(|pipeline| RowKernel { pipeline, rows })
        };
        Ok(Self {
            wide: kernel(F::GEMV[0], 2)?,
            narrow: kernel(F::GEMV[1], 8)?,
            format: PhantomData,
        })
    }

    fn kernel(&self, columns: u32) -> &RowKernel {
        if columns <= NARROW_COLUMNS {
            &self.narrow
        } else {
            &self.wide
        }
    }

    /// Encode `output = matrix * input`.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a vector does not lie in its buffer or if the output
    /// overlaps the input or the matrix.
    pub fn encode<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        matrix: &BlockMatrix<F>,
        input: impl Into<At<'a>>,
        output: impl Into<At<'a>>,
    ) -> Result<(), InferenceError> {
        let (input, output) = (input.into(), output.into());
        let (weights, bytes, [rows, columns]) = matrix.stored()?;
        let read = input.check("matrix product input", Some(columns), 4)?;
        let written = output.check("matrix product output", Some(rows), 4)?;
        check_apart("matrix product input and output", read, written)?;
        let stored = check_range("matrix of blocks", weights.buffer, weights.offset, bytes)?;
        check_apart("matrix of blocks and product", stored, written)?;
        let kernel = self.kernel(matrix.size.columns);
        enc.set_compute_pipeline_state(&kernel.pipeline);
        input.bind(enc, 0);
        weights.bind(enc, 1);
        output.bind(enc, 2);
        scalar(enc, 3, &matrix.size);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(matrix.size.rows.div_ceil(kernel.rows)), 1, 1),
            MTLSize::new(Q4_THREADS, 1, 1),
        );
        Ok(())
    }
}

/// Multiplies a matrix of blocks by 2 to 1,024 vectors in one dispatch.
pub struct GemmBlocks<F> {
    products: crate::gemm::Products,
    format: PhantomData<F>,
}

impl<F: BlockFormat> GemmBlocks<F> {
    /// Build the two tile sizes from a library that contains [`BlockFormat::GEMM`].
    ///
    /// # Errors
    ///
    /// Returns an error if a kernel is missing or the device cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            products: crate::gemm::Products::new(device, library, runtime, F::GEMM)?,
            format: PhantomData,
        })
    }

    /// Multiply the consecutive FP32 inputs of `group` by `matrix` and write the results
    /// consecutively in the same order. Each input has one float per matrix column, each
    /// output one per row. Both offsets are byte offsets divisible by four.
    ///
    /// # Errors
    ///
    /// Returns an error before encoding if the dispatch or element counts exceed 32 bits,
    /// a buffer range is invalid, or the output overlaps either input.
    pub fn encode<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        matrix: &BlockMatrix<F>,
        input: impl Into<At<'a>>,
        output: impl Into<At<'a>>,
        group: crate::GemmGroup,
    ) -> Result<(), InferenceError> {
        let (weights, bytes, [rows, columns]) = matrix.stored()?;
        self.products.encode(
            enc,
            group.plan(rows, columns)?,
            weights,
            bytes,
            input.into(),
            output.into(),
        )
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
