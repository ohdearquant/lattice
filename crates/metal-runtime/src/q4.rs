//! Matrices in lattice's 4-bit format, multiplied on the GPU without expanding them.
//!
//! The kernels are in [`msl::GEMV_Q4`](crate::msl::GEMV_Q4).

use lattice_inference_core::InferenceError;
use metal::foreign_types::ForeignType;
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLSize};

use crate::{At, SIMD_LANES, scalar, simd_pipeline};

/// Weights of one row that share a scale and an offset.
pub const Q4_BLOCK_WEIGHTS: usize = 32;
/// Bytes of one block.
pub const Q4_BLOCK_BYTES: usize = 20;
/// Threads of the kernels that read 4-bit blocks: four simdgroups.
pub(crate) const Q4_THREADS: u64 = 4 * SIMD_LANES;

pub(crate) fn invalid(message: String) -> InferenceError {
    InferenceError::InvalidInput(message)
}

/// Bytes of a buffer that a kernel reads or writes.
#[derive(Clone, Copy)]
pub(crate) struct Span<'a> {
    buffer: &'a Buffer,
    start: u64,
    end: u64,
}

/// Refuse a range of `bytes` bytes from `offset` that does not lie in `buffer`.
pub(crate) fn check_range<'a>(
    name: &str,
    buffer: &'a Buffer,
    offset: u64,
    bytes: u64,
) -> Result<Span<'a>, InferenceError> {
    match offset.checked_add(bytes) {
        Some(end) if end <= buffer.length() => Ok(Span {
            buffer,
            start: offset,
            end,
        }),
        _ => Err(invalid(format!(
            "{name}: {bytes} bytes from {offset} do not lie in a buffer of {} bytes",
            buffer.length()
        ))),
    }
}

/// Refuse bytes that a kernel would read while it writes them.
pub(crate) fn check_apart(name: &str, a: Span<'_>, b: Span<'_>) -> Result<(), InferenceError> {
    if a.buffer.as_ptr() == b.buffer.as_ptr() && a.start < b.end && b.start < a.end {
        return Err(invalid(format!("{name} overlap")));
    }
    Ok(())
}

/// Refuse a byte distance that is not a multiple of 4. The kernels read the blocks as values of up
/// to 4 bytes.
pub(crate) fn check_aligned(name: &str, bytes: u64) -> Result<(), InferenceError> {
    if bytes.is_multiple_of(4) {
        return Ok(());
    }
    Err(invalid(format!(
        "{name}: {bytes} is not a multiple of 4 bytes"
    )))
}

/// Refuse a vector that is too long for a kernel in which every lane steps from one of its values to
/// another one [`SIMD_LANES`] further on. The step past the end must not wrap.
pub(crate) fn check_lanes(name: &str, width: usize) -> Result<(), InferenceError> {
    const LONGEST: usize = u32::MAX as usize - (SIMD_LANES as usize - 1);
    if width <= LONGEST {
        return Ok(());
    }
    Err(invalid(format!(
        "{name}: {width} values are more than {LONGEST}"
    )))
}

/// Refuse a buffer that holds fewer than `count` 32-bit values.
pub(crate) fn check_words<'a>(
    name: &str,
    buffer: &'a Buffer,
    count: usize,
) -> Result<Span<'a>, InferenceError> {
    check_range(name, buffer, 0, (count as u64).saturating_mul(4))
}

/// Bytes of a 4-bit matrix. Rows are packed without padding.
///
/// # Errors
///
/// Returns an error if a side is zero or too large, or if a row does not fill its last block.
pub fn q4_matrix_bytes(rows: usize, columns: usize) -> Result<u64, InferenceError> {
    if rows == 0 || columns == 0 || !columns.is_multiple_of(Q4_BLOCK_WEIGHTS) {
        return Err(invalid(format!(
            "a 4-bit matrix of {rows} by {columns} needs rows of whole blocks of {Q4_BLOCK_WEIGHTS}"
        )));
    }
    // The kernels count rows, columns and the bytes of a row in 32 bits.
    let row_bytes = (columns / Q4_BLOCK_WEIGHTS).checked_mul(Q4_BLOCK_BYTES);
    let bytes = row_bytes
        .filter(|&bytes| u32::try_from(bytes).is_ok() && u32::try_from(columns).is_ok())
        .filter(|_| u32::try_from(rows).is_ok_and(|rows| rows < u32::MAX))
        .and_then(|bytes| bytes.checked_mul(rows));
    bytes.map(|bytes| bytes as u64).ok_or_else(|| {
        invalid(format!(
            "a 4-bit matrix of {rows} by {columns} is too large"
        ))
    })
}

/// A pipeline whose threadgroups are four simdgroups of 32 lanes.
pub(crate) fn q4_pipeline(
    device: &Device,
    library: &Library,
    name: &str,
    runtime: fn(String) -> InferenceError,
) -> Result<ComputePipelineState, InferenceError> {
    simd_pipeline(device, library, name, Q4_THREADS, runtime)
}

/// A 4-bit matrix inside a buffer.
#[derive(Debug, Clone)]
pub struct Q4Matrix {
    buffer: Buffer,
    offset: u64,
    size: GemvQ4Params,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
struct GemvQ4Params {
    rows: u32,
    columns: u32,
}

impl Q4Matrix {
    /// The matrix whose first block starts `offset` bytes into `buffer`.
    ///
    /// # Errors
    ///
    /// Returns an error if the size is not valid ([`q4_matrix_bytes`]), if `offset` is not a
    /// multiple of 4, or if the matrix does not lie in the buffer.
    pub fn new(
        buffer: &Buffer,
        offset: u64,
        rows: usize,
        columns: usize,
    ) -> Result<Self, InferenceError> {
        let bytes = q4_matrix_bytes(rows, columns)?;
        check_aligned("4-bit matrix", offset)?;
        check_range("4-bit matrix", buffer, offset, bytes)?;
        Ok(Self {
            buffer: buffer.clone(),
            offset,
            size: GemvQ4Params {
                rows: rows as u32,
                columns: columns as u32,
            },
        })
    }

    /// Where the blocks lie, how many bytes they take, and the rows and columns.
    pub(crate) fn stored(&self) -> Result<(At<'_>, u64, [usize; 2]), InferenceError> {
        let sizes = [self.size.rows as usize, self.size.columns as usize];
        let place = At {
            buffer: &self.buffer,
            offset: self.offset,
        };
        Ok((place, q4_matrix_bytes(sizes[0], sizes[1])?, sizes))
    }
}

/// Columns that one simdgroup covers: 8 blocks. The kernel for narrow matrices takes no more.
const NARROW_COLUMNS: u32 = 8 * Q4_BLOCK_WEIGHTS as u32;

/// A kernel and the rows that one of its threadgroups computes.
#[derive(Clone)]
struct RowKernel {
    pipeline: ComputePipelineState,
    rows: u32,
}

/// Multiplies a 4-bit matrix with one vector.
pub struct GemvQ4 {
    wide: RowKernel,
    /// For at most [`NARROW_COLUMNS`] columns. It gives the same bits as `wide`.
    narrow: RowKernel,
}

impl GemvQ4 {
    /// Build the kernels from a library that contains [`msl::GEMV_Q4`](crate::msl::GEMV_Q4).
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
            wide: kernel("gemv_q4", 2)?,
            narrow: kernel("gemv_q4_narrow", 8)?,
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
        matrix: &Q4Matrix,
        input: impl Into<At<'a>>,
        output: impl Into<At<'a>>,
    ) -> Result<(), InferenceError> {
        let GemvQ4Params { rows, columns } = matrix.size;
        let (input, output) = (input.into(), output.into());
        let read = input.check("4-bit product input", Some(columns as usize), 4)?;
        let written = output.check("4-bit product output", Some(rows as usize), 4)?;
        check_apart("4-bit product input and output", read, written)?;
        let bytes = q4_matrix_bytes(rows as usize, columns as usize)?;
        let stored = check_range("4-bit matrix", &matrix.buffer, matrix.offset, bytes)?;
        check_apart("4-bit matrix and product", stored, written)?;
        let kernel = self.kernel(columns);
        enc.set_compute_pipeline_state(&kernel.pipeline);
        input.bind(enc, 0);
        enc.set_buffer(1, Some(&matrix.buffer), matrix.offset);
        output.bind(enc, 2);
        scalar(enc, 3, &matrix.size);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(rows.div_ceil(kernel.rows)), 1, 1),
            MTLSize::new(Q4_THREADS, 1, 1),
        );
        Ok(())
    }
}

/// Multiplies a 4-bit matrix by 2 to 1,024 vectors in one dispatch.
pub struct GemmQ4(crate::gemm::Products);

impl GemmQ4 {
    /// Build the two tile sizes from a library containing [`msl::GEMM`](crate::msl::GEMM).
    ///
    /// # Errors
    ///
    /// Returns an error if a kernel is missing or the device cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        crate::gemm::Products::new(device, library, runtime, ["gemm_q4_8", "gemm_q4_32"]).map(Self)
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
        matrix: &Q4Matrix,
        input: impl Into<At<'a>>,
        output: impl Into<At<'a>>,
        group: crate::GemmGroup,
    ) -> Result<(), InferenceError> {
        let (weights, bytes, [rows, columns]) = matrix.stored()?;
        self.0.encode(
            enc,
            group.plan(rows, columns)?,
            weights,
            bytes,
            input.into(),
            output.into(),
        )
    }
}

#[cfg(test)]
mod tests;
