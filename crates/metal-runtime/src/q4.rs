//! Matrices in lattice's 4-bit format, multiplied on the GPU without expanding them.
//!
//! A [block](crate::blocks) takes 20 bytes. The kernels are in
//! [`msl::GEMV_Q4`](crate::msl::GEMV_Q4) and [`msl::GEMM`](crate::msl::GEMM), and those for GPUs
//! with matrix units in [`msl::GEMM_HALF`](crate::msl::GEMM_HALF).

use lattice_inference_core::InferenceError;
use metal::foreign_types::ForeignType;
use metal::{Buffer, ComputePipelineState, Device, Library};

use crate::blocks::{
    BLOCK_WEIGHTS, BlockFormat, BlockMatrix, GemmBlocks, GemvBlocks, matrix_bytes,
};
use crate::{SIMD_LANES, simd_pipeline};

/// Weights of one row that share a scale and an offset.
pub const Q4_BLOCK_WEIGHTS: usize = BLOCK_WEIGHTS;
/// Bytes of one block.
pub const Q4_BLOCK_BYTES: usize = Q4::BLOCK_BYTES;
/// Threads of the kernels that read blocks for one vector: four simdgroups.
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
    matrix_bytes::<Q4>(rows, columns)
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

/// Blocks with 4-bit codes, the first of two in the low half of a byte.
#[derive(Debug, Clone, Copy)]
pub struct Q4;

impl crate::blocks::sealed::Format for Q4 {}

impl BlockFormat for Q4 {
    const BITS: usize = 4;
    const GEMV: [&'static str; 2] = ["gemv_q4", "gemv_q4_narrow"];
    const GEMM: [&'static str; 2] = ["gemm_q4_8", "gemm_q4_32"];
}

/// A 4-bit matrix inside a buffer.
pub type Q4Matrix = BlockMatrix<Q4>;
/// Multiplies a 4-bit matrix with one vector.
pub type GemvQ4 = GemvBlocks<Q4>;
/// Multiplies a 4-bit matrix by 2 to 1,024 vectors in one dispatch.
pub type GemmQ4 = GemmBlocks<Q4>;
