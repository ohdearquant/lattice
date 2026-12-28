//! Grouped products with both factors rounded to half precision.
//!
//! The matrix units of the Apple M5 and later GPUs multiply half-precision factors several times
//! faster than the kernels of [`GemmQ4`](crate::q4::GemmQ4) multiply FP32 ones. The sums stay in
//! FP32. Rounding changes a factor by at most one part in 2,048, except where it is too small for a
//! normal half-precision value.

use lattice_inference_core::InferenceError;
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, MTLSize};
use objc::runtime::{BOOL, NO, Sel};

use crate::context::floats;
use crate::gemm::{Shape, check_product};
use crate::q4::{Q4_BLOCK_BYTES, Q4Matrix, check_range, invalid};
use crate::{At, bind, compile_library, msl, scalar, simd_pipeline};

const THREADS: u32 = 128;
/// Weight rows and columns of a tile, as in the shader.
const SIDE: u32 = 64;
/// The vectors per tile of each kernel.
const TILES: [u32; 3] = [16, 32, 64];

/// Whether the GPU has matrix units.
fn matrix_units(
    device: &Device,
    runtime: fn(String) -> InferenceError,
) -> Result<bool, InferenceError> {
    // `metal` ends at the family before.
    const APPLE10: i64 = 1010;
    // SAFETY: the method takes an MTLGPUFamily, which is an NSInteger, and returns a BOOL.
    let answer: BOOL = unsafe {
        objc::Message::send_message(&**device, Sel::register("supportsFamily:"), (APPLE10,))
    }
    .map_err(|error| runtime(format!("the GPU family is unknown: {error}")))?;
    Ok(answer != NO)
}

/// Room for the rounded inputs of one product at a time.
pub struct HalfInputs {
    values: Buffer,
    /// What the products of each vector are multiplied with, to undo the scaling of its values.
    scales: Buffer,
}

impl HalfInputs {
    /// Room for products of up to `vectors` vectors with up to `columns` values each.
    ///
    /// # Errors
    ///
    /// Returns an error if the size overflows or the device cannot allocate a buffer.
    pub fn new(device: &Device, vectors: usize, columns: usize) -> Result<Self, InferenceError> {
        // An overflow stays one: no buffer has room for so many values.
        let padded = |n: usize| {
            n.checked_next_multiple_of(SIDE as usize)
                .unwrap_or(usize::MAX)
        };
        Ok(Self {
            // An f32 has room for two values.
            values: floats(
                device,
                "half-precision inputs",
                &[padded(vectors), padded(columns) / 2],
            )?,
            scales: floats(device, "input scales", &[vectors])?,
        })
    }
}

/// The kernel for a product, by its place in [`TILES`].
///
/// Timed on an Apple M6 with 4-bit matrices of 2,048 columns: a tile that the vectors do not half
/// fill wastes more than it saves, and few tiles of 64 vectors keep only a few threadgroups busy.
fn tile(vectors: u32, rows: u32) -> usize {
    let groups = u64::from(vectors.div_ceil(SIDE)) * u64::from(rows.div_ceil(SIDE));
    match vectors {
        ..=16 => 0,
        17..=32 => 1,
        _ if groups <= 16 => 1,
        _ => 2,
    }
}

/// Multiplies a 4-bit matrix by 2 to 1,024 vectors on the matrix units.
pub struct HalfGemmQ4 {
    inputs: ComputePipelineState,
    products: [ComputePipelineState; TILES.len()],
}

impl HalfGemmQ4 {
    /// Build the kernels, or return `None` if the GPU has no matrix units.
    ///
    /// # Errors
    ///
    /// Returns an error if the shaders do not compile or the device cannot run them.
    pub fn new(
        device: &Device,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Option<Self>, InferenceError> {
        if !matrix_units(device, runtime)? {
            return Ok(None);
        }
        let library = compile_library(device, msl::GEMM_HALF, runtime)?;
        let pipeline = |name| simd_pipeline(device, &library, name, THREADS.into(), runtime);
        Ok(Some(Self {
            inputs: pipeline("gemm_half_inputs")?,
            products: [
                pipeline("gemm_half_q4_16")?,
                pipeline("gemm_half_q4_32")?,
                pipeline("gemm_half_q4_64")?,
            ],
        }))
    }

    /// Whether half precision has a value for every weight of `matrix`. The products of another
    /// matrix need the FP32 kernels: a weight above 65,504 would become an infinity here.
    ///
    /// # Errors
    ///
    /// Returns an error if the matrix is not in shared memory.
    ///
    /// # Safety
    ///
    /// No submitted command or other thread may write the matrix during the call.
    pub unsafe fn fits(matrix: &Q4Matrix) -> Result<bool, InferenceError> {
        // 4,096. A smaller scale and offset leave no weight above 16 × 4,094 = 65,504.
        const LIMIT: u16 = 0x6c00;
        let (weights, bytes, _) = matrix.stored()?;
        let start = weights.buffer.contents().cast::<u8>();
        if start.is_null() {
            return Err(invalid("a 4-bit matrix is not in shared memory".into()));
        }
        // SAFETY: `Q4Matrix::new` checked that the blocks lie in the buffer, and the caller keeps
        // every writer away.
        let blocks = unsafe {
            std::slice::from_raw_parts(start.add(weights.offset as usize), bytes as usize)
        };
        Ok(blocks.chunks_exact(Q4_BLOCK_BYTES).all(|block| {
            let below = |at| u16::from_le_bytes([block[at], block[at + 1]]) & 0x7fff < LIMIT;
            below(0) && below(2)
        }))
    }

    /// Multiply `vectors` consecutive FP32 inputs by `matrix` and write the FP32 results
    /// consecutively in the same order, as [`GemmQ4::encode`](crate::q4::GemmQ4::encode) does.
    /// The matrix must [fit](Self::fits).
    /// The commands of `enc` must run in order: `rounded` is written and then read.
    ///
    /// # Errors
    ///
    /// Returns an error before encoding if the product is too large for the kernels or for
    /// `rounded`, a buffer range is invalid, or the output overlaps the input or the matrix.
    pub fn encode<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        matrix: &Q4Matrix,
        input: impl Into<At<'a>>,
        output: impl Into<At<'a>>,
        vectors: usize,
        rounded: &HalfInputs,
    ) -> Result<(), InferenceError> {
        let (input, output) = (input.into(), output.into());
        let (weights, bytes, [rows, columns]) = matrix.stored()?;
        let shape = Shape::new([vectors, rows, columns])?;
        check_product(shape, weights, bytes, input, output)?;
        let padded = |n: u32| u64::from(n).next_multiple_of(SIDE.into());
        let values = padded(shape.vectors) * padded(shape.columns);
        // The kernels index the padded inputs with an int.
        if i32::try_from(values).is_err() {
            return Err(invalid(format!(
                "unsupported half-precision inputs {vectors} by {columns}"
            )));
        }
        check_range("half-precision inputs", &rounded.values, 0, 2 * values)?;
        check_range(
            "input scales",
            &rounded.scales,
            0,
            4 * u64::from(shape.vectors),
        )?;

        let threads = MTLSize::new(THREADS.into(), 1, 1);
        enc.set_compute_pipeline_state(&self.inputs);
        input.bind(enc, 0);
        bind(enc, 1, &rounded.values);
        bind(enc, 2, &rounded.scales);
        scalar(enc, 3, &shape);
        enc.dispatch_thread_groups(MTLSize::new(shape.vectors.into(), 1, 1), threads);

        let kernel = tile(shape.vectors, shape.rows);
        enc.set_compute_pipeline_state(&self.products[kernel]);
        bind(enc, 0, &rounded.values);
        weights.bind(enc, 1);
        output.bind(enc, 2);
        scalar(enc, 3, &shape);
        bind(enc, 4, &rounded.scales);
        enc.dispatch_thread_groups(
            MTLSize::new(
                shape.rows.div_ceil(SIDE).into(),
                shape.vectors.div_ceil(TILES[kernel]).into(),
                1,
            ),
            threads,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
