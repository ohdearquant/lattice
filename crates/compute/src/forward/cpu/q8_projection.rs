//! Products with a fixed matrix in 8-bit integers.
//!
//! `c[i][j] = a[i] . w[j]`, where every row of `a` and of `w` is rounded to whole steps of a scale of
//! its own. The integer sums are exact and each float operation is a single rounded step, so every
//! kernel gives the same bits. The decision is ADR-127.
#![cfg_attr(
    not(any(test, target_arch = "aarch64")),
    expect(dead_code, reason = "no kernel is built for this CPU")
)]

use lattice_inference_core::InferenceError;
use lattice_weights::q8_weights::Q8Matrix;

#[cfg(target_arch = "aarch64")]
mod neon;

/// Outputs of a tile, and the most input rows of one.
const TILE: usize = 8;
/// Outputs whose weights stay in the cache while all input rows pass. A multiple of [`TILE`].
const OUTPUT_BLOCK: usize = 256;
/// Most columns whose products always fit a 32-bit sum.
const MAX_COLUMNS: usize = (i32::MAX / (127 * 127)) as usize;
/// 2^-120. A row with a smaller largest magnitude counts as zero, which keeps 127 divided by that
/// magnitude finite.
const SMALLEST_PEAK: f32 = f32::from_bits((127 - 120) << 23);

/// Sums of a tile: `sums[row][output]`.
type Sums = [[i32; TILE]; TILE];

/// What depends on the instructions of the CPU.
struct Kernel {
    /// Columns that one step of `tile` takes. Packed rows are filled up to a multiple of it.
    group: usize,
    /// [`pack`] for `group` columns.
    pack: fn(&[i8], usize, usize, &mut [i8]),
    /// Writes the steps of a row and returns its scale.
    ///
    /// # Safety
    ///
    /// The CPU must have the instructions of the kernel.
    quantize: unsafe fn(&[f32], &mut [i8]) -> f32,
    /// Adds up the products of 2, 4 or 8 packed input rows with [`TILE`] packed outputs.
    ///
    /// # Safety
    ///
    /// The CPU must have the instructions of the kernel.
    tile: unsafe fn(usize, &[i8], &[i8], &mut Sums),
}

impl Kernel {
    fn detect() -> Result<&'static Self, InferenceError> {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                return Ok(&neon::MMLA);
            }
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                return Ok(&neon::DOT);
            }
        }
        Err(InferenceError::Inference(
            "8-bit projections need an aarch64 CPU with the feature i8mm or dotprod".into(),
        ))
    }
}

/// The scale of a row and the factor that turns its values into steps, from its largest magnitude.
///
/// A row that is not finite needs no case of its own: its scale is NaN or infinite, all its steps are
/// zero because a NaN converts to 0, and zero times that scale is NaN.
fn scale_of(peak: f32) -> (f32, f32) {
    if peak < SMALLEST_PEAK {
        (0.0, 0.0)
    } else {
        (peak / 127.0, 127.0 / peak)
    }
}

/// Interleave `rows` by `G` columns: `out[step][row][G]`. `out` starts as zeros and has room for
/// `height` rows; missing rows and columns stay zero.
fn pack<const G: usize>(rows: &[i8], columns: usize, height: usize, out: &mut [i8]) {
    for (at, row) in rows.chunks_exact(columns).enumerate() {
        let (groups, rest) = row.as_chunks::<G>();
        for (step, group) in groups.iter().enumerate() {
            out[(step * height + at) * G..][..G].copy_from_slice(group);
        }
        if !rest.is_empty() {
            out[(groups.len() * height + at) * G..][..rest.len()].copy_from_slice(rest);
        }
    }
}

/// A fixed matrix in 8 bits, packed for the instructions of this CPU.
pub struct Q8Projection {
    kernel: &'static Kernel,
    columns: usize,
    outputs: usize,
    /// Tiles of [`TILE`] outputs, one after another.
    codes: Vec<i8>,
    /// The scale of each output, filled up to whole tiles.
    scales: Vec<[f32; TILE]>,
}

/// Memory of [`Q8Projection::apply`] that later calls can use again.
#[derive(Debug, Default)]
pub struct Q8ProjectionScratch {
    rows: Vec<i8>,
    tiles: Vec<i8>,
    scales: Vec<f32>,
}

impl Q8Projection {
    /// Pack a matrix whose rows are outputs.
    ///
    /// # Errors
    ///
    /// Returns an error if the CPU has neither `i8mm` nor `dotprod`, if the matrix is empty, has more
    /// than 133,144 columns or holds the value -128 or a scale that is not finite, or if its lengths
    /// do not fit its shape.
    pub fn new(matrix: &Q8Matrix) -> Result<Self, InferenceError> {
        Self::with_kernel(Kernel::detect()?, matrix)
    }

    fn with_kernel(kernel: &'static Kernel, matrix: &Q8Matrix) -> Result<Self, InferenceError> {
        let (outputs, columns) = (matrix.rows, matrix.cols);
        let invalid = |what: &str| {
            Err(InferenceError::InvalidInput(format!(
                "8-bit projection of {outputs} rows and {columns} columns: {what}"
            )))
        };
        if outputs == 0 || columns == 0 || columns > MAX_COLUMNS {
            return invalid("the shape is not supported");
        }
        if outputs.checked_mul(columns) != Some(matrix.data.len()) || matrix.scales.len() != outputs
        {
            return invalid("the lengths do not fit the shape");
        }
        if matrix.data.contains(&i8::MIN) || !matrix.scales.iter().all(|scale| scale.is_finite()) {
            return invalid("a weight is -128 or a scale is not finite");
        }
        let width = columns.next_multiple_of(kernel.group);
        let mut codes = vec![0; outputs.next_multiple_of(TILE) * width];
        for (rows, tile) in
            (matrix.data.chunks(TILE * columns)).zip(codes.chunks_exact_mut(TILE * width))
        {
            (kernel.pack)(rows, columns, TILE, tile);
        }
        let scales = matrix.scales.chunks(TILE).map(|some| {
            let mut scales = [0.0; TILE];
            scales[..some.len()].copy_from_slice(some);
            scales
        });
        Ok(Self {
            kernel,
            columns,
            outputs,
            codes,
            scales: scales.collect(),
        })
    }

    /// Values of an input row.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// Values of an output row.
    pub fn outputs(&self) -> usize {
        self.outputs
    }

    /// Write the product of each row of `a` to the same row of `c`, on the calling thread.
    ///
    /// Every output of a row that holds a NaN or an infinity is NaN. A row whose largest magnitude is
    /// below 2^-120 counts as zero.
    ///
    /// # Panics
    ///
    /// Panics if `a` does not hold whole rows or if `c` does not hold as many.
    pub fn apply(&self, a: &[f32], c: &mut [f32], scratch: &mut Q8ProjectionScratch) {
        let &Self {
            kernel,
            columns,
            outputs,
            ..
        } = self;
        assert!(a.len().is_multiple_of(columns), "input rows are not whole");
        assert_eq!(c.len(), a.len() / columns * outputs, "output rows");

        let width = columns.next_multiple_of(kernel.group);
        let Q8ProjectionScratch {
            rows,
            tiles,
            scales,
        } = scratch;
        rows.resize(TILE * columns, 0);
        tiles.clear();
        scales.clear();
        for a in a.chunks(TILE * columns) {
            for (a, codes) in a.chunks_exact(columns).zip(rows.chunks_exact_mut(columns)) {
                // SAFETY: `with_kernel` got a kernel that this CPU can run.
                scales.push(unsafe { (kernel.quantize)(a, codes) });
            }
            let height = match a.len() / columns {
                0..=2 => 2,
                3..=4 => 4,
                _ => TILE,
            };
            let start = tiles.len();
            tiles.resize(start + height * width, 0);
            (kernel.pack)(&rows[..a.len()], columns, height, &mut tiles[start..]);
        }

        let blocks = self.codes.chunks(OUTPUT_BLOCK * width);
        for (block, (weights, weight_scales)) in blocks
            .zip(self.scales.chunks(OUTPUT_BLOCK / TILE))
            .enumerate()
        {
            for (tile, scales) in tiles
                .chunks(TILE * width)
                .zip(scales.chunks(TILE))
                .enumerate()
            {
                let (inputs, scales) = scales;
                let outputs_of = weights.chunks_exact(TILE * width).zip(weight_scales);
                for (at, (weights, weight_scales)) in outputs_of.enumerate() {
                    let mut sums = [[0; TILE]; TILE];
                    // SAFETY: as above.
                    unsafe { (kernel.tile)(inputs.len() / width, inputs, weights, &mut sums) };
                    let first = block * OUTPUT_BLOCK + at * TILE;
                    let end = outputs.min(first + TILE);
                    for (row, (sums, scale)) in sums.iter().zip(scales).enumerate() {
                        let values: [f32; TILE] =
                            std::array::from_fn(|j| sums[j] as f32 * (scale * weight_scales[j]));
                        let start = (tile * TILE + row) * outputs;
                        let c = &mut c[start + first..start + end];
                        match c.first_chunk_mut() {
                            Some(c) => *c = values,
                            None => c.copy_from_slice(&values[..end - first]),
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
