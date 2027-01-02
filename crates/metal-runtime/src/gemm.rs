//! Host checks and dispatch shared by the two packed prompt products.

use lattice_inference_core::InferenceError;
use metal::{
    ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLGPUFamily, MTLSize,
};

use crate::q4::{check_apart, check_range, invalid};
use crate::{At, scalar, simd_pipeline};

const THREADS: u32 = 128;
const WIDTH: u32 = 32;

/// Consecutive inputs to the same grouped matrix product.
///
/// When a selector returns `Ok(None)`, use the single-vector kernel for each input.
#[derive(Clone, Copy, Debug)]
pub struct GemmGroup {
    vectors: usize,
    tile: u32,
}

impl GemmGroup {
    /// Choose the vector tile for a standalone matrix with `rows` output rows.
    ///
    /// # Errors
    ///
    /// Returns an error for zero rows, more than `u32::MAX` rows, or a count outside 1..=1024.
    pub fn standalone(rows: usize, vectors: usize) -> Result<Option<Self>, InferenceError> {
        if !(1..=u32::MAX as usize).contains(&rows) || !(1..=1024).contains(&vectors) {
            return Err(invalid(format!(
                "unsupported grouped product {rows} rows, {vectors} vectors"
            )));
        }
        // Where one grouped product overtakes one product per vector, timed on an Apple M6 with
        // the matrices of Qwen4. Few output rows keep only a few threadgroups busy.
        let from = match rows {
            512.. => 8,
            256.. => 24,
            _ => 64,
        };
        if vectors < from {
            return Ok(None);
        }
        // Up to 16 vectors leave at least half of a tile of 32 empty. Beyond that, compare both
        // dimensions on the same 32-by-32 grid.
        let groups = (rows as u64).div_ceil(32) * (vectors as u64).div_ceil(32);
        let tile = if vectors <= 16 || groups <= 24 { 8 } else { 32 };
        Ok(Some(Self { vectors, tile }))
    }

    /// Choose the vector tile for one of many experts dispatched together.
    ///
    /// # Errors
    ///
    /// Returns an error outside 1..=1024 vectors.
    pub fn expert(vectors: usize) -> Result<Option<Self>, InferenceError> {
        let tile = match vectors {
            1..=2 => return Ok(None),
            3..=16 => 8,
            17..=1024 => 32,
            _ => return Err(invalid(format!("unsupported expert group {vectors}"))),
        };
        Ok(Some(Self { vectors, tile }))
    }

    // A router with 256 rows of 2,048 columns changes over before the 24 vectors above. On an
    // Apple M6, single products win at 8 vectors and tiles of 8 from 16.
    pub(crate) fn router(rows: usize, vectors: usize) -> Result<Option<Self>, InferenceError> {
        let group = Self::standalone(rows, vectors)?.unwrap_or(Self { vectors, tile: 8 });
        Ok((vectors >= 16).then_some(group))
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn tiled(vectors: usize, tile: u32) -> Option<Self> {
        (matches!(tile, 8 | 32) && (2..=1024).contains(&vectors)).then_some(Self { vectors, tile })
    }

    pub(crate) fn plan(self, rows: usize, columns: usize) -> Result<Plan, InferenceError> {
        Ok(Plan {
            shape: Shape::new([self.vectors, rows, columns])?,
            tile: self.tile,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(crate) struct Shape {
    pub(crate) vectors: u32,
    pub(crate) rows: u32,
    pub(crate) columns: u32,
}

impl Shape {
    pub(crate) fn new(sizes: [usize; 3]) -> Result<Self, InferenceError> {
        let error = || invalid(format!("unsupported grouped product {sizes:?}"));
        let [Ok(vectors), Ok(rows), Ok(columns)] = sizes.map(u32::try_from) else {
            return Err(error());
        };
        // Products of at least two vectors also leave room for the last padded K step.
        // The dispatch must fit in 32 bits even after padding to whole threadgroups.
        if !(2..=1024).contains(&vectors)
            || rows == 0
            || columns == 0
            || vectors.checked_mul(columns).is_none()
            || vectors.checked_mul(rows).is_none()
            || rows.div_ceil(WIDTH).checked_mul(THREADS).is_none()
        {
            return Err(error());
        }
        Ok(Self {
            vectors,
            rows,
            columns,
        })
    }
}

/// Refuse vectors or `bytes` bytes of weights outside their buffers, and an output that overlaps
/// either factor.
pub(crate) fn check_product(
    shape: Shape,
    weights: At<'_>,
    bytes: u64,
    input: At<'_>,
    output: At<'_>,
) -> Result<(), InferenceError> {
    let count = |width: u32| Some((shape.vectors * width) as usize);
    let read = input.check("grouped input", count(shape.columns), 4)?;
    let written = output.check("grouped output", count(shape.rows), 4)?;
    let stored = check_range("grouped weights", weights.buffer, weights.offset, bytes)?;
    check_apart("grouped input and output", read, written)?;
    check_apart("grouped weights and output", stored, written)
}

pub(crate) struct Plan {
    shape: Shape,
    tile: u32,
}

impl Plan {
    fn groups(&self) -> MTLSize {
        MTLSize::new(
            self.shape.rows.div_ceil(WIDTH).into(),
            self.shape.vectors.div_ceil(self.tile).into(),
            1,
        )
    }
}

pub(crate) struct Products {
    short: ComputePipelineState,
    long: ComputePipelineState,
}

impl Products {
    pub(crate) fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
        names: [&str; 2],
    ) -> Result<Self, InferenceError> {
        if !device.supports_family(MTLGPUFamily::Apple7) {
            return Err(runtime("grouped products require Apple7 or later".into()));
        }
        let pipeline = |name| simd_pipeline(device, library, name, THREADS.into(), runtime);
        Ok(Self {
            short: pipeline(names[0])?,
            long: pipeline(names[1])?,
        })
    }

    pub(crate) fn encode(
        &self,
        enc: &ComputeCommandEncoderRef,
        plan: Plan,
        weights: At<'_>,
        bytes: u64,
        input: At<'_>,
        output: At<'_>,
    ) -> Result<(), InferenceError> {
        let shape = plan.shape;
        check_product(shape, weights, bytes, input, output)?;

        enc.set_compute_pipeline_state(if plan.tile == 8 {
            &self.short
        } else {
            &self.long
        });
        input.bind(enc, 0);
        weights.bind(enc, 1);
        output.bind(enc, 2);
        scalar(enc, 3, &shape);
        enc.dispatch_thread_groups(plan.groups(), MTLSize::new(THREADS.into(), 1, 1));
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
