//! Several queries over the same RMS-normalized states.
//!
//! The kernel is [`msl::STATE_MIXTURE`](crate::msl::STATE_MIXTURE).

use lattice_inference_core::InferenceError;
use metal::{ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLSize};

use crate::q4::{check_apart, invalid};
use crate::{At, SIMD_LANES, elements, scalar, simd_pipeline};

// The array sizes and strides in `shaders/state_mixture.metal` repeat these limits.
const STATES: usize = 8;
const QUERIES: usize = 4;
const THREADS: u64 = STATES as u64 * SIMD_LANES;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct MixtureParams {
    width: u32,
    states: u32,
    queries: u32,
    epsilon: f32,
    scale: f32,
}

/// Attention with normalized states as both keys and values.
pub struct MixtureKernel {
    pipeline: ComputePipelineState,
}

impl MixtureKernel {
    /// Build the kernel from a library containing [`msl::STATE_MIXTURE`](crate::msl::STATE_MIXTURE).
    ///
    /// # Errors
    ///
    /// Returns an error if the library lacks the kernel or the device cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            pipeline: simd_pipeline(device, library, "state_mixture", THREADS, runtime)?,
        })
    }

    /// Mix one to eight states for each of one to four queries of a single token.
    /// Each input holds `width` f32 values. Output rows are consecutive in query order.
    /// Each state is divided by the square root of its mean square plus `epsilon`.
    /// The softmax of the dot products times `scale` weights these normalized states.
    ///
    /// The values are not inspected. As in a plain softmax, an output row is NaN if one of its
    /// scores is NaN or positive infinity, or if all of them are negative infinity. The dot product
    /// or its scaling can overflow an f32 even for finite inputs. Such a query changes no other row.
    ///
    /// # Errors
    ///
    /// Refuses empty or oversized shapes, nonpositive epsilon, nonfinite parameters,
    /// invalid ranges or a write overlapping any input, before encoding anything.
    #[allow(clippy::too_many_arguments)]
    pub fn encode<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        width: usize,
        epsilon: f32,
        scale: f32,
        states: &[At<'_>],
        queries: &[At<'_>],
        output: impl Into<At<'a>>,
    ) -> Result<(), InferenceError> {
        if !(1..=STATES).contains(&states.len()) || !(1..=QUERIES).contains(&queries.len()) {
            return Err(invalid("invalid state or query count".into()));
        }
        if width == 0 || !epsilon.is_finite() || epsilon <= 0.0 || !scale.is_finite() {
            return Err(invalid("invalid mixture width, epsilon or scale".into()));
        }
        elements("mixture states", states.len(), width, invalid)?;
        let count = elements("mixture queries", queries.len(), width, invalid)?;
        let output = output.into();
        let written = output.check("mixture output", Some(count), 4)?;
        for input in states.iter().chain(queries) {
            let read = input.check("mixture input", Some(width), 4)?;
            check_apart("mixture input and output", read, written)?;
        }
        let params = MixtureParams {
            width: width as u32,
            states: states.len() as u32,
            queries: queries.len() as u32,
            epsilon,
            scale,
        };
        enc.set_compute_pipeline_state(&self.pipeline);
        // Metal needs a valid binding even for slots the kernel will skip.
        for i in 0..STATES {
            states.get(i).unwrap_or(&states[0]).bind(enc, i as u64);
        }
        for i in 0..QUERIES {
            queries
                .get(i)
                .unwrap_or(&queries[0])
                .bind(enc, (STATES + i) as u64);
        }
        output.bind(enc, 12);
        scalar(enc, 13, &params);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(THREADS, 1, 1));
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
