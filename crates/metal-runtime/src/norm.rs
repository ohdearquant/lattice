//! RMS norms over consecutive groups of a vector.
//!
//! The kernel is [`msl::GROUP_NORM`](crate::msl::GROUP_NORM).

use lattice_inference_core::InferenceError;
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLSize};

use crate::q4::{check_apart, check_lanes, check_words, invalid};
use crate::{At, SIMD_LANES, bind, elements, scalar, simd_pipeline};

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
struct GroupNormParams {
    width: u32,
    epsilon: f32,
}

const THREADS: u64 = 8 * SIMD_LANES;

/// The weights of an RMS norm that treats each group of values on its own. A stored weight is the
/// scale minus one.
#[derive(Debug, Clone)]
pub struct GroupNorm {
    weight: Buffer,
    groups: usize,
    params: GroupNormParams,
}

impl GroupNorm {
    /// A norm of `groups` groups of `width` values. `weight` holds one f32 value for each of them.
    ///
    /// # Errors
    ///
    /// Returns an error if a size is zero or too large, or if `weight` is too short.
    pub fn new(
        weight: &Buffer,
        [groups, width]: [usize; 2],
        epsilon: f32,
    ) -> Result<Self, InferenceError> {
        let values = elements("group norm", groups, width, invalid)?;
        if values == 0 {
            return Err(invalid(format!(
                "a norm of {groups} groups of {width} values is empty"
            )));
        }
        check_lanes("group norm", width)?;
        check_words("group norm", weight, values)?;
        Ok(Self {
            weight: weight.clone(),
            groups,
            params: GroupNormParams {
                width: width as u32,
                epsilon,
            },
        })
    }
}

/// Runs a [`GroupNorm`].
pub struct GroupNormKernel {
    pipeline: ComputePipelineState,
}

impl GroupNormKernel {
    /// Build the kernel from a library that contains [`msl::GROUP_NORM`](crate::msl::GROUP_NORM).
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
            pipeline: simd_pipeline(device, library, "group_norm", THREADS, runtime)?,
        })
    }

    /// Encode the norm of `input`.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a vector does not lie in its buffer or if `output`
    /// overlaps the input or the weights.
    pub fn encode<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm: &GroupNorm,
        input: impl Into<At<'a>>,
        output: impl Into<At<'a>>,
    ) -> Result<(), InferenceError> {
        self.encode_rows(enc, norm, 1, input, output)
    }

    /// Apply the same scale to each of several consecutive inputs.
    /// The input and output each hold `count` consecutive rows. The weights have one row.
    ///
    /// # Errors
    ///
    /// Refuses an empty or oversized batch, a short range, or an output overlapping
    /// an input or the weights before encoding anything.
    pub fn encode_rows<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm: &GroupNorm,
        count: usize,
        input: impl Into<At<'a>>,
        output: impl Into<At<'a>>,
    ) -> Result<(), InferenceError> {
        let (input, output) = (input.into(), output.into());
        let width = norm.groups * norm.params.width as usize;
        let values = elements("group norm rows", count, width, invalid)?;
        if values == 0 {
            return Err(invalid("empty group norm batch".into()));
        }
        let read = input.check("group norm input", Some(values), 4)?;
        let written = output.check("group norm output", Some(values), 4)?;
        let weight = check_words("group norm", &norm.weight, width)?;
        for read in [read, weight] {
            check_apart("normalized groups and an input", read, written)?;
        }
        enc.set_compute_pipeline_state(&self.pipeline);
        input.bind(enc, 0);
        bind(enc, 1, &norm.weight);
        output.bind(enc, 2);
        scalar(enc, 3, &norm.params);
        enc.dispatch_thread_groups(
            MTLSize::new(norm.groups as u64, count as u64, 1),
            MTLSize::new(THREADS, 1, 1),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
