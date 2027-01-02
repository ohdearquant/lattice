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

/// How to scale the normalized values of a group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormScale {
    /// Multiply by one plus the stored value.
    OnePlus,
    /// Multiply by the stored value.
    Direct,
    /// No weights.
    Unit,
}

/// An RMS norm that treats each group of values on its own.
#[derive(Debug, Clone)]
pub struct GroupNorm {
    weight: Option<Buffer>,
    scale: NormScale,
    groups: usize,
    params: GroupNormParams,
}

impl GroupNorm {
    /// A norm of `groups` groups of `width` values. Each f32 weight is the scale minus one.
    ///
    /// # Errors
    ///
    /// Returns an error if a size is zero or too large, or if `weight` is too short.
    pub fn new(weight: &Buffer, shape: [usize; 2], epsilon: f32) -> Result<Self, InferenceError> {
        Self::with_scale(NormScale::OnePlus, Some(weight), shape, epsilon)
    }

    /// Use a specified scale. Only [`NormScale::Unit`] takes no weights.
    ///
    /// # Errors
    ///
    /// Refuses missing or unexpected weights, an invalid shape or short storage.
    pub fn with_scale(
        scale: NormScale,
        weight: Option<&Buffer>,
        [groups, width]: [usize; 2],
        epsilon: f32,
    ) -> Result<Self, InferenceError> {
        if (scale == NormScale::Unit) != weight.is_none() {
            return Err(invalid(
                "group norm weights differ from the requested scale".into(),
            ));
        }
        let values = elements("group norm", groups, width, invalid)?;
        if values == 0 {
            return Err(invalid(format!(
                "a norm of {groups} groups of {width} values is empty"
            )));
        }
        check_lanes("group norm", width)?;
        if let Some(weight) = weight {
            check_words("group norm", weight, values)?;
        }
        Ok(Self {
            scale,
            weight: weight.cloned(),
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
    scale: NormScale,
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
        Self::with_scale(device, library, NormScale::OnePlus, runtime)
    }

    /// Build the kernel for a [`NormScale`].
    ///
    /// # Errors
    ///
    /// Returns an error if the library lacks this kernel or the device cannot run it.
    pub fn with_scale(
        device: &Device,
        library: &Library,
        scale: NormScale,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        let name = match scale {
            NormScale::OnePlus => "group_norm",
            NormScale::Direct => "group_norm_direct",
            NormScale::Unit => "group_norm_unit",
        };
        Ok(Self {
            pipeline: simd_pipeline(device, library, name, THREADS, runtime)?,
            scale,
        })
    }

    /// Encode the norm of `input`.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if the scale differs, a vector is out of bounds or `output`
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
    /// Refuses a different scale, an empty or oversized batch, short storage or an output overlapping
    /// an input or the weights before encoding anything.
    pub fn encode_rows<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm: &GroupNorm,
        count: usize,
        input: impl Into<At<'a>>,
        output: impl Into<At<'a>>,
    ) -> Result<(), InferenceError> {
        if self.scale != norm.scale {
            return Err(invalid("group norm scale differs from the kernel".into()));
        }
        let (input, output) = (input.into(), output.into());
        let width = norm.groups * norm.params.width as usize;
        let values = elements("group norm rows", count, width, invalid)?;
        if values == 0 {
            return Err(invalid("empty group norm batch".into()));
        }
        let read = input.check("group norm input", Some(values), 4)?;
        let written = output.check("group norm output", Some(values), 4)?;
        check_apart("normalized groups and an input", read, written)?;
        if let Some(weight) = &norm.weight {
            let weight = check_words("group norm", weight, width)?;
            check_apart("normalized groups and a weight", weight, written)?;
        }
        enc.set_compute_pipeline_state(&self.pipeline);
        input.bind(enc, 0);
        // The unit specialization never reads its second argument.
        bind(enc, 1, norm.weight.as_ref().unwrap_or(input.buffer));
        output.bind(enc, 2);
        scalar(enc, 3, &norm.params);
        enc.dispatch_thread_groups(
            MTLSize::new(norm.groups as u64, count as u64, 1),
            MTLSize::new(THREADS, 1, 1),
        );
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
