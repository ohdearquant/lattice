//! The sum of two vectors.
//!
//! The kernel is [`msl::VECTOR_ADD`](crate::msl::VECTOR_ADD).

use lattice_inference_core::InferenceError;
use metal::{ComputeCommandEncoderRef, ComputePipelineState, Device, Library};

use crate::q4::{check_apart, invalid};
use crate::{At, ELEMENT_THREADS, element_dispatch, elements, make_pipeline, scalar};

/// Adds one vector to another.
pub struct AddKernel(ComputePipelineState);

impl AddKernel {
    /// Build the kernel from a library that contains [`msl::VECTOR_ADD`](crate::msl::VECTOR_ADD).
    ///
    /// # Errors
    ///
    /// Returns an error if the library lacks the kernel or the device cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        make_pipeline(device, library, "vector_add", ELEMENT_THREADS, runtime).map(Self)
    }

    /// Encode `values += addend` for `count` f32 values.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a buffer is too short or if the two overlap.
    pub fn encode<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        values: impl Into<At<'a>>,
        addend: impl Into<At<'a>>,
        count: usize,
    ) -> Result<(), InferenceError> {
        let (values, addend) = (values.into(), addend.into());
        let count = elements("sum", count, 1, invalid)?;
        let written = values.check("sum", Some(count), 4)?;
        let read = addend.check("addend", Some(count), 4)?;
        check_apart("a sum and its addend", read, written)?;
        let count = count as u32;
        enc.set_compute_pipeline_state(&self.0);
        values.bind(enc, 0);
        addend.bind(enc, 1);
        scalar(enc, 2, &count);
        element_dispatch(enc, count);
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::measurement::gpu_test_lock;
    use crate::msl;
    use crate::testing::{Gpu, Random, floats};

    fn at(buffer: &metal::Buffer, offset: u64) -> At<'_> {
        At { buffer, offset }
    }

    #[test]
    fn a_sum_covers_its_values_and_no_others() {
        let _gpu = gpu_test_lock();
        let Some(gpu) = Gpu::new(msl::VECTOR_ADD) else {
            return;
        };
        let kernel = AddKernel::new(&gpu.device, &gpu.library, InferenceError::Inference).unwrap();
        // More than one threadgroup, the last one not full.
        let mut random = Random(71);
        let values = random.grid(304, 1.0 / 16.0);
        let addend = random.grid(304, 1.0 / 32.0);
        let (sum, other) = (gpu.buffer(&values), gpu.buffer(&addend));
        gpu.run(|enc| {
            kernel.encode(enc, at(&sum, 8), at(&other, 4), 300).unwrap();
        });
        let mut expected = values;
        for (value, addend) in expected[2..302].iter_mut().zip(&addend[1..]) {
            *value += addend;
        }
        assert_eq!(floats(&sum), expected);
        assert_eq!(floats(&other), addend);
    }

    #[test]
    fn short_and_shared_vectors_are_refused() {
        let _gpu = gpu_test_lock();
        let Some(gpu) = Gpu::new(msl::VECTOR_ADD) else {
            return;
        };
        let kernel = AddKernel::new(&gpu.device, &gpu.library, InferenceError::Inference).unwrap();
        let (long, short) = (gpu.buffer(&[1.0f32; 16]), gpu.buffer(&[1.0f32; 8]));
        let mut results = Vec::new();
        gpu.run(|enc| {
            let mut add = |values, addend, count| {
                results.push(kernel.encode(enc, values, addend, count).is_ok());
            };
            add(at(&long, 0), at(&short, 0), 8);
            add(at(&long, 0), at(&long, 32), 8);
            add(at(&long, 0), at(&short, 0), 9);
            add(at(&short, 0), at(&long, 0), 9);
            add(at(&long, 0), at(&short, 4), 8);
            add(at(&long, 2), at(&short, 0), 4);
            add(at(&long, 0), at(&long, 28), 8);
            add(at(&long, 0), at(&long, 0), 8);
            add(at(&long, 0), at(&short, 0), usize::MAX);
        });
        let expected = [true, true, false, false, false, false, false, false, false];
        assert_eq!(results, expected);
    }
}
