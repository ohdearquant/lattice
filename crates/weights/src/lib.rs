//! Weight storage for Lattice inference: safetensors parsing and validation, the f16, f32, q3, q4 and
//! q8 weight formats, trusted memory mapping, bounded file reads, and model-directory format detection.
//!
//! `lattice-inference` re-exports the supported items at their original `lattice_inference::weights`
//! and `lattice_inference::model_format` paths.

// Weight loaders and quantizers take many shape and buffer arguments, and loops index several
// arrays at once; the same allowances as the inference crate.
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

/// **Unstable**: page-aligned `f32` storage that a Metal device can wrap in place.
pub mod aligned_f32;
pub mod bounded_config;
pub mod bounded_read;
pub mod consumed;
/// **Unstable**: conversion of a checkpoint into one file per tensor, shared by the model crates.
#[doc(hidden)]
pub mod converted;
pub mod f16_encode;
pub mod f16_weights;
pub mod f32_weights;
pub mod file_text;
pub mod half_bits;
pub mod ingress;
pub mod mmap_trust;
pub mod model_format;
/// Experimental CPU decoder for MXFP4 blocks.
#[doc(hidden)]
pub mod mxfp4;
/// Experimental loader for paired MXFP4 tensors in a safetensors file.
#[doc(hidden)]
pub mod mxfp4_safetensors;
/// Experimental CPU decoder for row-major MXFP8 blocks.
#[doc(hidden)]
pub mod mxfp8;
/// Experimental CPU decoder for row-major NVFP4 blocks.
#[doc(hidden)]
pub mod nvfp4;
#[cfg_attr(not(test), allow(dead_code))]
pub mod prepared_safetensors;
#[cfg_attr(not(test), allow(dead_code))]
pub mod prepared_safetensors_inventory;
pub mod q3_weights;
pub mod q4_weights;
pub mod q8_weights;
pub mod safetensors_layout;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod snapshot;
pub mod u8_blocks;

// Re-export from f32_weights (the primary/base weight types)
pub use self::f32_weights::*;

#[cfg(any(test, feature = "test-utils"))]
#[doc(hidden)]
pub mod test_fixtures {
    pub mod bert_namespace;
}

/// Storage glue used by the `lattice-inference` facade.
///
/// Not part of the supported API. The facade calls these free functions by their full path; they are
/// not re-exported by that facade.
#[doc(hidden)]
pub mod __internal {
    use crate::f32_weights::SafetensorsFile;
    use lattice_inference_core::InferenceError;
    use std::fs::File;
    use std::path::Path;

    /// Parse safetensors from an already-open file without reopening its path.
    pub fn safetensors_from_open_file(
        file: File,
        path: &Path,
    ) -> Result<SafetensorsFile, InferenceError> {
        SafetensorsFile::from_open_file(file, path)
    }

    /// Parse an already-open file and report its complete content from the same backing.
    ///
    /// The observer receives digest requests even if later model assembly fails.
    pub fn safetensors_from_open_file_with_full_report(
        file: File,
        path: &Path,
        logical_identifier: &str,
        observe: &mut dyn FnMut(crate::consumed::DigestRequest),
    ) -> Result<(SafetensorsFile, crate::consumed::ConsumedSafetensors), InferenceError> {
        SafetensorsFile::from_open_file_with_full_report(file, path, logical_identifier, observe)
    }

    /// Read a BF16 tensor payload without widening or copying its backing bytes.
    pub fn safetensors_bf16_payload<'a>(
        file: &'a SafetensorsFile,
        name: &str,
    ) -> Result<&'a [u8], InferenceError> {
        file.bf16_payload(name)
    }

    pub use crate::f32_weights::mapped_bf16::MappedBf16;
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub use crate::snapshot::{Pin, Snapshot, SnapshotRoot};

    /// Parse the pinned file `name` from a mapping of its private copy.
    ///
    /// The copy stays until the parsed file and every matrix held in its mapping are dropped.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn safetensors_from_snapshot(
        snapshot: Snapshot,
        name: &str,
    ) -> Result<SafetensorsFile, InferenceError> {
        SafetensorsFile::from_snapshot(snapshot, name)
    }

    /// Hold a BF16 matrix in the file's mapping, without widening or copying it.
    ///
    /// Only a file parsed from a private copy (`safetensors_from_snapshot`) is accepted.
    pub fn safetensors_mapped_bf16(
        file: &SafetensorsFile,
        name: &str,
        shape: [usize; 2],
    ) -> Result<MappedBf16, InferenceError> {
        file.mapped_bf16(name, shape)
    }

    /// Count tensors currently holding a cached f32 conversion.
    pub fn safetensors_cached_f32_tensor_count(file: &SafetensorsFile) -> usize {
        file.cached_f32_tensor_count()
    }
}
