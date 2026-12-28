//! Read-only BF16 matrices held in place in a mapped safetensors file.

use super::{FileMap, SafetensorsBacking, SafetensorsFile};
use lattice_inference_core::InferenceError;
use std::ops::Range;
use std::sync::Arc;

/// A row-major BF16 matrix read in place from a mapped safetensors file.
///
/// It holds the mapping and not the parser, so the parsed file can be dropped. The file stays
/// mapped until the last clone of the last matrix taken from it is dropped.
#[derive(Clone, Debug)]
pub struct MappedBf16 {
    map: Arc<FileMap>,
    span: Range<usize>,
}

impl MappedBf16 {
    /// The values as native `u16` bit patterns.
    pub fn bits(&self) -> &[u16] {
        let (head, bits, tail) = split_at_u16(&self.map[self.span.clone()]);
        debug_assert!(head.is_empty() && tail.is_empty());
        bits
    }

    /// Whether `other` is read from the same mapping, and so keeps the same file open.
    pub fn shares_mapping(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.map, &other.map)
    }
}

impl SafetensorsFile {
    /// Hold the BF16 matrix `name` in this file's mapping, without copying or widening it.
    ///
    /// # Errors
    ///
    /// [`InferenceError::MissingTensor`] when no tensor has that name,
    /// [`InferenceError::ShapeMismatch`] when its shape is not exactly `shape`, and
    /// [`InferenceError::InvalidSafetensors`] when it has no values, is not BF16, holds a
    /// non-finite value, starts at an odd address, or when this file is not a mapping of
    /// little-endian values the target can read as they are, or not one of a private copy:
    /// any other file could change for as long as the matrix is read.
    pub(crate) fn mapped_bf16(
        &self,
        name: &str,
        shape: [usize; 2],
    ) -> Result<MappedBf16, InferenceError> {
        let refuse = |why: &str| {
            InferenceError::InvalidSafetensors(format!(
                "{}: tensor {name} cannot be read in place: {why}",
                self.source
            ))
        };
        if cfg!(target_endian = "big") {
            return Err(refuse("the target is big-endian"));
        }
        let SafetensorsBacking::Mapped(map) = &self.data else {
            return Err(refuse("the file is not memory-mapped"));
        };
        if !map.is_private_copy() {
            return Err(refuse(
                "the file is not a private copy, so it could change while it is read",
            ));
        }
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| InferenceError::MissingTensor(name.to_string()))?;
        if meta.shape != shape {
            return Err(InferenceError::ShapeMismatch {
                name: name.to_string(),
                expected: shape.to_vec(),
                actual: meta.shape.clone(),
            });
        }
        let bytes = self.bf16_payload(name)?;
        if bytes.is_empty() {
            return Err(refuse("it has no values"));
        }
        let (head, _, tail) = split_at_u16(bytes);
        if !head.is_empty() || !tail.is_empty() {
            return Err(refuse("its values are not aligned to two bytes"));
        }
        Ok(MappedBf16 {
            map: Arc::clone(map),
            span: self.payload_span(meta)?,
        })
    }
}

fn split_at_u16(bytes: &[u8]) -> (&[u8], &[u16], &[u8]) {
    // SAFETY: every pair of initialized bytes is a valid `u16`, and `align_to` puts only
    // correctly aligned, in-bounds pairs in the middle slice.
    unsafe { bytes.align_to::<u16>() }
}
