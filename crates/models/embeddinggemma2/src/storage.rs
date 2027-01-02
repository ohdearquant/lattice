//! Page-aligned memory for the matrices of the text layers.

use lattice_encoder_embeddinggemma2::TextLayers;
use lattice_inference_core::InferenceError;
use lattice_weights::aligned_f32::AlignedF32;

/// The BF16 matrices on whole pages, which the GPU can read in place.
pub(crate) struct Pages(AlignedF32);

impl Pages {
    pub(crate) fn new() -> Result<Self, InferenceError> {
        const { assert!(TextLayers::MATRIX_VALUES.is_multiple_of(2)) };
        AlignedF32::zeroed(TextLayers::MATRIX_VALUES / 2).map(Self)
    }
}

impl AsRef<[u16]> for Pages {
    fn as_ref(&self) -> &[u16] {
        bytemuck::cast_slice(&self.0)
    }
}

impl AsMut<[u16]> for Pages {
    fn as_mut(&mut self) -> &mut [u16] {
        bytemuck::cast_slice_mut(&mut self.0)
    }
}
