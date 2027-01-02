//! The explicit Metal entry points return an availability error on CPU-only builds.

use super::VisionTimings;
use lattice_inference_core::InferenceError;

/// Unavailable on this build. Enable `metal-gpu` on macOS or iOS.
pub struct MetalEmbeddingGemma2State;

impl MetalEmbeddingGemma2State {
    /// Prepares the text layers of a loaded model for the GPU.
    ///
    /// # Errors
    /// Returns an availability error on this build.
    pub fn new(_model: &crate::model::EmbeddingGemma2Model) -> Result<Self, InferenceError> {
        Err(unavailable())
    }

    pub(crate) fn check_model(
        &self,
        _model: &crate::model::EmbeddingGemma2Model,
    ) -> Result<(), InferenceError> {
        Err(unavailable())
    }

    pub(crate) fn vision_forward(
        &mut self,
        _weights: &crate::vision::VisionWeights,
        _prepared: &crate::image::PreparedImage,
        _should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<(crate::vision::VisionStages, VisionTimings), InferenceError> {
        Err(unavailable())
    }

    pub(crate) fn quick_sums(
        &mut self,
        _rows: crate::words::WordRows<'_>,
        _lengths: &[usize],
        _width: usize,
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        Err(unavailable())
    }

    pub(crate) fn finish_text(&mut self, _peak: usize) {}

    pub(crate) fn quick_from(&self) -> usize {
        usize::MAX
    }

    pub(crate) fn states(
        &mut self,
        _rows: crate::words::WordRows<'_>,
    ) -> Result<Vec<f32>, InferenceError> {
        Err(unavailable())
    }
}

fn unavailable() -> InferenceError {
    InferenceError::Inference(
        "EmbeddingGemma 2 Metal forward requires the metal-gpu feature on macOS or iOS".into(),
    )
}
