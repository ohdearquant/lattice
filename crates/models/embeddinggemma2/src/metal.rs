//! EmbeddingGemma 2 on Metal.
//!
//! An explicit backend: it requires macOS and the `metal-gpu` feature. The text layers return the
//! bits of the CPU path in [`crate::model`] and read the BF16 matrices of the loaded model, so both
//! processors use one copy. Activations are f32, because f16 activations overflow on this model.
//!
//! On a GPU with matrix units a text of 256 to 2,048 tokens takes a quicker way, which gives the units
//! each f32 operand as two f16 numbers and returns other last bits. In vectors of length one, no
//! number of a measured text was further from the one of the CPU than 1.21e-6 at 512 columns and
//! 9.5e-7 at 768, and the limit for text is 2e-6 at both. Vectors of fewer columns come the same way
//! without that limit, and so do token ids that are no text. A text that mostly repeats one token, and
//! one with a value that f16 cannot hold, get the bits of the CPU.
//!
//! Build a state with [`MetalEmbeddingGemma2State::new`] from a loaded
//! [`EmbeddingGemma2Model`](crate::model::EmbeddingGemma2Model) and run it with
//! `token_states_metal`, `encode_ids_at_widths_metal` or `encode_ids_batch_metal` on that model.

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
mod state;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
mod text;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub use state::MetalEmbeddingGemma2State;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub use state::VisionTimings;

/// EmbeddingGemma 2 Metal state; unavailable without macOS and `metal-gpu`.
#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
pub struct MetalEmbeddingGemma2State;

/// Per-segment wall time of one vision-tower pass.
///
/// Not a stable API: `#[doc(hidden)]` is a convention for the `dump_embeddinggemma2_vision`
/// example, which reports the segments of a measured run.
#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VisionTimings {
    /// Sum of the attention command buffers' GPU spans.
    pub attention_gpu_us: u64,
    /// Sum of the MLP command buffers' GPU spans.
    pub mlp_gpu_us: u64,
    /// Host time of the per-layer work before attention.
    pub cpu_pre_attention_us: u64,
    /// Host time of the per-layer work after attention.
    pub cpu_post_attention_us: u64,
    /// Wall time of the whole tower pass, handoffs included.
    pub tower_us: u64,
}

#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
impl MetalEmbeddingGemma2State {
    /// Prepares the text layers of a loaded model for the GPU.
    ///
    /// # Errors
    /// Returns an availability error on this build.
    pub fn new(
        _model: &crate::model::EmbeddingGemma2Model,
    ) -> Result<Self, lattice_inference_core::InferenceError> {
        Err(unavailable())
    }

    pub(crate) fn check_model(
        &self,
        _model: &crate::model::EmbeddingGemma2Model,
    ) -> Result<(), lattice_inference_core::InferenceError> {
        Err(unavailable())
    }

    pub(crate) fn quick_sums(
        &mut self,
        _rows: crate::words::WordRows<'_>,
        _lengths: &[usize],
        _width: usize,
    ) -> Result<Vec<Vec<f32>>, lattice_inference_core::InferenceError> {
        Err(unavailable())
    }

    pub(crate) fn quick_from(&self) -> usize {
        usize::MAX
    }

    pub(crate) fn states(
        &mut self,
        _rows: crate::words::WordRows<'_>,
    ) -> Result<Vec<f32>, lattice_inference_core::InferenceError> {
        Err(unavailable())
    }
}

#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
fn unavailable() -> lattice_inference_core::InferenceError {
    lattice_inference_core::InferenceError::Inference(
        "EmbeddingGemma 2 Metal forward requires macOS and the metal-gpu feature".into(),
    )
}
