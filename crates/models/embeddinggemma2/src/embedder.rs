//! Text embedding on the GPU where the build and the machine have one, and on the CPU otherwise.

use crate::metal::MetalEmbeddingGemma2State;
use crate::model::EmbeddingGemma2Model;
use crate::turns::Turns;
use lattice_arch::family::Backend;
use lattice_inference_core::{InferenceError, warn};

/// A loaded model together with the processor that runs its text layers.
///
/// On macOS with the `metal-gpu` feature the layers run on the GPU. Where the GPU state does not
/// build, and in every other build, they run on the CPU.
///
/// This API is unstable and can change in a minor version.
pub struct EmbeddingGemma2Embedder {
    model: EmbeddingGemma2Model,
    metal: Option<Box<Turns<MetalEmbeddingGemma2State>>>,
}

impl EmbeddingGemma2Embedder {
    /// Prepares `model` for the GPU, or for the CPU when there is none to use.
    pub fn new(model: EmbeddingGemma2Model) -> Self {
        let metal = metal_state(&model);
        Self { model, metal }
    }

    /// The loaded model.
    pub fn model(&self) -> &EmbeddingGemma2Model {
        &self.model
    }

    /// The processor the next batch runs on.
    pub fn backend(&self) -> Backend {
        if self.metal.is_some() {
            Backend::Metal
        } else {
            Backend::Cpu
        }
    }

    /// One embedding per token sequence at `width` leading dimensions, and the backend that
    /// computed all of them. Calls from several threads use the GPU in the order in which they
    /// came. A batch that fails on the GPU is logged and runs again on the CPU.
    ///
    /// # Errors
    ///
    /// As [`EmbeddingGemma2Model::encode_ids_batch`].
    pub fn embed_ids(
        &self,
        batch: &[Vec<u32>],
        width: usize,
    ) -> Result<(Vec<Vec<f32>>, Backend), InferenceError> {
        if let Some(metal) = &self.metal {
            match metal.run(|state| self.model.encode_ids_batch_metal(state, batch, width)) {
                Ok(embeddings) => return Ok((embeddings, Backend::Metal)),
                Err(e) => warn!("EmbeddingGemma 2 Metal batch failed, running it on the CPU: {e}"),
            }
        }
        let embeddings = self.model.encode_ids_batch(batch, width)?;
        Ok((embeddings, Backend::Cpu))
    }

    /// As [`EmbeddingGemma2Embedder::embed_ids`], for texts at the model's own width. Each text is
    /// used as given, up to the token limit of [`EmbeddingGemma2Model::tokenize`].
    ///
    /// # Errors
    ///
    /// As [`EmbeddingGemma2Embedder::embed_ids`], and when the model has no tokenizer.
    pub fn embed_texts(
        &self,
        texts: &[impl AsRef<str>],
    ) -> Result<(Vec<Vec<f32>>, Backend), InferenceError> {
        let batch = texts
            .iter()
            .map(|text| self.model.tokenize(text.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;
        self.embed_ids(&batch, self.model.dimensions())
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn metal_state(model: &EmbeddingGemma2Model) -> Option<Box<Turns<MetalEmbeddingGemma2State>>> {
    match MetalEmbeddingGemma2State::new(model) {
        Ok(state) => Some(Box::new(Turns::from(state))),
        Err(e) => {
            warn!("EmbeddingGemma 2 Metal state unavailable, using the CPU: {e}");
            None
        }
    }
}

#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
fn metal_state(_model: &EmbeddingGemma2Model) -> Option<Box<Turns<MetalEmbeddingGemma2State>>> {
    None
}
