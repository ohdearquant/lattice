//! Text embedding on the GPU where the build and the machine have one, and on the CPU otherwise.

use crate::metal::MetalEmbeddingGemma2State;
use crate::model::EmbeddingGemma2Model;
use lattice_arch::family::Backend;
use lattice_inference_core::{InferenceError, Turns, warn};

// On a 12-thread M6 we tried one, two and three concurrent CPU calls. Two
// served more requests than one and divided the work more evenly than three.
const CPU_SLOTS: usize = 2;

/// A loaded model together with the processor that runs its text layers.
///
/// On macOS with the `metal-gpu` feature the layers prefer the GPU. Where the GPU state does not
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

    /// The preferred processor. A batch returns the processor that ran it.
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
        self.embed(batch, width, false)
    }

    /// Holds the state across a concurrent service call in a test.
    #[cfg(feature = "test-utils")]
    #[doc(hidden)]
    pub fn with_metal_held<T>(&self, run: impl FnOnce() -> T) -> Option<T> {
        self.metal.as_ref().map(|m| m.run(|_| run()))
    }

    /// As [`Self::embed_ids`], but a small batch can use the CPU while the GPU is taken.
    /// Only batches with identical CPU and GPU bits may bypass the queue. They take turns
    /// choosing a free processor. A pending GPU-only call has first claim on the GPU.
    #[doc(hidden)]
    pub fn embed_ids_for_service(
        &self,
        batch: &[Vec<u32>],
        width: usize,
    ) -> Result<(Vec<Vec<f32>>, Backend), InferenceError> {
        self.embed(batch, width, true)
    }

    fn embed(
        &self,
        batch: &[Vec<u32>],
        width: usize,
        service: bool,
    ) -> Result<(Vec<Vec<f32>>, Backend), InferenceError> {
        let cpu = || {
            self.model
                .encode_ids_batch(batch, width)
                .map(|rows| (rows, Backend::Cpu))
        };
        let Some(metal) = &self.metal else {
            return cpu();
        };
        let work = |state: &mut MetalEmbeddingGemma2State| match self
            .model
            .encode_ids_batch_metal(state, batch, width)
        {
            Ok(rows) => Some(Ok((rows, Backend::Metal))),
            Err(e) => {
                warn!("EmbeddingGemma 2 Metal batch failed, running it on the CPU: {e}");
                None
            }
        };
        if service {
            metal.run_or::<CPU_SLOTS, _>(small(batch), work, cpu)
        } else {
            metal.run(work).unwrap_or_else(cpu)
        }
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

// A 2,048-token GPU pass took 122 ms. For a 12-token CPU query alongside it, the
// highest median was 6.12 ms and the highest p95 was 12.9 ms. Half a pass at
// median cost (61 / 6.12) and a full pass at tail cost (122 / 12.9) both fit
// nine queries. Round up per text since each reads the weights separately.
// Starting at 256 tokens the GPU can return different bits.
fn small(batch: &[Vec<u32>]) -> bool {
    let mut cost = 0;
    !batch.is_empty()
        && batch.iter().all(|ids| {
            cost += ids.len().div_ceil(12);
            (1..256).contains(&ids.len()) && cost <= 9
        })
}

#[test]
fn small_batches_charge_each_text_separately() {
    let fits = |ns: &[usize]| small(&ns.iter().map(|&n| vec![0; n]).collect::<Vec<_>>());
    assert!(fits(&[12; 9]));
    assert!(fits(&[108]));
    assert!(fits(&[13, 84]));
    assert!(!fits(&[13, 85]));
    assert!(!fits(&[1; 10]));
    for n in [0, 109, 255, 256, 2048] {
        assert!(!fits(&[n]) && !fits(&[1, n]));
    }
    assert!(!fits(&[]));
}
