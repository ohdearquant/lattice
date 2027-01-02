//! Serving interfaces for text and pooled embeddings.

use std::sync::Arc;

use crate::serving_provider::providers::qwen::embedding::EmbeddingModel;
use lattice_arch::embedding_space::EmbeddingSpaceIdentity;
use lattice_arch::family::Backend;
use lattice_embed::service::{
    EmbeddingBackend, IdentifiedEmbeddings, directory::DirectoryEmbeddings,
};
use lattice_inference::error::InferenceError;
use lattice_inference::forward::cpu_f16::PoolingStrategy;

/// Identifies the loader and vector width used to produce an embedding.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingRepresentation {
    /// Stable identifier for the checkpoint loader.
    pub loader_format: &'static str,
    /// Number of values in each embedding vector.
    pub dimensions: usize,
}

/// Token lengths before truncation and after tokenization.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenCounts {
    /// Number of tokens before the tokenizer's sequence cap is applied.
    pub pre_truncation: usize,
    /// Number of tokens consumed by the embedding computation.
    pub embedded: usize,
}

type IdentifiedPooledEmbedding = (Vec<f32>, EmbeddingSpaceIdentity, Backend);

pub(crate) type IdentifiedTextBatch = (Vec<Vec<f32>>, EmbeddingSpaceIdentity, Option<Backend>);

/// Shared access to a loaded pooled embedding service.
#[doc(hidden)]
#[derive(Clone)]
pub struct PooledEmbeddingHandle {
    pub(crate) inner: Arc<EmbeddingModel>,
}

impl PooledEmbeddingHandle {
    pub(crate) fn new(inner: Arc<EmbeddingModel>) -> Self {
        Self { inner }
    }

    /// Returns the loader identifier and vector width.
    pub fn representation(&self) -> EmbeddingRepresentation {
        self.inner.representation()
    }

    /// Returns the maximum accepted pooled input length.
    pub fn max_context(&self) -> usize {
        self.inner.max_context()
    }

    /// Returns token lengths before truncation and as embedded.
    pub fn text_counts(&self, text: &str) -> TokenCounts {
        self.inner.text_counts(text)
    }

    /// Counts the image scaffold tokens used by the pooled service.
    pub fn image_scaffold_len(&self, image: &[u8]) -> Result<usize, InferenceError> {
        self.inner.image_scaffold_len(image)
    }

    /// Computes a pooled text embedding.
    pub fn embed_text(
        &self,
        text: &str,
        pooling: PoolingStrategy,
    ) -> Result<Vec<f32>, InferenceError> {
        self.inner.embed_text(text, pooling)
    }

    /// Computes a pooled image embedding.
    pub fn embed_image(
        &self,
        image: &[u8],
        pooling: PoolingStrategy,
    ) -> Result<Vec<f32>, InferenceError> {
        self.inner.embed_image_best_effort(image, "", pooling)
    }

    /// Returns the text vector, its space and the backend used. Rejects input over the context limit.
    /// A service loaded without identity evidence reports `Unavailable`.
    pub fn embed_text_identified(
        &self,
        text: &str,
        pooling: PoolingStrategy,
    ) -> Result<IdentifiedPooledEmbedding, InferenceError> {
        self.inner.embed_text_identified(text, pooling)
    }

    /// Returns the image vector, its space and the vision backend used after any CPU retry.
    /// A service loaded without identity evidence reports `Unavailable`.
    pub fn embed_image_identified(
        &self,
        image: &[u8],
        pooling: PoolingStrategy,
    ) -> Result<IdentifiedPooledEmbedding, InferenceError> {
        self.inner
            .embed_image_best_effort_identified(image, pooling)
    }
}

/// Shared access to a loaded text embedding service.
#[doc(hidden)]
#[derive(Clone)]
pub struct TextEmbeddingHandle {
    inner: Arc<DirectoryEmbeddings>,
    loader_format: &'static str,
}

pub(crate) fn device(backend: EmbeddingBackend) -> Backend {
    match backend {
        EmbeddingBackend::Cpu => Backend::Cpu,
        EmbeddingBackend::Metal => Backend::Metal,
    }
}

impl TextEmbeddingHandle {
    pub(crate) fn new(service: DirectoryEmbeddings, loader_format: &'static str) -> Self {
        Self {
            inner: Arc::new(service),
            loader_format,
        }
    }

    /// Returns the loader identifier and vector width.
    pub fn representation(&self) -> EmbeddingRepresentation {
        EmbeddingRepresentation {
            loader_format: self.loader_format,
            dimensions: self.inner.dimensions(),
        }
    }

    /// Returns the maximum accepted text input length.
    pub fn max_context(&self) -> usize {
        self.inner.max_context()
    }

    /// Returns each input's raw pre-truncation and embedded token lengths.
    pub fn count_batch(&self, input: &[String]) -> Vec<TokenCounts> {
        let mut counts = Vec::with_capacity(input.len());
        self.inner.count_batch(input, |n| {
            counts.push(TokenCounts {
                pre_truncation: n.before_truncation,
                embedded: n.embedded,
            })
        });
        counts
    }

    /// Computes one embedding vector for each input string.
    pub fn encode_batch(&self, input: &[String]) -> Result<Vec<Vec<f32>>, InferenceError> {
        let views: Vec<_> = input.iter().map(String::as_str).collect();
        self.inner.encode(&views)
    }

    pub(crate) fn rows(&self, input: &[String]) -> Result<IdentifiedEmbeddings, InferenceError> {
        let views: Vec<_> = input.iter().map(String::as_str).collect();
        self.inner.encode_identified(&views)
    }

    /// Returns ordered vectors and their shared space identity. Empty batches or rows
    /// produced on different devices have no single batch backend.
    pub fn encode_batch_identified(
        &self,
        input: &[String],
    ) -> Result<IdentifiedTextBatch, InferenceError> {
        let batch = self.rows(input)?;
        let backend = batch
            .backends
            .first()
            .copied()
            .flatten()
            .filter(|b| batch.backends.iter().all(|x| *x == Some(*b)))
            .map(device);
        Ok((batch.embeddings, batch.identity, backend))
    }
}
