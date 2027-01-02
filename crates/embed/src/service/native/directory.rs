//! Synchronous, unprefixed encoding for callers that admit inputs before running a batch.
//! A local BERT directory may have a width, pooling or window outside the named registry.

use super::{LoadedModel, NativeEmbeddingService, identity, load_model_sync};
use crate::model::{EmbeddingModel, ModelConfig};
use crate::service::{EmbeddingSpaceIdentity, IdentifiedEmbeddings, IdentityMode, TokenCount};
use lattice_arch::family::Backend;
use lattice_inference_core::InferenceError;
use lattice_model_bert::BertModel;
use std::path::Path;
use std::sync::Arc;

/// The immutable model and its evidence from one completed load.
pub struct DirectoryEmbeddings {
    model: LoadedModel,
    limit: usize,
}

impl NativeEmbeddingService {
    /// Load from explicit files without resolving a name, restoring saved results or downloading.
    pub fn load_directory(
        model: EmbeddingModel,
        directory: &Path,
        identified: bool,
    ) -> Result<DirectoryEmbeddings, String> {
        let mode = if identified {
            IdentityMode::Full
        } else {
            IdentityMode::Header
        };
        let loaded = load_model_sync(ModelConfig::new(model), mode.into(), Some(directory), false)?;
        let limit = match &loaded {
            LoadedModel::Bert { model, .. } => bert_limit(model),
            LoadedModel::Qwen { model: qwen, .. } => qwen
                .rope()
                .max_positions()
                .min(qwen.tokenizer().max_seq_len())
                .min(model.max_input_tokens()),
            LoadedModel::EmbeddingGemma2 { embedder, .. } => {
                embedder.model().max_tokens().unwrap_or(usize::MAX)
            }
        };
        let service = DirectoryEmbeddings {
            model: loaded,
            limit,
        };
        service.identity()?;
        Ok(service)
    }

    /// Bind the directory recipe after the caller has resolved the pooling override.
    pub fn directory_bert(model: BertModel) -> Result<DirectoryEmbeddings, String> {
        let identity = identity::digest_descriptor(model.embedding_space_descriptor(
            IdentityMode::Full,
            "bert-directory-generic-v1",
            None,
        ))?;
        Ok(DirectoryEmbeddings {
            limit: bert_limit(&model),
            model: LoadedModel::Bert {
                model: Arc::new(model),
                identity: Ok(identity),
            },
        })
    }
}

fn bert_limit(model: &BertModel) -> usize {
    model
        .config()
        .max_positions()
        .min(model.tokenizer().max_seq_len())
}

impl DirectoryEmbeddings {
    fn identity(&self) -> Result<EmbeddingSpaceIdentity, String> {
        match &self.model {
            LoadedModel::Bert { identity, .. }
            | LoadedModel::Qwen { identity, .. }
            | LoadedModel::EmbeddingGemma2 { identity, .. } => identity.clone(),
        }
    }

    /// Actual vector width of the loaded checkpoint.
    pub fn dimensions(&self) -> usize {
        match &self.model {
            LoadedModel::Bert { model, .. } => model.dimensions(),
            LoadedModel::Qwen { model, .. } => model.dimensions(),
            LoadedModel::EmbeddingGemma2 { embedder, .. } => embedder.model().dimensions(),
        }
    }

    /// Initial backend for the EmbeddingGemma 2 startup message. Each call may choose another.
    pub fn gemma_backend(&self) -> Option<Backend> {
        match &self.model {
            LoadedModel::EmbeddingGemma2 { embedder, .. } => Some(embedder.backend()),
            _ => None,
        }
    }

    /// Maximum admitted length including special tokens.
    pub fn max_context(&self) -> usize {
        self.limit
    }

    /// Visit the counts for a preflight. WordPiece shares scratch across a batch,
    /// pads to the longest item and uses the worker pool for larger batches.
    pub fn count_batch(&self, input: &[String], mut record: impl FnMut(TokenCount)) {
        if let LoadedModel::Bert { model, .. } = &self.model {
            let views: Vec<_> = input.iter().map(String::as_str).collect();
            for t in model.tokenizer().tokenize_batch(&views) {
                record(TokenCount::new(
                    t.pre_truncation_len,
                    t.real_length.min(self.limit),
                ));
            }
        } else {
            for text in input {
                // An absent Gemma tokenizer is reported at encode time.
                record(self.model.count(text).unwrap_or(TokenCount::new(0, 0)));
            }
        }
    }

    /// Encode an admitted batch using the same dispatch as the async service.
    pub fn encode(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, InferenceError> {
        self.model.encode_batch_on(texts).map(|(rows, _)| rows)
    }

    /// Report actual devices even when the load omitted evidence. Qwen bypasses its cache
    /// so an earlier result never supplies the backend of this call.
    pub fn encode_identified(
        &self,
        texts: &[&str],
    ) -> Result<IdentifiedEmbeddings, InferenceError> {
        if texts.is_empty() {
            return Ok(IdentifiedEmbeddings {
                embeddings: Vec::new(),
                identity: EmbeddingSpaceIdentity::Unavailable,
                backends: Vec::new(),
            });
        }
        let id = self.identity().map_err(InferenceError::Inference)?;
        self.model
            .encode_identified(texts, id, IdentityMode::Full, true)
    }
}
