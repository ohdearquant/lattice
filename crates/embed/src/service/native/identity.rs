//! Declared native output identities bound to the successful load.

#[cfg(any(feature = "bert", feature = "serving-support"))]
mod bert;
#[cfg(feature = "embeddinggemma2")]
mod gemma;
#[cfg(feature = "qwen3-embedding")]
mod qwen;

#[cfg(all(feature = "wasm", target_arch = "wasm32"))]
pub(crate) use bert::identify_bytes;
#[cfg(any(feature = "bert", feature = "serving-support"))]
pub(super) use bert::{identify, identify_bge_variant, identify_e5, identify_minilm, weight_mode};
#[cfg(feature = "embeddinggemma2")]
pub(super) use gemma::identify_gemma;
#[cfg(feature = "qwen3-embedding")]
pub(super) use qwen::identify_qwen;

use super::{LoadedModel, NativeEmbeddingService};
use crate::error::{EmbedError, Result};
use crate::model::EmbeddingModel;
#[cfg(any(feature = "embeddinggemma2", feature = "qwen3-embedding"))]
pub(super) use crate::service::identity::EmbeddingBackend;
pub(super) use crate::service::identity::{
    EmbeddingSpaceIdentity, IdentifiedEmbeddings, IdentityMode,
};
use crate::service::{EmbeddingRole, ValidatedTextBatch};
use lattice_arch::embedding_space::{EmbeddingSpaceDescriptor, KnownEmbeddingSpaceId};
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IdentityFamily {
    BertSmall,
    BertFull,
    Qwen,
    Gemma,
    Unavailable,
}

pub(super) const fn identity_family(model: EmbeddingModel) -> IdentityFamily {
    match model {
        EmbeddingModel::BgeSmallEnV15 => IdentityFamily::BertSmall,
        EmbeddingModel::BgeBaseEnV15
        | EmbeddingModel::BgeLargeEnV15
        | EmbeddingModel::MultilingualE5Small
        | EmbeddingModel::MultilingualE5Base
        | EmbeddingModel::AllMiniLmL6V2
        | EmbeddingModel::ParaphraseMultilingualMiniLmL12V2 => IdentityFamily::BertFull,
        EmbeddingModel::Qwen3Embedding0_6B | EmbeddingModel::Qwen3Embedding4B => {
            IdentityFamily::Qwen
        }
        EmbeddingModel::EmbeddingGemma2 => IdentityFamily::Gemma,
        EmbeddingModel::TextEmbedding3Small => IdentityFamily::Unavailable,
    }
}

impl IdentityFamily {
    /// The feature of this crate that builds the family.
    pub(super) const fn feature(self) -> &'static str {
        match self {
            Self::BertSmall | Self::BertFull => "bert",
            Self::Qwen => "qwen3-embedding",
            Self::Gemma => "embeddinggemma2",
            Self::Unavailable => "none",
        }
    }
}

impl LoadedModel {
    pub(super) fn encode_identified(
        &self,
        views: &[&str],
        identity: EmbeddingSpaceIdentity,
        _mode: IdentityMode,
        report_unbound: bool,
    ) -> std::result::Result<IdentifiedEmbeddings, lattice_inference_core::InferenceError> {
        #[cfg(feature = "qwen3-embedding")]
        if let (Self::Qwen { model, .. }, IdentityMode::Full) = (self, _mode) {
            let (embeddings, backends) = super::qwen::encode_uncached(model, views)?;
            return Ok(IdentifiedEmbeddings {
                embeddings,
                identity,
                backends,
            });
        }
        let (embeddings, backend) = self.encode_batch_on(views)?;
        let backend = if report_unbound || matches!(identity, EmbeddingSpaceIdentity::Known(_)) {
            backend
        } else {
            None
        };
        let backends = vec![backend; embeddings.len()];
        Ok(IdentifiedEmbeddings {
            embeddings,
            identity,
            backends,
        })
    }

    pub(super) fn space_identity(&self, model: EmbeddingModel) -> Result<EmbeddingSpaceIdentity> {
        use IdentityFamily::*;
        #[allow(
            clippy::manual_let_else,
            reason = "a build with one family has one arm besides the last"
        )]
        let identity = match (self, identity_family(model)) {
            #[cfg(any(feature = "bert", feature = "serving-support"))]
            (Self::Bert { identity, .. }, BertSmall | BertFull) => identity,
            #[cfg(feature = "qwen3-embedding")]
            (Self::Qwen { identity, .. }, Qwen) => identity,
            #[cfg(feature = "embeddinggemma2")]
            (Self::EmbeddingGemma2 { identity, .. }, Gemma) => identity,
            _ => return Ok(EmbeddingSpaceIdentity::Unavailable),
        };
        identity.clone().map_err(EmbedError::InferenceFailed)
    }
}

impl NativeEmbeddingService {
    /// Select evidence before any lazy load is attempted.
    ///
    /// Full is the default. Explicit Header opt-in omits weight-data digests:
    /// header-preserving weight-value edits are undetected.
    pub fn with_identity_mode(mut self, mode: IdentityMode) -> Result<Self> {
        if self
            .initialization_started
            .load(std::sync::atomic::Ordering::Acquire)
            || self.model.get().is_some()
        {
            return Err(EmbedError::InvalidInput(
                "identity mode must be selected before loading".into(),
            ));
        }
        self.identity_mode = mode;
        Ok(self)
    }

    /// Load the BGE-small native producer from a supplied directory, lazily.
    ///
    /// Uses the ordinary tokenizer/config/weight interpretation and Full evidence.
    /// Recipe identity describes consumed contents, not the directory name.
    /// The service's model configuration reports the canonical BGE-small width
    /// (384), while vectors use the supplied checkpoint's hidden size. If those
    /// differ, size an index from the returned vectors.
    pub fn with_bge_small_directory(directory: impl Into<std::path::PathBuf>) -> Self {
        let mut service = Self::with_model(EmbeddingModel::BgeSmallEnV15);
        service.model_directory = Some(directory.into());
        service
    }

    /// Compute vectors and bind their declared identity to the same successful load.
    ///
    /// BGE, multilingual E5, MiniLM, Qwen3 and the native EmbeddingGemma 2 text producer declare recipes.
    /// Other producers, missing config origins and unreported preloaded models
    /// return Unavailable. BGE base/large, E5, MiniLM, Qwen3 and EmbeddingGemma 2 are available only in Full mode.
    /// Full-mode Qwen3 identified requests bypass legacy caches and report the actual backend per vector.
    /// Header-mode Qwen3 uses the ordinary cache and reports no per-vector backend.
    /// Execution backend is result metadata and is not part of these identity recipes.
    /// Generic has no prefix; Query/Passage share one paired text policy. Neither
    /// declared recipe covers image inputs.
    pub async fn embed_identified(
        &self,
        texts: &[String],
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<IdentifiedEmbeddings> {
        self.identified_batch(ValidatedTextBatch::new(texts)?, model, role)
            .await
    }

    pub(super) async fn identified_batch(
        &self,
        texts: ValidatedTextBatch<'_>,
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<IdentifiedEmbeddings> {
        self.with_prepared(texts, model, role, |loaded, views| {
            loaded
                .encode_identified(
                    views,
                    loaded.space_identity(model)?,
                    self.identity_mode,
                    false,
                )
                .map_err(|e| EmbedError::InferenceFailed(e.to_string()))
        })
        .await
    }
}

pub(super) fn digest_descriptor(
    descriptor: Option<EmbeddingSpaceDescriptor>,
) -> std::result::Result<EmbeddingSpaceIdentity, String> {
    let Some(descriptor) = descriptor else {
        return Ok(EmbeddingSpaceIdentity::Unavailable);
    };
    let canonical = descriptor
        .canonical_bytes()
        .map_err(|error| error.to_string())?;
    Ok(EmbeddingSpaceIdentity::Known(
        KnownEmbeddingSpaceId::from_digest(descriptor.mode, Sha256::digest(canonical).into()),
    ))
}

fn identity_from_descriptor(
    mode: IdentityMode,
    build: impl FnOnce() -> std::result::Result<Option<EmbeddingSpaceDescriptor>, String>,
) -> std::result::Result<EmbeddingSpaceIdentity, String> {
    if mode != IdentityMode::Full {
        return Ok(EmbeddingSpaceIdentity::Unavailable);
    }
    digest_descriptor(build()?)
}

#[cfg(test)]
fn backend_free(descriptor: &EmbeddingSpaceDescriptor) -> bool {
    descriptor
        .policy
        .iter()
        .all(|entry| entry.key != "backend" && !entry.key.starts_with("backend."))
}

#[cfg(test)]
mod gemma_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod qwen_tests;
