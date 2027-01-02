//! Loading, saved embeddings and uncached runs of Qwen3-Embedding.

use super::identity::{self, EmbeddingBackend, EmbeddingSpaceIdentity, IdentityMode};
use super::{LoadPolicy, LoadedModel, snapshot_model_dir};
use crate::error::{EmbedError, Result};
use crate::model::{EmbeddingModel, ModelConfig};
use lattice_inference_core::{InferenceError, info, warn};
use lattice_model_qwen3_embedding::{QwenEmbeddingBackend, QwenModel};
use std::sync::Arc;

pub(super) fn load(
    model_config: ModelConfig,
    policy: impl Into<LoadPolicy>,
    directory: Option<&std::path::Path>,
    restore_saved_embeddings: bool,
) -> std::result::Result<LoadedModel, String> {
    model_config.validate().map_err(|e| e.to_string())?;
    let policy = policy.into();
    let mode = policy.mode;
    let model_type = model_config.model;
    let model_name = model_type.to_string();
    info!(
        model = %model_name,
        output_dim = ?model_config.output_dim,
        "loading Qwen embedding model"
    );
    let model_dir = match directory {
        Some(directory) => directory.to_path_buf(),
        None => snapshot_model_dir(model_type)?,
    };
    let mut model = if mode == IdentityMode::Full {
        QwenModel::from_directory_with_full_report(&model_dir)
    } else {
        QwenModel::from_directory(&model_dir)
    }
    .map_err(|e| e.to_string())?;
    let hidden = model.config().hidden_size;
    if let Some(width) = model_config.output_dim
        && width > hidden
    {
        return Err(format!(
            "embedding output dimension {width} exceeds checkpoint hidden size {hidden} for {model_name}"
        ));
    }
    model.set_output_dim(model_config.output_dim);
    if policy.ordered_l2 {
        model = model.with_ordered_l2();
    }
    let identity = identity::identify_qwen(&model, model_type, mode);
    if restore_saved_embeddings {
        restore_qwen_cache(&model, model_type, &identity);
    }
    Ok(LoadedModel::Qwen {
        model: Arc::new(model),
        identity,
    })
}

fn restore_qwen_cache(
    model: &QwenModel,
    model_type: EmbeddingModel,
    identity: &std::result::Result<EmbeddingSpaceIdentity, String>,
) {
    let Some(path) = saved_embeddings_path(model_type, model.dimensions(), identity) else {
        return;
    };
    match model.cache_load(&path) {
        Ok(0) => {}
        Ok(n) => info!(entries = n, path = %path.display(), "loaded embedding cache"),
        Err(e) => {
            warn!(path = %path.display(), error = %e, "embedding cache failed integrity check, ignoring (will regenerate on next save)");
        }
    }
}

/// Writes the embeddings that `model` holds, if its identity names their file.
pub(super) fn save_cache(
    model_type: EmbeddingModel,
    model: &QwenModel,
    identity: &std::result::Result<EmbeddingSpaceIdentity, String>,
) -> Result<usize> {
    let Some(path) = saved_embeddings_path(model_type, model.dimensions(), identity) else {
        warn!("Qwen embeddings not saved: the model was loaded without a full identity");
        return Ok(0);
    };
    model
        .cache_save(&path)
        .map_err(|e| EmbedError::InferenceFailed(e.to_string()))
}

/// One vector per text, and the backend that ran it.
type VectorsAndBackends = (Vec<Vec<f32>>, Vec<Option<EmbeddingBackend>>);

/// Embeds each text past the caches, with the backend that ran it.
pub(super) fn encode_uncached(
    model: &QwenModel,
    texts: &[&str],
) -> std::result::Result<VectorsAndBackends, InferenceError> {
    let mut embeddings = Vec::with_capacity(texts.len());
    let mut backends = Vec::with_capacity(texts.len());
    for text in texts {
        let (vector, backend) = model.encode_identified_uncached(text)?;
        embeddings.push(vector);
        backends.push(Some(match backend {
            QwenEmbeddingBackend::Cpu => EmbeddingBackend::Cpu,
            QwenEmbeddingBackend::Metal => EmbeddingBackend::Metal,
        }));
    }
    super::check_finite(&embeddings)?;
    Ok((embeddings, backends))
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_CACHE_DIRECTORY: std::cell::RefCell<Option<std::path::PathBuf>> = const { std::cell::RefCell::new(None) };
}

pub(super) fn saved_embeddings_directory() -> std::path::PathBuf {
    #[cfg(test)]
    if let Some(directory) = TEST_CACHE_DIRECTORY.with(|value| value.borrow().clone()) {
        return directory;
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    std::path::PathBuf::from(home)
        .join(".lattice")
        .join("cache")
}

/// The file for the saved embeddings of one loaded model. Its name carries the
/// identity of everything that decides a vector: all bytes of the weights, the
/// tokenizer and the settings. A revision label does not prove any of them.
pub(super) fn saved_embeddings_path(
    model: EmbeddingModel,
    dimensions: usize,
    identity: &std::result::Result<EmbeddingSpaceIdentity, String>,
) -> Option<std::path::PathBuf> {
    let Ok(EmbeddingSpaceIdentity::Known(id)) = identity else {
        return None;
    };
    if id.mode() != IdentityMode::Full {
        return None;
    }
    let digest = lattice_inference_core::hex_lower(&id.digest());
    Some(saved_embeddings_directory().join(format!("embed_{model}_{dimensions}d_{digest}.bin")))
}
