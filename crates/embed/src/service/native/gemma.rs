//! Loading and encoding of EmbeddingGemma 2.

use super::identity::{self, EmbeddingBackend, IdentityMode};
use super::{LoadPolicy, LoadedModel, snapshot_model_dir, token_count};
use crate::model::{EmbeddingModel, ModelConfig};
use crate::service::TokenCount;
use lattice_arch::family::Backend;
use lattice_inference_core::info;
use lattice_model_embeddinggemma2::{EmbeddingGemma2Embedder, EmbeddingGemma2Model};

pub(super) fn load(
    model_config: ModelConfig,
    policy: LoadPolicy,
    directory: Option<&std::path::Path>,
) -> std::result::Result<LoadedModel, String> {
    model_config.validate().map_err(|e| e.to_string())?;
    info!(
        output_dim = ?model_config.output_dim,
        "loading EmbeddingGemma 2 embedding model"
    );
    let model_dir = match directory {
        Some(directory) => directory.to_path_buf(),
        None => snapshot_model_dir(EmbeddingModel::EmbeddingGemma2)?,
    };
    let mode = policy.mode;
    let mut model = if mode == IdentityMode::Full {
        EmbeddingGemma2Model::from_model_dir_with_full_report(&model_dir, &mut |_| {})
    } else {
        EmbeddingGemma2Model::from_model_dir(&model_dir)
    }
    .map_err(|e| e.to_string())?;
    if policy.ordered_l2 {
        model = model.with_ordered_l2();
    }
    let identity = identity::identify_gemma(&model, model_config.output_dim, mode);
    Ok(LoadedModel::EmbeddingGemma2 {
        embedder: Box::new(EmbeddingGemma2Embedder::new(model)),
        output_dim: model_config.output_dim,
        identity,
    })
}

/// The embeddings of one batch at `width` values each, with the backend that ran it, and the
/// counts of the same tokens.
#[expect(clippy::type_complexity, reason = "one caller takes it apart at once")]
pub(super) fn encode_batch(
    embedder: &EmbeddingGemma2Embedder,
    output_dim: Option<usize>,
    texts: &[&str],
) -> Result<(Vec<Vec<f32>>, Option<EmbeddingBackend>, Vec<TokenCount>), String> {
    let model = embedder.model();
    let mut batch = Vec::with_capacity(texts.len());
    let mut counts = Vec::with_capacity(texts.len());
    for text in texts {
        let (ids, text_counts) = model
            .tokenize_with_counts(text)
            .map_err(|e| e.to_string())?;
        batch.push(ids);
        counts.push(token_count(text_counts));
    }
    let width = output_dim.unwrap_or_else(|| model.dimensions());
    let (embeddings, backend) = embedder
        .embed_ids_for_service(&batch, width)
        .map_err(|e| e.to_string())?;
    let backend = match backend {
        Backend::Metal => Some(EmbeddingBackend::Metal),
        Backend::Cpu => Some(EmbeddingBackend::Cpu),
        _ => None,
    };
    Ok((embeddings, backend, counts))
}

pub(super) fn count_batch(
    embedder: &EmbeddingGemma2Embedder,
    texts: &[&str],
) -> Result<Vec<TokenCount>, String> {
    texts
        .iter()
        .map(|text| {
            embedder
                .model()
                .tokenize_with_counts(text)
                .map(|(_, counts)| token_count(counts))
                .map_err(|e| e.to_string())
        })
        .collect()
}
