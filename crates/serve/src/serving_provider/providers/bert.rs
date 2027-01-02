//! Directory pooling policy shared by the BERT-family text entry points.

use crate::serving_embeddings::TextEmbeddingHandle;
use lattice_embed::NativeEmbeddingService;
use lattice_inference::model::BertModel;
use lattice_inference::pool::{BertPooling, default_bert_pooling_for_model_name};
use std::path::Path;

const BERT_LOADER_FORMAT: &str = "bert-safetensors";

pub(in crate::serving_provider) fn load(
    directory: &Path,
    pooling_override: Option<&str>,
    identified: bool,
) -> Result<TextEmbeddingHandle, String> {
    if !directory.exists() {
        return Err(format!(
            "embedding model directory not found: {}",
            directory.display()
        ));
    }
    eprintln!(
        "[lattice_serve] loading embedding model from {} ...",
        directory.display()
    );
    let loader = if identified {
        BertModel::from_directory_with_report
    } else {
        BertModel::from_directory
    };
    let mut model = loader(directory).map_err(|error| {
        format!(
            "embedding model load failed ({}): {error}",
            directory.display()
        )
    })?;
    let model_id = directory
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("embedding");
    let mut pooling = default_bert_pooling_for_model_name(model_id);
    match pooling_override {
        None => {}
        Some("mean") => pooling = BertPooling::Mean,
        Some("cls") => pooling = BertPooling::CLS,
        Some(other) => {
            return Err(format!(
                "invalid --embedding-pooling '{other}'; expected 'mean' or 'cls'"
            ));
        }
    };
    model.set_pooling(pooling);
    let service = NativeEmbeddingService::directory_bert(model)?;
    eprintln!(
        "[lattice_serve] embedding model '{model_id}' ready (dimensions={})",
        service.dimensions()
    );
    Ok(TextEmbeddingHandle::new(service, BERT_LOADER_FORMAT))
}

#[cfg(test)]
mod embedding;
