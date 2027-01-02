use super::{EmbeddingSpaceDescriptor, EmbeddingSpaceIdentity, IdentityMode};
use lattice_model_embeddinggemma2::model::EmbeddingGemma2Model;

pub(in crate::service::native) fn identify_gemma(
    model: &EmbeddingGemma2Model,
    output_dim: Option<usize>,
    mode: IdentityMode,
) -> Result<EmbeddingSpaceIdentity, String> {
    super::identity_from_descriptor(mode, || gemma_descriptor(model, output_dim, mode))
}

pub(super) fn gemma_descriptor(
    model: &EmbeddingGemma2Model,
    output_dim: Option<usize>,
    mode: IdentityMode,
) -> Result<Option<EmbeddingSpaceDescriptor>, String> {
    Ok((mode == IdentityMode::Full)
        .then(|| model.embedding_space_descriptor(output_dim))
        .flatten())
}
