//! Which model, files and settings made a vector. Text and image embedding share these types.

pub use lattice_arch::embedding_space::{EmbeddingSpaceIdentity, IdentityMode};

/// Backend that produced an identified embedding, when known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingBackend {
    /// CPU transformer forward.
    Cpu,
    /// Metal transformer forward.
    Metal,
}

/// A newly computed batch and its identity from one model/policy snapshot.
#[derive(Clone, Debug)]
pub struct IdentifiedEmbeddings {
    /// Vectors produced by this call.
    pub embeddings: Vec<Vec<f32>>,
    /// Declared space; Unavailable never establishes a known match.
    pub identity: EmbeddingSpaceIdentity,
    /// Actual execution backend for each vector, or None when unreported.
    pub backends: Vec<Option<EmbeddingBackend>>,
}

impl From<EmbeddingSpaceIdentity> for super::BatchIdentity {
    fn from(identity: EmbeddingSpaceIdentity) -> Self {
        match identity {
            EmbeddingSpaceIdentity::Known(id) => {
                Self::Known(super::VectorSpaceId(id.to_string().into()))
            }
            EmbeddingSpaceIdentity::Unavailable => Self::Unavailable,
        }
    }
}
