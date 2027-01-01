use crate::serving_embeddings::{
    EmbeddingRepresentation, IdentifiedTextBatch, TextEmbeddingHandle, TextEmbeddingService,
    TokenCounts,
};
use crate::serving_provider::{
    CheckpointEvidence, RegisteredProvider, TextEmbeddingLoadPlan, TextEmbeddingProvider,
};
use lattice_arch::embedding_space::{EmbeddingSpaceIdentity, KnownEmbeddingSpaceId};
use lattice_inference::error::InferenceError;
use lattice_model_embeddinggemma2::{EmbeddingGemma2Embedder, EmbeddingGemma2Model};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::Arc;

const LOADER_FORMAT: &str = "embeddinggemma2-safetensors";

pub(in crate::serving_provider) struct EmbeddingGemma2Provider;

impl RegisteredProvider for EmbeddingGemma2Provider {
    fn generation(&self) -> Option<&dyn crate::serving_provider::ServingProvider> {
        None
    }

    fn pooled_embeddings(&self) -> Option<&dyn crate::serving_provider::PooledEmbeddingProvider> {
        None
    }

    fn text_embeddings(&self) -> Option<&dyn TextEmbeddingProvider> {
        Some(self)
    }
}

impl TextEmbeddingProvider for EmbeddingGemma2Provider {
    fn name(&self) -> &'static str {
        "embeddinggemma2"
    }

    fn claims(&self, evidence: &CheckpointEvidence) -> bool {
        evidence.model_type.as_deref() == Some("embedding_gemma2")
    }

    fn plan(
        &self,
        directory: PathBuf,
        pooling_override: Option<String>,
    ) -> Box<dyn TextEmbeddingLoadPlan> {
        Box::new(Plan {
            directory,
            pooling_override,
        })
    }
}

struct Plan {
    directory: PathBuf,
    pooling_override: Option<String>,
}

impl TextEmbeddingLoadPlan for Plan {
    fn load(self: Box<Self>, identified: bool) -> Result<TextEmbeddingHandle, String> {
        if let Some(pooling) = self.pooling_override.as_deref()
            && pooling != "mean"
        {
            return Err(format!(
                "invalid --embedding-pooling '{pooling}'; EmbeddingGemma 2 takes 'mean' only"
            ));
        }
        let directory = self.directory.display();
        eprintln!("Loading EmbeddingGemma 2 from {directory} ...");
        let model = if identified {
            EmbeddingGemma2Model::from_model_dir_with_full_report(&self.directory, &mut |_| {})
        } else {
            EmbeddingGemma2Model::from_model_dir(&self.directory)
        }
        .map_err(|error| format!("embedding model load failed ({directory}): {error}"))?;
        let identity = match model.embedding_space_descriptor(None) {
            Some(descriptor) => {
                let canonical = descriptor
                    .canonical_bytes()
                    .map_err(|error| error.to_string())?;
                EmbeddingSpaceIdentity::Known(KnownEmbeddingSpaceId::from_digest(
                    descriptor.mode,
                    Sha256::digest(canonical).into(),
                ))
            }
            None => EmbeddingSpaceIdentity::Unavailable,
        };
        let embedder = EmbeddingGemma2Embedder::new(model);
        eprintln!(
            "EmbeddingGemma 2 ready (backend={}, dimensions={})",
            embedder.backend(),
            embedder.model().dimensions()
        );
        Ok(TextEmbeddingHandle::new(Arc::new(Service {
            embedder,
            identity,
        })))
    }
}

struct Service {
    embedder: EmbeddingGemma2Embedder,
    identity: EmbeddingSpaceIdentity,
}

impl TextEmbeddingService for Service {
    fn representation(&self) -> EmbeddingRepresentation {
        EmbeddingRepresentation {
            loader_format: LOADER_FORMAT,
            dimensions: self.embedder.model().dimensions(),
        }
    }

    fn max_context(&self) -> usize {
        self.embedder.model().max_tokens().unwrap_or(usize::MAX)
    }

    fn count_batch(&self, input: &[String]) -> Vec<TokenCounts> {
        input
            .iter()
            .map(|text| {
                // Only a model without a tokenizer fails here, and encoding the batch reports it.
                self.embedder.model().tokenize_with_counts(text).map_or(
                    TokenCounts {
                        pre_truncation: 0,
                        embedded: 0,
                    },
                    |(_, counts)| TokenCounts {
                        pre_truncation: counts.before_truncation,
                        embedded: counts.embedded,
                    },
                )
            })
            .collect()
    }

    fn encode_batch(&self, input: &[String]) -> Result<Vec<Vec<f32>>, InferenceError> {
        Ok(self.embedder.embed_texts(input)?.0)
    }

    fn encode_batch_identified(
        &self,
        input: &[String],
    ) -> Result<IdentifiedTextBatch, InferenceError> {
        if input.is_empty() {
            return Ok((Vec::new(), EmbeddingSpaceIdentity::Unavailable, None));
        }
        let (vectors, backend) = self.embedder.embed_texts(input)?;
        Ok((vectors, self.identity.clone(), Some(backend)))
    }
}

#[cfg(test)]
mod tests {
    use crate::serving_provider::{plan_claimed_text_embeddings, plan_text_embeddings};
    use lattice_arch::embedding_space::{EmbeddingSpaceIdentity, IdentityMode};
    use lattice_model_embeddinggemma2::EmbeddingGemma2Model;
    use lattice_model_embeddinggemma2::test_support::write_checkpoint;

    #[test]
    fn a_checkpoint_directory_gives_the_vectors_and_the_space_of_the_model() {
        #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
        let _gpu = lattice_inference::measurement::gpu_test_lock();
        let dir = tempfile::tempdir().unwrap();
        write_checkpoint(dir.path()).unwrap();
        let input = ["a b c".to_string(), "d ab".to_string()];

        let service = plan_claimed_text_embeddings(dir.path())
            .unwrap()
            .expect("the model type names this provider")
            .load_identified()
            .unwrap();
        assert_eq!(
            service.representation().loader_format,
            "embeddinggemma2-safetensors"
        );
        assert_eq!(service.representation().dimensions, 768);
        assert_eq!(service.max_context(), 8192);

        let model = EmbeddingGemma2Model::from_model_dir(dir.path()).unwrap();
        for (text, counts) in input.iter().zip(service.count_batch(&input)) {
            let ids = model.tokenize(text).unwrap();
            assert_eq!(
                (counts.pre_truncation, counts.embedded),
                (ids.len(), ids.len())
            );
        }
        let (vectors, identity, backend) = service.encode_batch_identified(&input).unwrap();
        assert!(
            matches!(identity, EmbeddingSpaceIdentity::Known(id) if id.mode() == IdentityMode::Full)
        );
        let expected = backend.expect("a batch names its backend");
        #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
        assert_eq!(expected, lattice_arch::family::Backend::Cpu);
        assert_eq!(vectors, service.encode_batch(&input).unwrap());
        for (text, vector) in input.iter().zip(&vectors) {
            let cpu = model.encode(text, None).unwrap();
            let gap = cpu
                .iter()
                .zip(vector)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(gap < 1e-5, "{text}: {gap} on {expected}");
        }
        assert_ne!(vectors[0], vectors[1]);
    }

    #[test]
    fn mean_is_the_only_pooling() {
        let dir = tempfile::tempdir().unwrap();
        write_checkpoint(dir.path()).unwrap();
        let error = plan_text_embeddings(dir.path(), Some("cls".to_string()))
            .unwrap()
            .load()
            .err()
            .expect("another pooling must be refused");
        assert_eq!(
            error,
            "invalid --embedding-pooling 'cls'; EmbeddingGemma 2 takes 'mean' only"
        );
    }
}
