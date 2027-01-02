//! What decides the vectors of a loaded model, as the description an embedding space name is
//! computed from.

use crate::model::{EmbeddingGemma2Model, EmbeddingGemma2Task};
use lattice_arch::embedding_space::{
    Artifact, ArtifactRole, EmbeddingSpaceDescriptor, IdentityMode, PolicyEntry, PolicyValue,
};

/// Names the program that computes the vectors. It changes when the same files and settings are
/// used to compute something else, and not when the same calculation rounds differently.
const REVISION: &str = "embeddinggemma2-native-text-v2";

impl EmbeddingGemma2Model {
    /// The description of this model's text vectors at `output_dim` leading dimensions, or at the
    /// model's own width when `None`.
    ///
    /// `None` is returned for a model loaded without
    /// [`EmbeddingGemma2Model::from_model_dir_with_full_report`], and for one without a token limit.
    pub fn embedding_space_descriptor(
        &self,
        output_dim: Option<usize>,
    ) -> Option<EmbeddingSpaceDescriptor> {
        let report = self.load_report()?;
        report.weights().content_digest()?;
        let artifacts = vec![
            Artifact {
                role: ArtifactRole::Config,
                logical_identifier: "config.json".into(),
                file_size: report.config().size(),
                recipe_digest: report.config().digest(),
            },
            Artifact {
                role: ArtifactRole::Tokenizer,
                logical_identifier: "tokenizer.json".into(),
                file_size: report.tokenizer().size(),
                recipe_digest: report.tokenizer().digest(),
            },
            Artifact {
                role: ArtifactRole::Safetensors,
                logical_identifier: "model.safetensors".into(),
                file_size: report.weights().file_size(),
                recipe_digest: report.weights().recipe_digest(),
            },
        ];
        let config = self.config();
        let mut policy = Vec::new();
        let mut add = |key: &str, value| {
            policy.push(PolicyEntry {
                key: key.into(),
                value,
            });
        };
        for (key, value) in [
            ("output.dimension", output_dim.unwrap_or(self.dimensions())),
            ("input.max_tokens", self.max_tokens()?),
            ("input.bos_token_id", config.bos_token_id as usize),
            ("input.eos_token_id", config.eos_token_id as usize),
        ] {
            add(key, PolicyValue::Unsigned(value as u64));
        }
        for (key, value) in [
            ("pooling", "mean-all-tokens"),
            ("normalization", self.normalization().policy_name(true)),
            ("input.truncation_side", "right-preserve-bos-eos"),
            ("input.program", "gemma-bpe-text-bos-eos-v2"),
            ("role.generic", ""),
            ("role.query", EmbeddingGemma2Task::Query.prefix()),
            ("role.passage", EmbeddingGemma2Task::Document.prefix()),
            (
                "role.compatibility",
                "paired-query-passage;generic-unprefixed;text-only",
            ),
            ("precision", "f32"),
            ("adapter", "none"),
            ("vision", "unsupported"),
        ] {
            add(key, PolicyValue::String(value.into()));
        }
        Some(EmbeddingSpaceDescriptor {
            mode: IdentityMode::Full,
            output_revision: REVISION.into(),
            producer_family: REVISION.into(),
            artifacts,
            policy,
        })
    }
}
