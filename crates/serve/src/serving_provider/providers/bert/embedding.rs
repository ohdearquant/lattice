use crate::serving_embeddings::{
    EmbeddingRepresentation, IdentifiedTextBatch, TextEmbeddingHandle, TextEmbeddingService,
    TokenCounts,
};
use crate::serving_provider::TextEmbeddingLoadPlan;
use lattice_arch::embedding_space::{EmbeddingSpaceIdentity, IdentityMode, KnownEmbeddingSpaceId};
use lattice_arch::family::Backend;
use lattice_inference::error::InferenceError;
use lattice_inference::model::BertModel;
use lattice_inference::pool::{BertPooling, default_bert_pooling_for_model_name};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::Arc;

const BERT_LOADER_FORMAT: &str = "bert-safetensors";

pub(super) struct BertTextEmbeddingPlan {
    pub(super) directory: PathBuf,
    pub(super) pooling_override: Option<String>,
}

impl TextEmbeddingLoadPlan for BertTextEmbeddingPlan {
    fn load(self: Box<Self>, identified: bool) -> Result<TextEmbeddingHandle, String> {
        if !self.directory.exists() {
            return Err(format!(
                "embedding model directory not found: {}",
                self.directory.display()
            ));
        }
        eprintln!(
            "[lattice_serve] loading embedding model from {} ...",
            self.directory.display()
        );
        let loader = if identified {
            BertModel::from_directory_with_report
        } else {
            BertModel::from_directory
        };
        let mut model = loader(&self.directory).map_err(|error| {
            format!(
                "embedding model load failed ({}): {error}",
                self.directory.display()
            )
        })?;
        let model_id = self
            .directory
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("embedding");
        let mut pooling = default_bert_pooling_for_model_name(model_id);
        match self.pooling_override.as_deref() {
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
        let identity = match model.embedding_space_descriptor(
            IdentityMode::Full,
            "bert-directory-generic-v1",
            None,
        ) {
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
        let representation = EmbeddingRepresentation {
            loader_format: BERT_LOADER_FORMAT,
            dimensions: model.dimensions(),
        };
        eprintln!(
            "[lattice_serve] embedding model '{model_id}' ready (dimensions={})",
            representation.dimensions
        );
        Ok(TextEmbeddingHandle::new(Arc::new(
            BertTextEmbeddingService {
                model,
                identity,
                representation,
            },
        )))
    }
}

struct BertTextEmbeddingService {
    model: BertModel,
    identity: EmbeddingSpaceIdentity,
    representation: EmbeddingRepresentation,
}

impl TextEmbeddingService for BertTextEmbeddingService {
    fn representation(&self) -> EmbeddingRepresentation {
        self.representation
    }

    fn max_context(&self) -> usize {
        self.model
            .config()
            .max_positions()
            .min(self.model.tokenizer().max_seq_len())
    }

    fn count_batch(&self, input: &[String]) -> Vec<TokenCounts> {
        let window = self.max_context();
        let references: Vec<&str> = input.iter().map(String::as_str).collect();
        self.model
            .tokenizer()
            .tokenize_batch(&references)
            .iter()
            .map(|tokens| TokenCounts {
                pre_truncation: tokens.pre_truncation_len,
                embedded: tokens.real_length.min(window),
            })
            .collect()
    }

    fn encode_batch(&self, input: &[String]) -> Result<Vec<Vec<f32>>, InferenceError> {
        let references: Vec<&str> = input.iter().map(String::as_str).collect();
        self.model.encode_batch(&references)
    }

    fn encode_batch_identified(
        &self,
        input: &[String],
    ) -> Result<IdentifiedTextBatch, InferenceError> {
        let vectors = self.encode_batch(input)?;
        if vectors.is_empty() {
            Ok((vectors, EmbeddingSpaceIdentity::Unavailable, None))
        } else {
            Ok((vectors, self.identity.clone(), Some(Backend::Cpu)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving_provider::plan_text_embeddings;
    use lattice_inference::bert_pooling_fixture::{
        DIMENSIONS, INPUTS, MAX_POSITIONS, write_checkpoint,
    };
    use std::fs;

    fn fixture(parent: &std::path::Path, name: &str) -> PathBuf {
        let path = parent.join(name);
        write_checkpoint(&path).expect("deterministic checkpoint must be written");
        path
    }

    fn input_strings() -> Vec<String> {
        INPUTS.iter().map(|input| (*input).to_owned()).collect()
    }

    #[test]
    fn text_service_delegates_counts_context_and_batch_encoding() {
        let temp = tempfile::tempdir().expect("temporary directory must be created");
        let path = fixture(temp.path(), "bge-service-fixture");
        let mut reference = BertModel::from_directory(&path).expect("fixture must load");
        reference.set_pooling(BertPooling::CLS);
        let service = plan_text_embeddings(&path, None)
            .expect("fixture must select a text provider")
            .load()
            .expect("fixture service must load");
        let mut inputs = input_strings();
        inputs.push("hello ".repeat(MAX_POSITIONS));
        let references: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let expected_counts = reference.tokenizer().tokenize_batch(&references);
        let actual_counts = service.count_batch(&inputs);

        assert_eq!(actual_counts.len(), expected_counts.len());
        for (actual, expected) in actual_counts.iter().zip(&expected_counts) {
            assert_eq!(
                *actual,
                TokenCounts {
                    pre_truncation: expected.pre_truncation_len,
                    embedded: expected.real_length,
                }
            );
        }
        assert!(actual_counts.last().unwrap().pre_truncation > MAX_POSITIONS);
        assert_eq!(actual_counts.last().unwrap().embedded, MAX_POSITIONS);
        assert_eq!(
            service.max_context(),
            reference.config().max_position_embeddings
        );
        assert_eq!(service.representation().loader_format, BERT_LOADER_FORMAT);
        assert_eq!(service.representation().dimensions, DIMENSIONS);
        assert_eq!(
            service
                .encode_batch(&inputs)
                .expect("service batch must encode"),
            reference
                .encode_batch(&references)
                .expect("reference batch must encode")
        );
    }

    #[test]
    fn text_plan_counts_only_usable_positions_with_a_longer_tokenizer_limit() {
        use crate::serve::embeddings::check_embeddings_item_fits_window;

        let temp = tempfile::tempdir().unwrap();
        let path = fixture(temp.path(), "roberta");
        let config = path.join("config.json");
        let mut fields: serde_json::Value =
            serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
        fields["model_type"] = "xlm-roberta".into();
        fields["pad_token_id"] = 1.into();
        fs::write(config, serde_json::to_vec(&fields).unwrap()).unwrap();
        for (limit, expected) in [(MAX_POSITIONS, MAX_POSITIONS - 2), (8, 8)] {
            fs::write(
                path.join("tokenizer_config.json"),
                format!(r#"{{"model_max_length":{limit}}}"#),
            )
            .unwrap();
            let model = BertModel::from_directory(&path).unwrap();
            assert_eq!(model.tokenizer().max_seq_len(), limit);
            let service = plan_text_embeddings(&path, None).unwrap().load().unwrap();
            let window = service.max_context();
            assert_eq!(window, expected);
            let texts = ["hello ".repeat(window - 2), "hello ".repeat(window - 1)];
            let counts = service.count_batch(&texts);
            for (i, text) in texts.iter().enumerate() {
                assert_eq!(counts[i].pre_truncation, window + i);
                assert_eq!(
                    counts[i].embedded,
                    model.embedding_token_counts(text).embedded
                );
            }
            check_embeddings_item_fits_window(0, counts[0].pre_truncation, window).unwrap();
            let err =
                check_embeddings_item_fits_window(1, counts[1].pre_truncation, window).unwrap_err();
            assert_eq!(err.code(), "context_length_exceeded");
        }
    }

    #[test]
    fn text_plan_uses_basename_pooling_then_applies_override() {
        let temp = tempfile::tempdir().expect("temporary directory must be created");
        let cases = [
            ("bge-default-fixture", None, BertPooling::CLS),
            ("all-minilm-default-fixture", None, BertPooling::Mean),
            ("bge-override-fixture", Some("mean"), BertPooling::Mean),
        ];
        let inputs = input_strings();
        let references: Vec<&str> = inputs.iter().map(String::as_str).collect();

        for (name, override_value, expected_pooling) in cases {
            let path = fixture(temp.path(), name);
            let mut reference = BertModel::from_directory(&path).expect("fixture must load");
            reference.set_pooling(expected_pooling);
            let service = plan_text_embeddings(&path, override_value.map(str::to_owned))
                .expect("fixture must select a text provider")
                .load()
                .expect("fixture service must load");
            assert_eq!(
                service
                    .encode_batch(&inputs)
                    .expect("service batch must encode"),
                reference
                    .encode_batch(&references)
                    .expect("reference batch must encode")
            );
        }
    }

    #[test]
    fn text_plan_reports_load_errors_before_invalid_pooling() {
        let temp = tempfile::tempdir().expect("temporary directory must be created");
        let missing = temp.path().join("missing");
        let Err(missing_error) = plan_text_embeddings(&missing, Some("invalid".to_owned()))
            .expect("missing paths use the legacy BERT fallback")
            .load()
        else {
            panic!("missing path must fail before pooling validation");
        };
        assert_eq!(
            missing_error,
            format!("embedding model directory not found: {}", missing.display())
        );

        let malformed = temp.path().join("malformed");
        fs::create_dir(&malformed).expect("malformed directory must be created");
        let Err(malformed_error) = plan_text_embeddings(&malformed, Some("invalid".to_owned()))
            .expect("malformed paths use the legacy BERT fallback")
            .load()
        else {
            panic!("checkpoint load must fail before pooling validation");
        };
        assert!(malformed_error.starts_with(&format!(
            "embedding model load failed ({}): ",
            malformed.display()
        )));
    }

    fn identified(path: &std::path::Path, pool: Option<&str>) -> TextEmbeddingHandle {
        plan_text_embeddings(path, pool.map(str::to_owned))
            .unwrap()
            .load_identified()
            .unwrap()
    }

    fn identity_fixture(parent: &std::path::Path) -> PathBuf {
        let path = fixture(parent, "bge-small-en-v1.5");
        // Fix the exact bytes independently of the fixture serializer's float spelling.
        fs::write(path.join("config.json"), br#"{"model_type":"bert","vocab_size":10,"hidden_size":384,"num_hidden_layers":1,"num_attention_heads":6,"intermediate_size":16,"max_position_embeddings":16,"type_vocab_size":2,"layer_norm_eps":0.00001}"#).unwrap();
        path
    }

    #[test]
    fn text_identity_keeps_both_length_probes_on_wordpiece_fallback() {
        let temp = tempfile::tempdir().unwrap();
        let path = identity_fixture(temp.path());
        let inputs = input_strings();
        let ordinary = || plan_text_embeddings(&path, None).unwrap().load().unwrap();
        let expected = ordinary().encode_batch(&inputs).unwrap();

        fs::write(path.join("tokenizer.json"), b"{}").unwrap();
        let model = BertModel::from_directory_with_report(&path).unwrap();
        let report = model.load_report().unwrap();
        assert_eq!(report.tokenizer_format(), "wordpiece-vocab-txt");
        let [json, first, second, vocab] = report.tokenizer() else {
            panic!("expected JSON, both length probes and the vocabulary")
        };
        assert_eq!(json.0, "read.0/tokenizer.json");
        assert_eq!(first.0, "read.1/config.json");
        assert_eq!(second.0, "read.2/config.json");
        assert_eq!(vocab.0, "read.3/vocab.txt");
        assert_eq!(&first.1, report.config());
        assert_eq!(first.1, second.1);

        assert_eq!(ordinary().encode_batch(&inputs).unwrap(), expected);
        let (vectors, identity, _) = identified(&path, None)
            .encode_batch_identified(&inputs)
            .unwrap();
        assert_eq!(vectors, expected);
        let EmbeddingSpaceIdentity::Known(id) = identity else {
            panic!("missing Full identity")
        };
        assert_eq!(
            id.to_string(),
            "lattice-embedding-space:v1:full:sha256:c03257b246af765d2ff09e7b9613b4f18375bf7a2255fd7d4238e680fd9c1256"
        );
    }

    #[test]
    fn text_identity_preserves_order_and_is_bound_to_the_loaded_checkpoint() {
        let temp = tempfile::tempdir().unwrap();
        let path = identity_fixture(temp.path());
        let inputs = input_strings();
        let ordinary = plan_text_embeddings(&path, None).unwrap().load().unwrap();
        let (expected, absent, cpu) = ordinary.encode_batch_identified(&inputs).unwrap();
        assert_eq!(expected, ordinary.encode_batch(&inputs).unwrap());
        assert!(matches!(absent, EmbeddingSpaceIdentity::Unavailable));
        assert_eq!(cpu, Some(Backend::Cpu));

        let handle = identified(&path, None);
        let bound_handle = handle.clone();
        let (vectors, identity, backend) = handle.encode_batch_identified(&inputs).unwrap();
        assert_eq!(vectors, expected);
        assert_eq!(backend, cpu);
        let EmbeddingSpaceIdentity::Known(id) = &identity else {
            panic!("missing Full identity")
        };
        assert_eq!(
            id.to_string(),
            "lattice-embedding-space:v1:full:sha256:8ce50a1ce78488d5c63b3c6fe8a7be5d545fccf94be7988d0234ec0e38b0b457"
        );
        let (empty, unavailable, backend) = handle.encode_batch_identified(&[]).unwrap();
        assert!(empty.is_empty());
        assert!(matches!(unavailable, EmbeddingSpaceIdentity::Unavailable));
        assert!(!absent.known_match(&unavailable));
        assert_eq!(backend, None);

        fs::rename(&path, temp.path().join("previous")).unwrap();
        let replacement = identity_fixture(temp.path());
        let weights = replacement.join("model.safetensors");
        let mut data = fs::read(&weights).unwrap();
        // Flip the last output LayerNorm bias sign, preserving the header.
        *data.last_mut().unwrap() ^= 0x80;
        fs::write(weights, data).unwrap();
        let (changed, current, _) = identified(&path, None)
            .encode_batch_identified(&inputs)
            .unwrap();
        assert!(matches!(current, EmbeddingSpaceIdentity::Known(_)));
        assert!(!identity.known_match(&current));
        assert_ne!(vectors, changed);
        let (again, bound, _) = bound_handle.encode_batch_identified(&inputs).unwrap();
        assert!(identity.known_match(&bound));
        assert_eq!(vectors, again);
    }

    #[test]
    fn text_identity_uses_resolved_pooling_and_length_inputs() {
        let temp = tempfile::tempdir().unwrap();
        let bge = fixture(temp.path(), "bge-default");
        let other = fixture(temp.path(), "bge-alias");
        let mean = fixture(temp.path(), "all-minilm-default");
        let space = |path: &std::path::Path, pool| {
            let (_, id, _) = identified(path, pool)
                .encode_batch_identified(&input_strings())
                .unwrap();
            assert!(matches!(id, EmbeddingSpaceIdentity::Known(_)));
            id
        };
        let cls = space(&bge, None);
        assert!(cls.known_match(&space(&other, None)));
        assert!(cls.known_match(&space(&mean, Some("cls"))));
        let default_mean = space(&mean, None);
        assert!(!cls.known_match(&default_mean));
        assert!(default_mean.known_match(&space(&bge, Some("mean"))));
        fs::write(
            bge.join("tokenizer_config.json"),
            br#"{"model_max_length":8}"#,
        )
        .unwrap();
        assert!(!cls.known_match(&space(&bge, None)));
    }

    #[test]
    fn text_identified_load_distinguishes_missing_evidence_from_errors() {
        let temp = tempfile::tempdir().unwrap();
        let path = fixture(temp.path(), "bge-inferred");
        fs::remove_file(path.join("config.json")).unwrap();
        let (vectors, id, backend) = identified(&path, None)
            .encode_batch_identified(&input_strings())
            .unwrap();
        assert_eq!(vectors.len(), INPUTS.len());
        assert!(matches!(id, EmbeddingSpaceIdentity::Unavailable));
        assert_eq!(backend, Some(Backend::Cpu));
        let error = || {
            plan_text_embeddings(&path, Some("invalid".into()))
                .unwrap()
                .load_identified()
                .err()
                .unwrap()
        };
        assert!(error().starts_with("invalid --embedding-pooling"));
        fs::remove_file(path.join("model.safetensors")).unwrap();
        assert!(error().starts_with("embedding model load failed"));
    }
}
