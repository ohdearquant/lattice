//! Successful-load evidence for directory-backed and in-memory BERT models.

use super::{BertConfig, BertModel, infer_config_from_safetensors};
use lattice_arch::embedding_space::{
    Artifact, ArtifactRole, EmbeddingSpaceDescriptor, IdentityMode, PolicyEntry, PolicyValue,
};
use lattice_inference_core::InferenceError;
use lattice_tokenizer::common::{
    load_tokenizer_capped_by_config_observed, load_tokenizer_observed,
};
use lattice_weights::SafetensorsFile;
use lattice_weights::consumed::{
    ConsumedBytes, ConsumedSafetensors, DigestRequest, WeightDigestMode,
};
use std::path::Path;

/// Revision of BERT native output semantics not already distinguished by inputs.
const OUTPUT_REVISION: &str = "bert-native-output-v3";

const fn identity_mode(mode: WeightDigestMode) -> IdentityMode {
    match mode {
        WeightDigestMode::Full => IdentityMode::Full,
        WeightDigestMode::Header => IdentityMode::Header,
    }
}

const _: () = {
    assert!(matches!(
        identity_mode(WeightDigestMode::Full),
        IdentityMode::Full
    ));
    assert!(matches!(
        identity_mode(WeightDigestMode::Header),
        IdentityMode::Header
    ));
};

/// Inputs retained only after BERT weight assembly succeeds.
#[derive(Clone, Debug)]
pub struct BertLoadReport {
    config: ConsumedBytes,
    tokenizer: Vec<(String, ConsumedBytes)>,
    tokenizer_format: &'static str,
    weights: ConsumedSafetensors,
    pub(super) tokenizer_settings: Vec<(String, lattice_tokenizer::common::TokenizerPolicyValue)>,
}

impl BertLoadReport {
    /// Exact consumed config-file digest and size.
    pub fn config(&self) -> &ConsumedBytes {
        &self.config
    }
    /// Ordered reads made by tokenizer parsing and effective-length resolution.
    pub fn tokenizer(&self) -> &[(String, ConsumedBytes)] {
        &self.tokenizer
    }
    /// Actual selected tokenizer parser, including fallback format.
    pub fn tokenizer_format(&self) -> &'static str {
        self.tokenizer_format
    }
    /// Resolved tokenizer selectors, including special-token defaults and length caps.
    pub fn tokenizer_settings(
        &self,
    ) -> &[(String, lattice_tokenizer::common::TokenizerPolicyValue)] {
        &self.tokenizer_settings
    }
    /// Evidence from the same parsed safetensors backing used for weight assembly.
    pub fn weights(&self) -> &ConsumedSafetensors {
        &self.weights
    }
}

impl BertModel {
    /// Load in-memory BERT inputs with Full evidence for the exact bytes consumed.
    /// The observer sees only digest requests. No file is opened or inferred.
    pub fn from_bytes_with_report(
        weights_bytes: Vec<u8>,
        config_json: &str,
        tokenizer_json: &str,
        observe: &mut dyn FnMut(DigestRequest),
    ) -> Result<Self, InferenceError> {
        let (mut model, tokenizer_format) =
            Self::from_bytes_capped(weights_bytes, config_json, tokenizer_json, None)?;
        let tokenizer_settings = model.tokenizer.embedding_settings().ok_or_else(|| {
            InferenceError::Tokenizer(
                "loaded tokenizer has no effective-setting declaration".into(),
            )
        })?;
        let name = "read.0/tokenizer.json";
        model.load_report = Some(BertLoadReport {
            config: ConsumedBytes::capture(config_json.as_bytes(), "config.json", observe),
            tokenizer: vec![(
                name.into(),
                ConsumedBytes::capture(tokenizer_json.as_bytes(), name, observe),
            )],
            tokenizer_format,
            tokenizer_settings,
            weights: model._safetensors.consumed_report(
                "model.safetensors",
                WeightDigestMode::Full,
                observe,
            ),
        });
        Ok(model)
    }

    /// Load with Full consumed-weight evidence by default.
    pub fn from_directory_with_report(dir: &Path) -> Result<Self, InferenceError> {
        Self::from_directory_with_digest_mode(dir, WeightDigestMode::Full, &mut |_| {})
    }

    /// Load and retain consumed-input evidence in the explicitly selected mode.
    ///
    /// Header omits tensor-data digests and cannot detect header-preserving
    /// weight-value edits. Missing explicit config yields no authoritative report,
    /// and then the observer is not called. Otherwise it receives the digest requests
    /// behind the report, independently of model reads.
    pub fn from_directory_with_digest_mode(
        dir: &Path,
        mode: WeightDigestMode,
        observe: &mut dyn FnMut(DigestRequest),
    ) -> Result<Self, InferenceError> {
        Self::from_directory_with_digest_mode_selecting_tokenizer(dir, mode, observe, false)
    }

    /// [`from_directory_with_digest_mode`](Self::from_directory_with_digest_mode)
    /// for a managed cache directory, reading only its pinned tokenizer file, with
    /// the sequence-length cap from `config.json` alone.
    pub(super) fn from_managed_directory_with_digest_mode(
        dir: &Path,
        mode: WeightDigestMode,
        observe: &mut dyn FnMut(DigestRequest),
    ) -> Result<Self, InferenceError> {
        Self::from_directory_with_digest_mode_selecting_tokenizer(dir, mode, observe, true)
    }

    fn from_directory_with_digest_mode_selecting_tokenizer(
        dir: &Path,
        mode: WeightDigestMode,
        observe: &mut dyn FnMut(DigestRequest),
        managed: bool,
    ) -> Result<Self, InferenceError> {
        // Each tokenizer input is digested while the tokenizer still holds it, so a large
        // `tokenizer.json` is not kept until the weights are read. Whether the load has a config
        // to report is known only after that read, so the digest requests wait: they reach the
        // observer after those of the weights and the config, or are dropped with the digests.
        let mut tokenizer_inputs = Vec::new();
        let mut tokenizer_requests = Vec::new();
        // Untyped tokenizer JSON can trigger two length probes. Use the last
        // recorded config for both model assembly and its digest.
        let mut tokenizer_config = None;
        let mut digest_input = |file: &str, bytes: &[u8]| {
            let name = format!("read.{}/{file}", tokenizer_inputs.len());
            let report = ConsumedBytes::capture(bytes, &name, &mut |request| {
                tokenizer_requests.push(request);
            });
            tokenizer_inputs.push((name, report));
            if file == "config.json" {
                tokenizer_config = Some(bytes.to_vec());
            }
        };
        let (tokenizer, selection) = if managed {
            load_tokenizer_capped_by_config_observed(
                dir,
                super::pins_wordpiece_vocab(dir),
                &mut digest_input,
            )?
        } else {
            load_tokenizer_observed(dir, &mut digest_input)?
        };
        let filename = "model.safetensors";
        let model_path = dir.join(filename);
        if !model_path.exists() {
            let sharded = dir.join("model.safetensors.index.json");
            if sharded.exists() {
                return Err(InferenceError::UnsupportedModel(format!(
                    "sharded safetensors are not supported yet: {}",
                    sharded.display()
                )));
            }
            return Err(InferenceError::ModelNotFound(format!(
                "missing model.safetensors in {}",
                dir.display()
            )));
        }
        let safetensors = Box::new(SafetensorsFile::open(&model_path)?);
        let config_path = dir.join("config.json");
        let config_text = match tokenizer_config {
            Some(bytes) => Some(
                String::from_utf8(bytes)
                    .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?,
            ),
            None if config_path.exists() => Some(std::fs::read_to_string(&config_path)?),
            None => None,
        };
        let config = match &config_text {
            Some(text) => BertConfig::from_json_str(text)?,
            None => infer_config_from_safetensors(&safetensors)?,
        };
        let mut model = Self::assemble(config, tokenizer, safetensors)?;
        if let Some(text) = config_text {
            let weights = model._safetensors.consumed_report(filename, mode, observe);
            let config = ConsumedBytes::capture(text.as_bytes(), "config.json", observe);
            model.load_report = Some(BertLoadReport {
                config,
                tokenizer: tokenizer_inputs,
                tokenizer_format: selection.format,
                weights,
                tokenizer_settings: selection.settings,
            });
            tokenizer_requests.into_iter().for_each(observe);
        }
        Ok(model)
    }

    /// Acquire a model through the ordinary cache/download path with selected evidence.
    pub fn from_pretrained_with_digest_mode(
        model_name: &str,
        mode: WeightDigestMode,
    ) -> Result<Self, InferenceError> {
        let model_dir = super::ensure_pretrained_dir(model_name)?;
        Self::from_managed_directory_with_digest_mode(&model_dir, mode, &mut |_| {})
    }

    /// The successful directory-load report, or no authoritative input origins.
    ///
    /// Ordinary and preloaded constructors remain unidentified. This report is
    /// retained with the model; callers must resolve current output policy too.
    pub fn load_report(&self) -> Option<&BertLoadReport> {
        self.load_report.as_ref()
    }

    /// Builds a BERT recipe from load evidence and resolved output settings.
    /// Raw Generic producers pass no paired query and passage prefixes.
    #[doc(hidden)]
    pub fn embedding_space_descriptor(
        &self,
        mode: IdentityMode,
        family: &str,
        paired_prefixes: Option<(&str, &str)>,
    ) -> Option<EmbeddingSpaceDescriptor> {
        let report = self.load_report()?;
        if identity_mode(report.weights().mode()) != mode {
            return None;
        }
        let mut artifacts = vec![
            Artifact {
                role: ArtifactRole::Config,
                logical_identifier: "config.json".into(),
                file_size: report.config().size(),
                recipe_digest: report.config().digest(),
            },
            Artifact {
                role: ArtifactRole::Safetensors,
                logical_identifier: "model.safetensors".into(),
                file_size: report.weights().file_size(),
                recipe_digest: report.weights().recipe_digest(),
            },
        ];
        artifacts.extend(report.tokenizer().iter().map(|(name, input)| Artifact {
            role: ArtifactRole::Tokenizer,
            logical_identifier: name.clone(),
            file_size: input.size(),
            recipe_digest: input.digest(),
        }));
        let config = self.config();
        let mut policy = Vec::new();
        let mut add = |key: &str, value| {
            policy.push(PolicyEntry {
                key: key.into(),
                value,
            })
        };
        for (key, value) in [
            ("config.vocab_size", config.vocab_size),
            ("config.hidden_size", config.hidden_size),
            ("config.num_hidden_layers", config.num_hidden_layers),
            ("config.num_attention_heads", config.num_attention_heads),
            ("config.intermediate_size", config.intermediate_size),
            (
                "config.max_position_embeddings",
                config.max_position_embeddings,
            ),
            ("config.type_vocab_size", config.type_vocab_size),
            (
                "input.max_tokens",
                self.tokenizer().max_seq_len().min(config.max_positions()),
            ),
            ("output.dimension", self.dimensions()),
        ] {
            add(key, PolicyValue::Unsigned(value as u64));
        }
        // Only RoBERTa-family checkpoints carry an offset; recording it for them alone
        // leaves every other BERT model's identity unchanged.
        if config.position_offset != 0 {
            add(
                "config.position_offset",
                PolicyValue::Unsigned(config.position_offset as u64),
            );
        }
        add(
            "config.layer_norm_eps",
            PolicyValue::F32(config.layer_norm_eps),
        );
        let (query, passage) = paired_prefixes.unwrap_or_default();
        let pooling = self.pooling().name();
        for (key, value) in [
            ("pooling", pooling),
            ("normalization", self.normalization().policy_name(false)),
            ("tokenizer.format", report.tokenizer_format()),
            ("tokenizer.program", "lattice-tokenizer-v2"),
            ("input.truncation_side", "right"),
            ("input.program", "single-sequence-special-tokens-v1"),
            ("role.generic", ""),
            ("role.query", query),
            ("role.passage", passage),
            (
                "role.compatibility",
                if paired_prefixes.is_some() {
                    "paired-query-passage;generic-unprefixed;text-only"
                } else {
                    "generic-unprefixed;text-only"
                },
            ),
            ("precision", "f32"),
            ("adapter", "none"),
            ("vision", "unsupported"),
        ] {
            add(key, PolicyValue::String(value.into()));
        }
        for (key, value) in report.tokenizer_settings() {
            use lattice_tokenizer::common::TokenizerPolicyValue as V;
            let value = match value {
                V::Boolean(value) => PolicyValue::Boolean(*value),
                V::Unsigned(value) => PolicyValue::Unsigned(*value),
                V::String(value) => PolicyValue::String(value.clone()),
                V::F32(value) => PolicyValue::F32(*value),
            };
            add(&format!("tokenizer.effective.{key}"), value);
        }
        Some(EmbeddingSpaceDescriptor {
            mode,
            output_revision: OUTPUT_REVISION.into(),
            producer_family: family.into(),
            artifacts,
            policy,
        })
    }
}
