//! Successful-load evidence for directory-backed and in-memory BERT models.

use super::{BertConfig, BertModel, infer_config_from_safetensors};
use lattice_inference_core::InferenceError;
use lattice_tokenizer::common::{
    load_tokenizer_capped_by_config_with_report, load_tokenizer_with_report,
};
use lattice_weights::SafetensorsFile;
use lattice_weights::consumed::{
    ConsumedBytes, ConsumedSafetensors, DigestRequest, WeightDigestMode,
};
use std::path::Path;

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
    /// weight-value edits. Missing explicit config yields no authoritative report.
    /// The observer receives actual digest requests, independently of model reads.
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
        let (tokenizer, tokenizer_inputs) = if managed {
            load_tokenizer_capped_by_config_with_report(dir, super::pins_wordpiece_vocab(dir))?
        } else {
            load_tokenizer_with_report(dir)?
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
        // The tokenizer's length lookup may already have read `config.json`; the
        // model config is parsed from those same bytes, so the cap and the config
        // cannot come from two different versions of the file.
        let config_path = dir.join("config.json");
        let tokenizer_config = tokenizer_inputs
            .inputs
            .iter()
            .find(|input| input.logical_identifier == "config.json");
        let config_text = match tokenizer_config {
            Some(input) => Some(
                String::from_utf8(input.bytes.clone())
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
            let tokenizer = tokenizer_inputs
                .inputs
                .into_iter()
                .enumerate()
                .map(|(index, input)| {
                    let name = format!("read.{index}/{}", input.logical_identifier);
                    let report = ConsumedBytes::capture(&input.bytes, &name, observe);
                    (name, report)
                })
                .collect();
            model.load_report = Some(BertLoadReport {
                config,
                tokenizer,
                tokenizer_format: tokenizer_inputs.format,
                weights,
                tokenizer_settings: tokenizer_inputs.settings,
            });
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
}
