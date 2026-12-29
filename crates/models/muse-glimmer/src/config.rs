//! Configuration of the two towers and their projector.

use std::path::Path;

use lattice_inference_core::InferenceError;
use lattice_weights::bounded_config::{MAX_CONFIG_JSON_BYTES, read_config_json_bounded};
use serde::Deserialize;

/// Attention selection at a specific layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum Attention {
    /// Text attention within the sliding window, with rotary positions.
    #[serde(rename = "sliding_attention")]
    Sliding,
    /// Local attention in the vision tower.
    #[serde(rename = "window_attention")]
    Window,
    /// Attention over the whole sequence.
    #[serde(rename = "full_attention")]
    Full,
}

/// The validated text, vision and projection geometry of a Muse-Glimmer checkpoint.
#[derive(Debug, Clone)]
pub struct MuseGlimmerConfig {
    pub(crate) text: Text,
    pub(crate) vision: Vision,
    pub(crate) merged: usize,
    pub(crate) projector: usize,
    pub(crate) patch_width: usize,
}

impl MuseGlimmerConfig {
    /// Read `config.json` under the checkpoint directory with the shared size limit.
    ///
    /// # Errors
    ///
    /// Fails for unreadable files or any error from [`Self::from_json`].
    pub fn from_dir(dir: &Path) -> Result<Self, InferenceError> {
        Self::from_json(&read_config_json_bounded(
            &dir.join("config.json"),
            "Muse-Glimmer config",
        )?)
    }

    /// Parse a Muse-Glimmer conditional generation configuration.
    ///
    /// # Errors
    ///
    /// Fails on unknown fields, unsupported variants and inconsistent dimensions or schedules.
    pub fn from_json(json: &str) -> Result<Self, InferenceError> {
        if json.len() as u64 > MAX_CONFIG_JSON_BYTES {
            return Err(error("config is too large"));
        }
        let root: Root = serde_json::from_str(json).map_err(error)?;
        let (text, vision) = (root.text_config, root.vision_config);
        require(
            root.model_type == "muse_glimmer"
                && root.architectures[0] == "MuseGlimmerForConditionalGeneration",
            "model_type or architectures",
        )?;
        require(root.dtype == "bfloat16", "dtype")?;
        require(root.projector_hidden_act == "gelu", "projector_hidden_act")?;
        dimension("projector_hidden_size", root.projector_hidden_size)?;
        text.validate()?;
        vision.validate()?;
        require(
            [
                text.bos_token_id,
                text.eos_token_id,
                text.pad_token_id,
                root.image_token_id,
                root.video_token_id,
            ]
            .iter()
            .all(|&id| id < text.vocab_size),
            "token id outside vocab_size",
        )?;
        let merged = product(
            "merge_size",
            &[vision.hidden_size, vision.merge_size, vision.merge_size],
        )?;
        require(
            merged == root.out_hidden_size,
            "out_hidden_size disagrees with merge_size",
        )?;
        let patch_width = product(
            "patch_size",
            &[
                3,
                vision.patch_temporal,
                vision.patch_size,
                vision.patch_size,
            ],
        )?;
        Ok(Self {
            text,
            vision,
            merged,
            projector: root.projector_hidden_size,
            patch_width,
        })
    }

    /// Text attention in layer order.
    pub fn text_layers(&self) -> &[Attention] {
        &self.text.layer_types
    }

    /// Vision attention in layer order, including the last two layers.
    pub fn vision_layers(&self) -> &[Attention] {
        &self.vision.layer_types
    }

    /// Sliding text window in tokens.
    pub fn sliding_window(&self) -> usize {
        self.text.sliding_window
    }

    /// Per-layer text rotary bases. A zero disables rotation in a full-attention layer.
    pub fn layer_rope_theta(&self) -> &[f64] {
        &self.text.layer_rope_theta
    }

    /// Maximum configured text sequence length.
    pub fn max_position_embeddings(&self) -> usize {
        self.text.max_position_embeddings
    }
}

fn error(message: impl std::fmt::Display) -> InferenceError {
    InferenceError::Inference(format!("Muse-Glimmer config: {message}"))
}

fn require(ok: bool, field: &str) -> Result<(), InferenceError> {
    if ok {
        Ok(())
    } else {
        Err(error(format!("invalid {field}")))
    }
}

fn dimension(field: &str, n: usize) -> Result<(), InferenceError> {
    require((1..=65_536).contains(&n), field)
}

fn product(field: &str, dims: &[usize]) -> Result<usize, InferenceError> {
    dims.iter()
        .try_fold(1usize, |acc, &n| acc.checked_mul(n))
        .filter(|n| (1..=1 << 24).contains(n))
        .ok_or_else(|| error(format!("invalid {field} product")))
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Root {
    architectures: [String; 1],
    model_type: String,
    dtype: String,
    image_token_id: usize,
    video_token_id: usize,
    out_hidden_size: usize,
    projector_hidden_act: String,
    projector_hidden_size: usize,
    text_config: Text,
    vision_config: Vision,
    #[serde(rename = "transformers_version")]
    _version: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    rope_theta: f64,
    rope_type: String,
}

impl Rope {
    fn validate(&self) -> Result<(), InferenceError> {
        require(
            self.rope_type == "default" && positive(self.rope_theta),
            "rope_parameters",
        )
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Text {
    model_type: String,
    pub(crate) vocab_size: usize,
    pub(crate) hidden_size: usize,
    pub(crate) intermediate_size: usize,
    pub(crate) num_attention_heads: usize,
    pub(crate) num_key_value_heads: usize,
    pub(crate) head_dim: usize,
    num_hidden_layers: usize,
    layer_types: Vec<Attention>,
    layer_rope_theta: Vec<f64>,
    rope_parameters: Rope,
    max_position_embeddings: usize,
    sliding_window: usize,
    attention_bias: bool,
    tie_word_embeddings: bool,
    hidden_activation: String,
    bos_token_id: usize,
    eos_token_id: usize,
    pad_token_id: usize,
    pub(crate) final_logit_softcapping: f64,
    pub(crate) qk_scale_factor: f64,
    pub(crate) rms_norm_eps: f64,
    pub(crate) post_norm_eps: f64,
    pub(crate) output_multiplier: f64,
    #[serde(rename = "attention_dropout")]
    _dropout: Option<f64>,
    #[serde(rename = "initializer_range")]
    _init: Option<f64>,
    #[serde(rename = "use_cache")]
    _cache: Option<bool>,
}

impl Text {
    fn validate(&self) -> Result<(), InferenceError> {
        require(
            self.model_type == "muse_glimmer_text",
            "text_config.model_type",
        )?;
        require(!self.attention_bias, "attention_bias")?;
        require(!self.tie_word_embeddings, "tie_word_embeddings")?;
        require(self.hidden_activation == "silu", "hidden_activation")?;
        require((1..=1 << 20).contains(&self.vocab_size), "vocab_size")?;
        require(
            (1..=1 << 24).contains(&self.max_position_embeddings),
            "max_position_embeddings",
        )?;
        require(
            (1..=self.max_position_embeddings).contains(&self.sliding_window),
            "sliding_window",
        )?;
        for (name, n) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
        ] {
            dimension(name, n)?;
        }
        require(self.head_dim.is_multiple_of(2), "head_dim")?;
        require(
            self.num_attention_heads
                .is_multiple_of(self.num_key_value_heads),
            "num_key_value_heads",
        )?;
        product("query width", &[self.num_attention_heads, self.head_dim])?;
        for (name, n) in [
            ("qk_scale_factor", self.qk_scale_factor),
            ("post_norm_eps", self.post_norm_eps),
            ("rms_norm_eps", self.rms_norm_eps),
            ("output_multiplier", self.output_multiplier),
            ("final_logit_softcapping", self.final_logit_softcapping),
        ] {
            require(positive(n), name)?;
        }
        self.rope_parameters.validate()?;
        require(
            (1..=1024).contains(&self.num_hidden_layers)
                && self.layer_types.len() == self.num_hidden_layers
                && self.layer_rope_theta.len() == self.num_hidden_layers,
            "text layer_types or layer_rope_theta length",
        )?;
        for (i, (kind, &theta)) in self
            .layer_types
            .iter()
            .zip(&self.layer_rope_theta)
            .enumerate()
        {
            let ok = match kind {
                Attention::Sliding => theta == self.rope_parameters.rope_theta,
                Attention::Full => theta == 0.0,
                Attention::Window => false,
            };
            if !ok {
                return Err(error(format!(
                    "mismatched text layer_types and layer_rope_theta at layer {i}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Vision {
    model_type: String,
    pub(crate) hidden_size: usize,
    pub(crate) intermediate_size: usize,
    pub(crate) max_position_embeddings: usize,
    hidden_act: String,
    layer_norm_eps: f64,
    layer_types: Vec<Attention>,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    patch_size: usize,
    patch_temporal: usize,
    merge_size: usize,
    pos_emb_height: usize,
    pos_emb_width: usize,
    rope_parameters: Rope,
    use_ij_pos_encoding: bool,
    video_compression_ratio: usize,
}

impl Vision {
    fn validate(&self) -> Result<(), InferenceError> {
        require(
            self.model_type == "muse_glimmer_vision",
            "vision_config.model_type",
        )?;
        require(self.hidden_act == "gelu", "hidden_act")?;
        require(self.use_ij_pos_encoding, "use_ij_pos_encoding")?;
        require(positive(self.layer_norm_eps), "layer_norm_eps")?;
        self.rope_parameters.validate()?;
        for (name, n) in [
            ("vision hidden_size", self.hidden_size),
            ("vision intermediate_size", self.intermediate_size),
            ("vision num_attention_heads", self.num_attention_heads),
            ("video_compression_ratio", self.video_compression_ratio),
        ] {
            dimension(name, n)?;
        }
        require(
            self.hidden_size.is_multiple_of(self.num_attention_heads),
            "vision num_attention_heads",
        )?;
        require(
            (1..=1024).contains(&self.num_hidden_layers)
                && self.layer_types.len() == self.num_hidden_layers
                && !self.layer_types.contains(&Attention::Sliding),
            "vision layer_types",
        )?;
        let positions = product("position grid", &[self.pos_emb_height, self.pos_emb_width])?;
        require(
            positions == self.max_position_embeddings,
            "vision max_position_embeddings",
        )
    }
}
