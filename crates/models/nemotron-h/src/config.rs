//! The configuration format of the Nemotron Labs Cascade 3 decoder.

use std::path::Path;

use lattice_inference_core::InferenceError;
use lattice_weights::bounded_config::{MAX_CONFIG_JSON_BYTES, read_config_json_bounded};
use serde::{Deserialize, de::IgnoredAny};

/// The mixer following a layer's input norm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Mamba-2 state space mixer (`M`).
    Mamba,
    /// Routed and shared experts (`E`).
    Moe,
    /// Grouped-query attention (`*`).
    Attention,
}

/// A validated configuration. Keeping the fields private preserves the bounds on the tensor list.
#[derive(Debug, Clone)]
pub struct NemotronHConfig {
    pub(crate) raw: Raw,
    layers: Vec<LayerKind>,
}

impl NemotronHConfig {
    /// Read a bounded `config.json` from a checkpoint directory.
    ///
    /// # Errors
    ///
    /// Returns an error for unreadable files or any error from [`Self::from_json`].
    pub fn from_dir(dir: &Path) -> Result<Self, InferenceError> {
        Self::from_json(&read_config(dir)?)
    }

    /// Parse the Cascade 3 variant of `nemotron_h`.
    ///
    /// # Errors
    ///
    /// Unknown fields, unsupported variants and inconsistent dimensions are refused.
    pub fn from_json(json: &str) -> Result<Self, InferenceError> {
        if json.len() as u64 > MAX_CONFIG_JSON_BYTES {
            return Err(error("config is too large"));
        }
        let raw: Raw = serde_json::from_str(json).map_err(error)?;
        let layers = raw.validate()?;
        Ok(Self { raw, layers })
    }

    /// Mixers in decoder order.
    pub fn layers(&self) -> &[LayerKind] {
        &self.layers
    }

    /// Number of rows of both the embedding and the independent output head.
    pub fn vocab_size(&self) -> usize {
        self.raw.vocab_size
    }

    /// Residual stream width.
    pub fn hidden_size(&self) -> usize {
        self.raw.hidden_size
    }

    /// Configured context window in tokens.
    pub fn max_position_embeddings(&self) -> usize {
        self.raw.max_position_embeddings
    }

    /// Width of the Mamba state output. Cascade 3's `expand * hidden_size` would give 5,376
    /// instead of the stored width of 4,096.
    pub fn mamba_width(&self) -> usize {
        self.raw.mamba_num_heads * self.raw.mamba_head_dim
    }
}

pub(crate) fn read_config(dir: &Path) -> Result<String, InferenceError> {
    read_config_json_bounded(&dir.join("config.json"), "Nemotron-H config")
}

fn error(message: impl std::fmt::Display) -> InferenceError {
    InferenceError::Inference(format!("Nemotron-H config: {message}"))
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Raw {
    model_type: String,
    architectures: [String; 1],
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    hybrid_override_pattern: String,
    max_position_embeddings: usize,
    bos_token_id: usize,
    eos_token_id: usize,
    pad_token_id: usize,
    pub(crate) layer_norm_epsilon: f32,
    norm_eps: f32,
    tie_word_embeddings: bool,
    residual_in_fp32: bool,
    pub(crate) num_attention_heads: usize,
    pub(crate) num_key_value_heads: usize,
    pub(crate) head_dim: usize,
    attention_bias: bool,
    sliding_window: Option<usize>,
    pub(crate) mamba_num_heads: usize,
    pub(crate) mamba_head_dim: usize,
    pub(crate) n_groups: usize,
    pub(crate) ssm_state_size: usize,
    pub(crate) conv_kernel: usize,
    chunk_size: usize,
    mamba_hidden_act: String,
    mamba_proj_bias: bool,
    use_bias: bool,
    use_conv_bias: bool,
    pub(crate) n_routed_experts: usize,
    n_shared_experts: usize,
    pub(crate) moe_intermediate_size: usize,
    pub(crate) moe_shared_expert_intermediate_size: usize,
    pub(crate) num_experts_per_tok: usize,
    pub(crate) n_group: usize,
    pub(crate) topk_group: usize,
    norm_topk_prob: bool,
    pub(crate) routed_scaling_factor: f32,
    mlp_bias: bool,
    mlp_hidden_act: String,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "auto_map")]
    _auto_map: Option<IgnoredAny>,
    #[serde(rename = "dtype")]
    _dtype: Option<IgnoredAny>,
    #[serde(rename = "expand")]
    _expand: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout")]
    _hidden_dropout: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "intermediate_size")]
    _intermediate_size: Option<IgnoredAny>,
    #[serde(rename = "num_logits_to_keep")]
    _num_logits_to_keep: Option<IgnoredAny>,
    #[serde(rename = "partial_rotary_factor")]
    _partial_rotary_factor: Option<IgnoredAny>,
    #[serde(rename = "rescale_prenorm_residual")]
    _rescale_prenorm_residual: Option<IgnoredAny>,
    #[serde(rename = "rope_theta")]
    _rope_theta: Option<IgnoredAny>,
    #[serde(rename = "time_step_floor")]
    _time_step_floor: Option<IgnoredAny>,
    #[serde(rename = "time_step_max")]
    _time_step_max: Option<IgnoredAny>,
    #[serde(rename = "time_step_min")]
    _time_step_min: Option<IgnoredAny>,
    #[serde(rename = "torch_dtype")]
    _torch_dtype: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
    #[serde(rename = "use_mamba_kernels")]
    _use_mamba_kernels: Option<IgnoredAny>,
}

impl Raw {
    fn validate(&self) -> Result<Vec<LayerKind>, InferenceError> {
        for (field, supported) in [
            ("model_type", self.model_type == "nemotron_h"),
            (
                "architectures",
                self.architectures[0] == "NemotronHForCausalLM",
            ),
            ("tie_word_embeddings", !self.tie_word_embeddings),
            ("residual_in_fp32", !self.residual_in_fp32),
            ("attention_bias", !self.attention_bias),
            ("sliding_window", self.sliding_window.is_none()),
            ("mamba_hidden_act", self.mamba_hidden_act == "silu"),
            ("mamba_proj_bias", !self.mamba_proj_bias),
            ("use_bias", !self.use_bias),
            ("use_conv_bias", self.use_conv_bias),
            ("mlp_bias", !self.mlp_bias),
            ("mlp_hidden_act", self.mlp_hidden_act == "relu2"),
            ("n_shared_experts", self.n_shared_experts == 1),
            ("norm_topk_prob", self.norm_topk_prob),
        ] {
            if !supported {
                return Err(error(format!("unsupported {field}")));
            }
        }
        for (field, dim) in [
            ("hidden_size", self.hidden_size),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("mamba_num_heads", self.mamba_num_heads),
            ("mamba_head_dim", self.mamba_head_dim),
            ("n_groups", self.n_groups),
            ("ssm_state_size", self.ssm_state_size),
            ("conv_kernel", self.conv_kernel),
            ("chunk_size", self.chunk_size),
            ("n_routed_experts", self.n_routed_experts),
            ("moe_intermediate_size", self.moe_intermediate_size),
            (
                "moe_shared_expert_intermediate_size",
                self.moe_shared_expert_intermediate_size,
            ),
            ("num_experts_per_tok", self.num_experts_per_tok),
            ("n_group", self.n_group),
            ("topk_group", self.topk_group),
        ] {
            if !(1..=65_536).contains(&dim) {
                return Err(error(format!("{field} is outside 1..=65536")));
            }
        }
        if !(1..=1 << 20).contains(&self.vocab_size)
            || [self.bos_token_id, self.eos_token_id, self.pad_token_id]
                .into_iter()
                .any(|id| id >= self.vocab_size)
        {
            return Err(error("invalid vocab_size or special token id"));
        }
        if !(1..=1 << 24).contains(&self.max_position_embeddings) {
            return Err(error("invalid max_position_embeddings"));
        }
        if !self.layer_norm_epsilon.is_finite()
            || self.layer_norm_epsilon <= 0.0
            || self.layer_norm_epsilon != self.norm_eps
        {
            return Err(error(
                "layer_norm_epsilon and norm_eps must agree and be positive",
            ));
        }
        if !self.routed_scaling_factor.is_finite() || self.routed_scaling_factor <= 0.0 {
            return Err(error("invalid routed_scaling_factor"));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(error("num_key_value_heads must divide num_attention_heads"));
        }
        if !self.mamba_num_heads.is_multiple_of(self.n_groups) {
            return Err(error("n_groups must divide mamba_num_heads"));
        }
        // Bound each term of the fused projections before doing arithmetic in usize.
        for (name, rows, cols) in [
            ("attention", self.num_attention_heads, self.head_dim),
            ("Mamba", self.mamba_num_heads, self.mamba_head_dim),
            ("SSM", self.n_groups, self.ssm_state_size),
        ] {
            if rows > (1 << 20) / cols {
                return Err(error(format!("{name} projection is too wide")));
            }
        }
        // The router ranks each group by the sum of its two best corrected scores.
        let per_group = self.n_routed_experts / self.n_group;
        if !self.n_routed_experts.is_multiple_of(self.n_group)
            || per_group < 2
            || self.topk_group > self.n_group
            || self.num_experts_per_tok > self.topk_group * per_group
        {
            return Err(error(
                "inconsistent n_group, topk_group or num_experts_per_tok",
            ));
        }
        if !(1..=1024).contains(&self.num_hidden_layers)
            || self.hybrid_override_pattern.len() != self.num_hidden_layers
        {
            return Err(error(
                "hybrid_override_pattern must match num_hidden_layers in 1..=1024",
            ));
        }
        let layers = self
            .hybrid_override_pattern
            .bytes()
            .enumerate()
            .map(|(i, code)| match code {
                b'M' => Ok(LayerKind::Mamba),
                b'E' => Ok(LayerKind::Moe),
                b'*' => Ok(LayerKind::Attention),
                _ => Err(error(format!(
                    "invalid hybrid_override_pattern at layer {i}"
                ))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Each routed expert contributes two separately named tensors in every MoE layer.
        let moe_layers = layers
            .iter()
            .filter(|&&kind| kind == LayerKind::Moe)
            .count();
        if moe_layers * self.n_routed_experts > 32_768 {
            return Err(error("too many routed experts across layers"));
        }
        Ok(layers)
    }
}
