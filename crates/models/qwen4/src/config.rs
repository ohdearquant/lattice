//! Parsed and validated `config.json` of Qwen4 mixture-of-experts checkpoints (`qwen4_moe`).
//!
//! A field this parser does not know is refused, and so is a known field whose value asks for
//! behaviour this crate does not describe. Fields that only matter in training are accepted and
//! not kept. Geometry is required: a missing dimension is not filled in from a default.

use std::path::Path;

use lattice_inference_core::InferenceError;
use lattice_weights::bounded_config::{MAX_CONFIG_JSON_BYTES, read_config_json_bounded};
use serde::Deserialize;
use serde::de::IgnoredAny;

use crate::ngram::NgramTable;

const MAX_DIM: usize = 1 << 20;
/// Bound on a stored width that is a product of configured dimensions.
const MAX_WIDTH: usize = 1 << 24;
const MAX_LAYERS: usize = 1024;
const MAX_NGRAM_HEADS: usize = 64;
/// With `MAX_NGRAM_HEADS`, keeps the row count of the table below `u32::MAX`.
const MAX_NGRAM_ROWS_BASE: usize = 1 << 25;
const MAX_NGRAM_SHARDS: usize = 1 << 16;
/// Seed of the hash multipliers when the config does not name one.
const DEFAULT_NGRAM_SEED: u64 = 1234;

/// Sequence mixer of one decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum MixerKind {
    /// Gated linear attention with a recurrent state.
    #[serde(rename = "linear_attention")]
    LinearAttention,
    /// Attention over the token groups an index selects. Published configs name it
    /// `full_attention`.
    #[serde(rename = "full_attention", alias = "indexed_attention")]
    SparseAttention,
}

/// Activation of the linear-attention output gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OutputGate {
    /// `1 / (1 + exp(-x))`.
    Sigmoid,
    /// `x * sigmoid(x)`.
    Silu,
}

/// Geometry of the linear-attention layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearAttentionConfig {
    /// Taps of the causal depthwise convolution.
    pub conv_kernel: usize,
    /// Width of one query or key head.
    pub key_head_dim: usize,
    /// Width of one value head.
    pub value_head_dim: usize,
    /// Query and key heads; divides `num_value_heads`.
    pub num_key_heads: usize,
    /// Value heads.
    pub num_value_heads: usize,
    /// Activation of the output gate.
    pub output_gate: OutputGate,
}

impl LinearAttentionConfig {
    /// Width of all query heads, and of all key heads.
    pub fn key_width(&self) -> usize {
        self.num_key_heads * self.key_head_dim
    }

    /// Width of all value heads.
    pub fn value_width(&self) -> usize {
        self.num_value_heads * self.value_head_dim
    }
}

/// Geometry of the sparse-attention layers and of the index that selects their tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseAttentionConfig {
    /// Query heads.
    pub num_heads: usize,
    /// Key/value heads; divides `num_heads`.
    pub num_kv_heads: usize,
    /// Width of one head.
    pub head_dim: usize,
    /// Query heads of the index. It has one key head.
    pub index_query_heads: usize,
    /// Width of one index head.
    pub index_head_dim: usize,
    /// Consecutive tokens that share one index key.
    pub group_size: usize,
    /// Tokens the selected groups may hold; a multiple of `group_size`.
    pub token_budget: usize,
}

/// Rotary position embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeConfig {
    /// Base of the inverse frequencies.
    pub theta: f64,
    /// Leading dimensions of each attention head that rotate.
    pub rotary_dim: usize,
    /// Frequencies given to the temporal, height and width positions, interleaved.
    pub sections: [usize; 3],
}

impl RopeConfig {
    /// Cosine and sine of the turn of each pair of values at a temporal, height and width
    /// position.
    ///
    /// Of every three frequencies the second follows the height position and the third the width
    /// position, as far as their sections reach. All others follow the temporal position.
    pub(crate) fn turns(&self, position: [usize; 3]) -> impl Iterator<Item = [f32; 2]> {
        (0..self.rotary_dim / 2).map(move |index| {
            let axis = match index % 3 {
                axis @ (1 | 2) if index < 3 * self.sections[axis] => axis,
                _ => 0,
            };
            let exponent = (2 * index) as f64 / self.rotary_dim as f64;
            let frequency = self.theta.powf(-exponent) as f32;
            let (sin, cos) = (position[axis] as f32 * frequency).sin_cos();
            [cos, sin]
        })
    }
}

/// Geometry of the mixture-of-experts feed-forward block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeConfig {
    /// Routed experts per layer.
    pub num_experts: usize,
    /// Routed experts used per token. Their router weights are renormalised to sum to one.
    pub experts_per_token: usize,
    /// Intermediate width of a routed expert.
    pub expert_width: usize,
    /// Intermediate width of the shared expert.
    pub shared_width: usize,
}

/// The parallel residual streams and the low-rank gates that mix them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidualConfig {
    /// Residual streams, each as wide as the hidden size.
    pub streams: usize,
    /// Rank of the mixing gate.
    pub rank: usize,
}

/// The n-gram table and the layer that reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramConfig {
    /// Decoder layer the table feeds, counted from zero. The config counts from one.
    pub layer: usize,
    /// Width of the rows one token reads, all heads together.
    pub embed_dim: usize,
    /// Taps of the depthwise convolution over the looked-up values.
    pub conv_kernel: usize,
    pub(crate) max_ngram: usize,
    pub(crate) heads_per_ngram: usize,
    /// Every head owns a prime number of rows, the smallest one not below this.
    pub rows_base: usize,
    /// The stored table is padded to a multiple of this many rows.
    pub rows_multiple: usize,
    /// Tensors the stored table is split into.
    pub shards: usize,
    /// Seed of the hash multipliers.
    pub seed: u64,
}

impl NgramConfig {
    /// Longest n-gram hashed. The shortest is two tokens.
    ///
    /// ```compile_fail,E0616
    /// pub fn invalidate(table: &mut lattice_model_qwen4::NgramConfig) {
    ///     table.max_ngram = 0;
    /// }
    /// ```
    pub fn max_ngram(&self) -> usize {
        self.max_ngram
    }

    /// Heads for each n-gram length.
    ///
    /// ```compile_fail,E0616
    /// pub fn invalidate(table: &mut lattice_model_qwen4::NgramConfig) {
    ///     table.heads_per_ngram = 0;
    /// }
    /// ```
    pub fn heads_per_ngram(&self) -> usize {
        self.heads_per_ngram
    }

    /// Heads over all n-gram lengths, which is also the rows read per token.
    pub fn num_heads(&self) -> usize {
        (self.max_ngram - 1) * self.heads_per_ngram
    }

    /// Width of one row.
    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.num_heads()
    }
}

/// The multi-token-prediction layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredictionConfig {
    /// Mixer of each prediction layer.
    pub layers: Vec<MixerKind>,
}

/// The text decoder.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4TextConfig {
    /// Hidden width, and the width of one residual stream.
    pub hidden_size: usize,
    pub(crate) vocab_size: usize,
    /// Declared context maximum, not an allocated capacity.
    pub max_position_embeddings: usize,
    /// RMS norm epsilon.
    pub rms_norm_eps: f64,
    /// End-of-sequence tokens. The first one also separates sequences for the n-gram table.
    pub eos_token_ids: Vec<u32>,
    /// Mixer of each decoder layer.
    pub layers: Vec<MixerKind>,
    /// Linear-attention layers.
    pub linear_attention: LinearAttentionConfig,
    /// Sparse-attention layers.
    pub sparse_attention: SparseAttentionConfig,
    /// Rotary position embedding of the sparse-attention layers and their index.
    pub rope: RopeConfig,
    /// Feed-forward block of every layer.
    pub moe: MoeConfig,
    /// Residual streams.
    pub residual: ResidualConfig,
    pub(crate) ngram: Option<NgramConfig>,
    /// The multi-token-prediction layers, if the model has any.
    pub prediction: Option<PredictionConfig>,
}

impl Qwen4TextConfig {
    /// Rows of the embedding and output head. The n-gram hash also relies on this bound.
    ///
    /// ```compile_fail,E0616
    /// pub fn invalidate(text: &mut lattice_model_qwen4::Qwen4TextConfig) {
    ///     text.vocab_size = 0;
    /// }
    /// ```
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// The validated n-gram geometry, if the model has a table.
    ///
    /// ```compile_fail,E0616
    /// pub fn invalidate(text: &mut lattice_model_qwen4::Qwen4TextConfig) {
    ///     if let Some(table) = &mut text.ngram {
    ///         table.rows_multiple = 0;
    ///     }
    /// }
    /// ```
    pub fn ngram(&self) -> Option<&NgramConfig> {
        self.ngram.as_ref()
    }

    /// Width of all residual streams together.
    pub fn residual_width(&self) -> usize {
        self.residual.streams * self.hidden_size
    }
}

/// The vision tower.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4VisionConfig {
    /// Transformer blocks.
    pub depth: usize,
    /// Hidden width.
    pub hidden_size: usize,
    /// Intermediate width of the feed-forward block.
    pub intermediate_size: usize,
    /// Attention heads; divides `hidden_size`.
    pub num_heads: usize,
    /// Channels of the input image.
    pub in_channels: usize,
    /// Side of one patch in pixels.
    pub patch_size: usize,
    /// Frames in one patch.
    pub temporal_patch_size: usize,
    /// Side of the square of patches merged into one text token.
    pub spatial_merge_size: usize,
    /// Rows of the learned position embedding.
    pub num_positions: usize,
    /// Placeholder token of an image patch.
    pub image_token_id: u32,
    /// Placeholder token of a video patch.
    pub video_token_id: u32,
    /// Token before the placeholders.
    pub start_token_id: u32,
    /// Token after the placeholders.
    pub end_token_id: u32,
}

/// Validated configuration of a Qwen4 mixture-of-experts checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Config {
    /// The text decoder.
    pub text: Qwen4TextConfig,
    /// The vision tower, if the checkpoint has one.
    pub vision: Option<Qwen4VisionConfig>,
}

impl Qwen4Config {
    /// Read and validate `config.json` in a checkpoint directory.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or [`Self::from_json`] refuses it.
    pub fn from_dir(dir: &Path) -> Result<Self, InferenceError> {
        let text = read_config_json_bounded(&dir.join("config.json"), "Qwen4 config")?;
        Self::from_json(&text)
    }

    /// Parse and validate the text of a `config.json`.
    ///
    /// # Errors
    ///
    /// Returns an error naming the field if the text is not a config this crate describes.
    pub fn from_json(text: &str) -> Result<Self, InferenceError> {
        if text.len() as u64 > MAX_CONFIG_JSON_BYTES {
            return Err(error("config is too large"));
        }
        serde_json::from_str::<RawRoot>(text)
            .map_err(error)?
            .validate()
    }
}

fn error(message: impl std::fmt::Display) -> InferenceError {
    InferenceError::Inference(format!("Qwen4 config: {message}"))
}

fn require(holds: bool, message: &str) -> Result<(), InferenceError> {
    if holds { Ok(()) } else { Err(error(message)) }
}

fn bounded(name: &str, value: usize, max: usize) -> Result<usize, InferenceError> {
    if (1..=max).contains(&value) {
        return Ok(value);
    }
    Err(error(format!("{name} is {value}, outside 1..={max}")))
}

fn dim(name: &str, value: usize) -> Result<usize, InferenceError> {
    bounded(name, value, MAX_DIM)
}

fn check_width(name: &str, factors: &[usize]) -> Result<(), InferenceError> {
    let product = factors
        .iter()
        .try_fold(1usize, |product, &factor| product.checked_mul(factor));
    require(
        product.is_some_and(|product| product <= MAX_WIDTH),
        &format!("{name} is wider than {MAX_WIDTH}"),
    )
}

fn check_divides(name: &str, divisor: usize, of: &str, value: usize) -> Result<(), InferenceError> {
    require(
        value.is_multiple_of(divisor),
        &format!("{name} {divisor} does not divide {of} {value}"),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRoot {
    architectures: Vec<String>,
    model_type: String,
    text_config: RawText,
    vision_config: Option<RawVision>,
    image_token_id: u32,
    video_token_id: u32,
    vision_start_token_id: u32,
    vision_end_token_id: u32,
    tie_word_embeddings: Option<bool>,
    language_model_only: Option<bool>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawTokens {
    One(u32),
    Many(Vec<u32>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawText {
    model_type: String,
    hidden_size: usize,
    num_hidden_layers: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f64,
    eos_token_id: RawTokens,
    layer_types: Vec<MixerKind>,
    hidden_act: String,
    attention_bias: bool,
    tie_word_embeddings: bool,

    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    indexer_n_heads: usize,
    indexer_kv_heads: usize,
    indexer_head_dim: usize,
    indexer_budget: usize,
    indexer_compress_ratio: usize,
    rope_parameters: RawRope,
    partial_rotary_factor: Option<f64>,

    linear_conv_kernel_dim: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    output_gate_type: Option<OutputGate>,

    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    norm_topk_prob: Option<bool>,

    hc_count: usize,
    hc_lowrank: usize,

    #[serde(default)]
    ple_layer_ids: Vec<usize>,
    ple_embed_dim: usize,
    ple_conv_kernel_size: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_vocab_size_base: usize,
    make_ngram_vocab_size_divisible_by: usize,
    split_ngram_parts: usize,
    seed: Option<u64>,

    mtp: Option<RawPrediction>,
    mtp_num_hidden_layers: Option<usize>,
    mtp_use_dedicated_embeddings: Option<bool>,

    // Not kept: training settings, output switches, and facts the tensors or `layer_types` state.
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "dtype")]
    _dtype: Option<IgnoredAny>,
    #[serde(rename = "full_attention_interval")]
    _full_attention_interval: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "mamba_ssm_dtype")]
    _mamba_ssm_dtype: Option<IgnoredAny>,
    #[serde(rename = "output_router_logits")]
    _output_router_logits: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "router_aux_loss_coef")]
    _router_aux_loss_coef: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRope {
    rope_type: String,
    rope_theta: f64,
    partial_rotary_factor: f64,
    mrope_interleaved: bool,
    mrope_section: [usize; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPrediction {
    hybrid: bool,
    layer_types: Vec<MixerKind>,
    num_hidden_layers: usize,
    rope_theta: f64,
    mtp_use_hidden_state_from_layer: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawVision {
    model_type: String,
    depth: usize,
    hidden_size: usize,
    hidden_act: String,
    intermediate_size: usize,
    num_heads: usize,
    in_channels: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    num_position_embeddings: usize,
    out_hidden_size: usize,
    #[serde(default)]
    deepstack_visual_indexes: Vec<usize>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
}

impl RawRoot {
    fn validate(self) -> Result<Qwen4Config, InferenceError> {
        require(
            self.model_type == "qwen4_moe"
                && self.architectures.as_slice() == ["Qwen4MoeForConditionalGeneration"],
            "unexpected model_type or architectures",
        )?;
        require(
            self.tie_word_embeddings != Some(true),
            "tie_word_embeddings must be false",
        )?;
        require(
            self.language_model_only != Some(true),
            "language_model_only must be false",
        )?;
        let text = self.text_config.validate()?;
        let tokens = [
            ("image_token_id", self.image_token_id),
            ("video_token_id", self.video_token_id),
            ("vision_start_token_id", self.vision_start_token_id),
            ("vision_end_token_id", self.vision_end_token_id),
        ];
        for (name, token) in tokens {
            check_token(name, token, text.vocab_size)?;
        }
        let vision = self
            .vision_config
            .map(|vision| vision.validate(tokens.map(|(_, token)| token), text.hidden_size))
            .transpose()?;
        Ok(Qwen4Config { text, vision })
    }
}

fn check_token(name: &str, token: u32, vocab_size: usize) -> Result<(), InferenceError> {
    require(
        (token as usize) < vocab_size,
        &format!("{name} {token} is outside the vocabulary of {vocab_size}"),
    )
}

impl RawText {
    fn validate(self) -> Result<Qwen4TextConfig, InferenceError> {
        require(
            self.model_type == "qwen4_moe_text",
            "unexpected text_config.model_type",
        )?;
        require(self.hidden_act == "silu", "hidden_act must be silu")?;
        require(!self.attention_bias, "attention_bias must be false")?;
        require(
            !self.tie_word_embeddings,
            "text_config.tie_word_embeddings must be false",
        )?;
        require(
            self.norm_topk_prob != Some(false),
            "norm_topk_prob must be true",
        )?;
        require(
            self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0,
            "rms_norm_eps must be positive",
        )?;
        let hidden_size = dim("hidden_size", self.hidden_size)?;
        let vocab_size = bounded("vocab_size", self.vocab_size, MAX_WIDTH)?;
        bounded("num_hidden_layers", self.num_hidden_layers, MAX_LAYERS)?;
        require(
            self.layer_types.len() == self.num_hidden_layers,
            "layer_types does not name num_hidden_layers layers",
        )?;
        let residual = ResidualConfig {
            streams: bounded("hc_count", self.hc_count, MAX_DIM)?,
            rank: dim("hc_lowrank", self.hc_lowrank)?,
        };
        require(residual.streams > 1, "hc_count must be at least 2")?;
        check_width("the residual state", &[residual.streams, hidden_size])?;
        let eos_token_ids = match &self.eos_token_id {
            RawTokens::One(token) => vec![*token],
            RawTokens::Many(tokens) => tokens.clone(),
        };
        require(!eos_token_ids.is_empty(), "eos_token_id is empty")?;
        for &token in &eos_token_ids {
            check_token("eos_token_id", token, vocab_size)?;
        }
        let linear_attention = self.linear_attention()?;
        let sparse_attention = self.sparse_attention()?;
        Ok(Qwen4TextConfig {
            rope: self.rope(&sparse_attention)?,
            moe: self.moe()?,
            ngram: self.ngram(vocab_size)?,
            prediction: self.prediction()?,
            max_position_embeddings: bounded(
                "max_position_embeddings",
                self.max_position_embeddings,
                MAX_WIDTH,
            )?,
            rms_norm_eps: self.rms_norm_eps,
            layers: self.layer_types,
            hidden_size,
            vocab_size,
            eos_token_ids,
            linear_attention,
            sparse_attention,
            residual,
        })
    }

    fn linear_attention(&self) -> Result<LinearAttentionConfig, InferenceError> {
        let linear = LinearAttentionConfig {
            conv_kernel: dim("linear_conv_kernel_dim", self.linear_conv_kernel_dim)?,
            key_head_dim: dim("linear_key_head_dim", self.linear_key_head_dim)?,
            value_head_dim: dim("linear_value_head_dim", self.linear_value_head_dim)?,
            num_key_heads: dim("linear_num_key_heads", self.linear_num_key_heads)?,
            num_value_heads: dim("linear_num_value_heads", self.linear_num_value_heads)?,
            // The output gate falls back to the hidden activation, which is required to be silu.
            output_gate: self.output_gate_type.unwrap_or(OutputGate::Silu),
        };
        check_divides(
            "linear_num_key_heads",
            linear.num_key_heads,
            "linear_num_value_heads",
            linear.num_value_heads,
        )?;
        check_width(
            "linear attention keys",
            &[2, linear.num_key_heads, linear.key_head_dim],
        )?;
        check_width(
            "linear attention values",
            &[linear.num_value_heads, linear.value_head_dim],
        )?;
        Ok(linear)
    }

    fn sparse_attention(&self) -> Result<SparseAttentionConfig, InferenceError> {
        require(self.indexer_kv_heads == 1, "indexer_kv_heads must be 1")?;
        let sparse = SparseAttentionConfig {
            num_heads: dim("num_attention_heads", self.num_attention_heads)?,
            num_kv_heads: dim("num_key_value_heads", self.num_key_value_heads)?,
            head_dim: dim("head_dim", self.head_dim)?,
            index_query_heads: dim("indexer_n_heads", self.indexer_n_heads)?,
            index_head_dim: dim("indexer_head_dim", self.indexer_head_dim)?,
            group_size: dim("indexer_compress_ratio", self.indexer_compress_ratio)?,
            token_budget: dim("indexer_budget", self.indexer_budget)?,
        };
        check_divides(
            "num_key_value_heads",
            sparse.num_kv_heads,
            "num_attention_heads",
            sparse.num_heads,
        )?;
        check_divides(
            "indexer_compress_ratio",
            sparse.group_size,
            "indexer_budget",
            sparse.token_budget,
        )?;
        check_width("attention queries", &[2, sparse.num_heads, sparse.head_dim])?;
        check_width(
            "index queries and keys",
            &[sparse.index_query_heads + 1, sparse.index_head_dim],
        )?;
        Ok(sparse)
    }

    fn rope(&self, sparse: &SparseAttentionConfig) -> Result<RopeConfig, InferenceError> {
        let rope = &self.rope_parameters;
        require(rope.rope_type == "default", "rope_type must be default")?;
        require(rope.mrope_interleaved, "mrope_interleaved must be true")?;
        require(
            rope.rope_theta.is_finite() && rope.rope_theta > 1.0,
            "rope_theta must be above 1",
        )?;
        let factor = rope.partial_rotary_factor;
        require(
            self.partial_rotary_factor
                .is_none_or(|outer| outer == factor),
            "the two partial_rotary_factor values differ",
        )?;
        require(
            factor > 0.0 && factor <= 1.0,
            "partial_rotary_factor must be in (0, 1]",
        )?;
        let rotary = sparse.head_dim as f64 * factor;
        let rotary_dim = rotary as usize;
        let sections = rope.mrope_section;
        let frequencies = sections
            .iter()
            .try_fold(0usize, |sum, &section| sum.checked_add(section));
        require(
            rotary_dim as f64 == rotary
                && rotary_dim.is_multiple_of(2)
                && frequencies == Some(rotary_dim / 2),
            "mrope_section does not cover half of the rotary dimensions",
        )?;
        require(
            rotary_dim <= sparse.index_head_dim,
            "the rotary dimensions do not fit indexer_head_dim",
        )?;
        Ok(RopeConfig {
            theta: rope.rope_theta,
            rotary_dim,
            sections,
        })
    }

    fn moe(&self) -> Result<MoeConfig, InferenceError> {
        let num_experts = dim("num_experts", self.num_experts)?;
        Ok(MoeConfig {
            num_experts,
            experts_per_token: bounded(
                "num_experts_per_tok",
                self.num_experts_per_tok,
                num_experts,
            )?,
            expert_width: dim("moe_intermediate_size", self.moe_intermediate_size)?,
            shared_width: dim(
                "shared_expert_intermediate_size",
                self.shared_expert_intermediate_size,
            )?,
        })
    }

    fn ngram(&self, vocab_size: usize) -> Result<Option<NgramConfig>, InferenceError> {
        let layer = match self.ple_layer_ids.as_slice() {
            [] => return Ok(None),
            [layer] => bounded("ple_layer_ids", *layer, self.num_hidden_layers)? - 1,
            _ => return Err(error("ple_layer_ids names more than one layer")),
        };
        require(
            self.layer_types[layer] == MixerKind::LinearAttention,
            "ple_layer_ids names a layer that is not linear attention",
        )?;
        bounded("ngram_size", self.ngram_size, MAX_NGRAM_HEADS)?;
        bounded("heads_per_ngram", self.heads_per_ngram, MAX_NGRAM_HEADS)?;
        let ngram = NgramConfig {
            layer,
            embed_dim: dim("ple_embed_dim", self.ple_embed_dim)?,
            conv_kernel: dim("ple_conv_kernel_size", self.ple_conv_kernel_size)?,
            max_ngram: self.ngram_size,
            heads_per_ngram: self.heads_per_ngram,
            rows_base: bounded(
                "ngram_vocab_size_base",
                self.ngram_vocab_size_base,
                MAX_NGRAM_ROWS_BASE,
            )?,
            rows_multiple: dim(
                "make_ngram_vocab_size_divisible_by",
                self.make_ngram_vocab_size_divisible_by,
            )?,
            shards: bounded(
                "split_ngram_parts",
                self.split_ngram_parts,
                MAX_NGRAM_SHARDS,
            )?,
            seed: self.seed.unwrap_or(DEFAULT_NGRAM_SEED),
        };
        let heads = bounded("the n-gram head count", ngram.num_heads(), MAX_NGRAM_HEADS)?;
        check_divides(
            "the n-gram head count",
            heads,
            "ple_embed_dim",
            ngram.embed_dim,
        )?;
        let rows = NgramTable::new(&ngram, vocab_size).table_rows;
        check_divides(
            "split_ngram_parts",
            ngram.shards,
            "the n-gram table rows",
            rows as usize,
        )?;
        Ok(Some(ngram))
    }

    fn prediction(&self) -> Result<Option<PredictionConfig>, InferenceError> {
        let declared = self.mtp_num_hidden_layers.unwrap_or(0);
        let Some(mtp) = &self.mtp else {
            require(declared == 0, "mtp_num_hidden_layers is set without mtp")?;
            return Ok(None);
        };
        bounded("mtp.num_hidden_layers", mtp.num_hidden_layers, MAX_LAYERS)?;
        require(
            declared == mtp.num_hidden_layers && mtp.layer_types.len() == declared,
            "mtp_num_hidden_layers, mtp.num_hidden_layers and mtp.layer_types disagree",
        )?;
        require(mtp.hybrid, "mtp.hybrid must be true")?;
        require(
            self.mtp_use_dedicated_embeddings != Some(true),
            "mtp_use_dedicated_embeddings must be false",
        )?;
        require(
            mtp.mtp_use_hidden_state_from_layer.is_none(),
            "mtp_use_hidden_state_from_layer must be null",
        )?;
        require(
            mtp.rope_theta == self.rope_parameters.rope_theta,
            "mtp.rope_theta differs from rope_theta",
        )?;
        Ok(Some(PredictionConfig {
            layers: mtp.layer_types.clone(),
        }))
    }
}

impl RawVision {
    fn validate(
        self,
        [image, video, start, end]: [u32; 4],
        text_width: usize,
    ) -> Result<Qwen4VisionConfig, InferenceError> {
        require(
            self.model_type == "qwen4_moe_vision",
            "unexpected vision_config.model_type",
        )?;
        require(
            self.hidden_act == "gelu_pytorch_tanh",
            "vision_config.hidden_act must be gelu_pytorch_tanh",
        )?;
        require(
            self.deepstack_visual_indexes.is_empty(),
            "deepstack_visual_indexes must be empty",
        )?;
        require(
            self.out_hidden_size == text_width,
            "vision_config.out_hidden_size does not match hidden_size",
        )?;
        let vision = Qwen4VisionConfig {
            depth: bounded("vision_config.depth", self.depth, MAX_LAYERS)?,
            hidden_size: dim("vision_config.hidden_size", self.hidden_size)?,
            intermediate_size: dim("vision_config.intermediate_size", self.intermediate_size)?,
            num_heads: dim("vision_config.num_heads", self.num_heads)?,
            in_channels: dim("vision_config.in_channels", self.in_channels)?,
            patch_size: dim("vision_config.patch_size", self.patch_size)?,
            temporal_patch_size: dim(
                "vision_config.temporal_patch_size",
                self.temporal_patch_size,
            )?,
            spatial_merge_size: dim("vision_config.spatial_merge_size", self.spatial_merge_size)?,
            num_positions: dim(
                "vision_config.num_position_embeddings",
                self.num_position_embeddings,
            )?,
            image_token_id: image,
            video_token_id: video,
            start_token_id: start,
            end_token_id: end,
        };
        check_divides(
            "vision_config.num_heads",
            vision.num_heads,
            "vision_config.hidden_size",
            vision.hidden_size,
        )?;
        let merge = vision.spatial_merge_size;
        check_width("merged vision patches", &[vision.hidden_size, merge, merge])?;
        check_width("vision queries, keys and values", &[3, vision.hidden_size])?;
        Ok(vision)
    }
}
