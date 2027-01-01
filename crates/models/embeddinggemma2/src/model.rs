//! EmbeddingGemma 2 text encoder, CPU path.
//!
//! A 24-layer bidirectional encoder in the Gemma family. Compared with the
//! Gemma 4 text decoder it reuses the per-layer input gate, unscaled value
//! norm, `layer_scalar`, attention scaling of 1.0 and mixed head widths. What
//! differs is the attention mask (bidirectional on every layer, with a
//! two-sided window on sliding layers), a projection-only per-layer signal,
//! a per-token `hidden -> embedding_dim` projection, mean pooling over every
//! token (the task prefix included) and L2 normalization.
//!
//! `lattice-encoder-embeddinggemma2` runs the layers: bf16 weights, f32
//! activations. f16 activations are not supported: the model card reports that
//! they overflow. This module gives it the word rows, puts image rows between
//! them, and pools and normalizes what comes out.
//!
//! Text calls load only the text tower. Vision weights have a separate deferred
//! loader; audio tensors are never read.

use crate::checkpoint::Checkpoint;
use crate::config::{EmbeddingGemma2Config, ImagePartsConfig, image_parts_config};
use crate::image::{EmbeddingGemma2Rgb8Image, PreparedImage, prepare_image};
use crate::metal::{MetalEmbeddingGemma2State, VisionTimings};
use crate::vision::{LazyVision, SuccessCache, VisionStages, VisionWeights};
use crate::words::WordTable;
use lattice_arch::encoder::Normalization;
use lattice_arch::multimodal::placeholder_scatter::scatter_rows;
use lattice_compute::forward::cpu::{matmul_bt, matmul_into};
use lattice_inference_core::InferenceError;
use lattice_inference_core::pool::prelude::*;
use lattice_tokenizer::common::{EmbeddingTokenCounts, Tokenizer};
use lattice_tokenizer::gemma_bpe::GemmaBpeTokenizer;
use lattice_weights::bounded_config::read_config_json_bounded;
use lattice_weights::f32_weights::SafetensorsFile;
use std::path::Path;
use std::sync::Arc;
use text::TextPass;

mod text;

/// Default token limit applied by [`EmbeddingGemma2Model::tokenize`]. Longer text is truncated,
/// never rejected. See [`EmbeddingGemma2Model::with_max_tokens`] to change or remove it.
pub const EMBEDDINGGEMMA2_DEFAULT_MAX_TOKENS: usize = 8192;

/// Query rows processed per attention tile.
const ATTN_QUERY_TILE: usize = 128;

// ---------------------------------------------------------------------------
// Task prompts
// ---------------------------------------------------------------------------

/// The instruction prefixes the model was trained with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EmbeddingGemma2Task {
    /// A search query.
    Query,
    /// A document with no title. Use [`format_titled_document`] when a title is known.
    Document,
    /// A natural-language query against code.
    CodeRetrieval,
    /// Sentence similarity and paraphrase detection.
    SentenceSimilarity,
    /// Classification features.
    Classification,
    /// Clustering features.
    Clustering,
    /// A question to be answered from documents.
    QuestionAnswering,
    /// A claim to be checked against documents.
    FactChecking,
}

impl EmbeddingGemma2Task {
    /// The prefix this task prepends to the text.
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Query => "task: search result | query: ",
            Self::Document => "title: none | text: ",
            Self::CodeRetrieval => "task: code retrieval | query: ",
            Self::SentenceSimilarity => "task: sentence similarity | query: ",
            Self::Classification => "task: classification | query: ",
            Self::Clustering => "task: clustering | query: ",
            Self::QuestionAnswering => "task: question answering | query: ",
            Self::FactChecking => "task: fact checking | query: ",
        }
    }

    /// `text` with this task's prefix prepended.
    pub fn format(self, text: &str) -> String {
        format!("{}{text}", self.prefix())
    }
}

/// A document with a title, in the form the model was trained on.
pub fn format_titled_document(title: &str, content: &str) -> String {
    format!("title: {title} | text: {content}")
}

// ---------------------------------------------------------------------------
// Tokenization
// ---------------------------------------------------------------------------

struct TextTokenizer {
    inner: GemmaBpeTokenizer,
    bos: u32,
    eos: u32,
}

impl TextTokenizer {
    fn from_tokenizer_json_str(text: &str, bos: u32, eos: u32) -> Result<Self, InferenceError> {
        // The sequence limit is applied in `tokenize`, where the two wrapping tokens are counted.
        let inner = GemmaBpeTokenizer::from_tokenizer_json_str(text)?.with_max_seq_len(usize::MAX);
        Ok(Self { inner, bos, eos })
    }

    /// `[bos] text [eos]`. With `max_tokens = Some(n)` the text is cut so that the whole sequence
    /// is at most `n` tokens, keeping both wrapping tokens.
    fn tokenize(&self, text: &str, max_tokens: Option<usize>) -> Vec<u32> {
        self.tokenize_counted(text, max_tokens).0
    }

    /// As [`TextTokenizer::tokenize`], also returning the length the sequence had before
    /// `max_tokens` was applied. This is the one tokenization body.
    fn tokenize_counted(&self, text: &str, max_tokens: Option<usize>) -> (Vec<u32>, usize) {
        let encoded = self.inner.tokenize_batch(&[text]).pop();
        let (ids, len) = match &encoded {
            Some(e) => (e.input_ids.as_slice(), e.real_length),
            None => (&[][..], 0),
        };
        let keep = max_tokens.map_or(len, |n| len.min(n.saturating_sub(2)));
        (self.wrap(&ids[..keep]), len + 2)
    }

    fn wrap(&self, body: &[u32]) -> Vec<u32> {
        let mut ids = Vec::with_capacity(body.len() + 2);
        ids.push(self.bos);
        ids.extend_from_slice(body);
        ids.push(self.eos);
        ids
    }
}

// ---------------------------------------------------------------------------
// Image parts
// ---------------------------------------------------------------------------

fn image_error(message: impl Into<String>) -> InferenceError {
    InferenceError::InvalidInput(format!("EmbeddingGemma 2 image: {}", message.into()))
}

fn no_image_layout() -> InferenceError {
    InferenceError::UnsupportedModel(
        "this EmbeddingGemma 2 checkpoint declares no image token layout".to_string(),
    )
}

/// One ordered entry of a multimodal [`EmbeddingGemma2Model::encode_parts_at_widths`] input:
/// either text or a decoded RGB8 image.
#[derive(Clone, Debug)]
pub enum EmbeddingGemma2Part {
    /// Literal text, tokenized with the model's beginning and end tokens.
    Text(String),
    /// A decoded RGB8 image.
    Image(EmbeddingGemma2Rgb8Image),
}

/// Counts reported alongside a multimodal embedding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EmbeddingGemma2PartCounts {
    /// Length of the combined token sequence.
    pub sequence_length: usize,
    /// Number of valid image patches across every image part.
    pub valid_patches: usize,
    /// Number of image soft rows across every image part.
    pub image_rows: usize,
}

/// Result of [`EmbeddingGemma2Model::encode_parts_at_widths`].
#[derive(Clone, Debug)]
pub struct EmbeddingGemma2PartsEncoding {
    /// One embedding per requested width, L2-normalized, in the requested order.
    pub embeddings: Vec<Vec<f32>>,
    /// The combined token ids actually run through the text encoder.
    pub input_ids: Vec<u32>,
    /// Layout counts for the combined sequence.
    pub counts: EmbeddingGemma2PartCounts,
    /// Image soft rows after the bridge, row-major `[image_rows, text_hidden]`.
    pub image_rows: Vec<f32>,
    /// Per-image stage tensors, in part order.
    pub image_stages: Vec<EmbeddingGemma2ImageStages>,
    /// Tokens by the native embedding width after the final norm and projection, before
    /// pooling, row-major `[sequence_length, embedding_dim]`.
    pub token_states: Vec<f32>,
    /// Mean over every valid row, before the per-width normalization.
    pub pre_normalization: Vec<f32>,
}

/// Stage tensors of one image part, at the boundaries a reference capture uses.
///
/// Widths come from the checkpoint's vision config; the values are the valid rows only,
/// so a comparison against a padded reference capture takes its valid prefix.
#[derive(Clone, Debug)]
pub struct EmbeddingGemma2ImageStages {
    /// Patch embedding: the centered, projected patches plus learned positions.
    pub patch: Vec<f32>,
    /// Tower state after encoder layers 0, 8 and 15.
    pub layer_0: Vec<f32>,
    /// See [`EmbeddingGemma2ImageStages::layer_0`].
    pub layer_8: Vec<f32>,
    /// See [`EmbeddingGemma2ImageStages::layer_0`].
    pub layer_15: Vec<f32>,
    /// Tower state after the last encoder layer.
    pub encoder: Vec<f32>,
    /// Coordinate pooling values, scaled by `sqrt(vision hidden)`.
    pub pooler_values: Vec<f32>,
    /// One flag per pooled cell; every entry is `true` because only valid patches exist.
    pub pooler_occupancy: Vec<bool>,
    /// The tower output after stripping, equal to [`EmbeddingGemma2ImageStages::pooler_values`].
    pub valid: Vec<f32>,
    /// Bridge output, row-major `[soft_rows, text_hidden]`.
    pub projected: Vec<f32>,
    /// Layer-0 queries after the Q norm, before RoPE, row-major `[valid_patches, heads, head]`.
    pub layer_0_q_normed: Vec<f32>,
    /// Layer-0 keys after the K norm, before RoPE.
    pub layer_0_k_normed: Vec<f32>,
    /// Layer-0 queries after RoPE.
    pub layer_0_q_rotated: Vec<f32>,
    /// Layer-0 keys after RoPE.
    pub layer_0_k_rotated: Vec<f32>,
    /// Valid patch count for this image.
    pub valid_patches: usize,
    /// Soft rows for this image.
    pub soft_rows: usize,
    /// Tower hidden width.
    pub hidden_size: usize,
    /// Bridge output width (the text tower's hidden width).
    pub text_hidden: usize,
    /// Vision attention head count.
    pub heads: usize,
    /// Vision attention head width.
    pub head_dim: usize,
}

impl EmbeddingGemma2ImageStages {
    fn from_parts(valid_patches: usize, soft_rows: usize, stages: VisionStages) -> Self {
        Self {
            patch: stages.patch,
            layer_0: stages.layer_0,
            layer_8: stages.layer_8,
            layer_15: stages.layer_15,
            encoder: stages.encoder,
            pooler_values: stages.pooler_values,
            pooler_occupancy: stages.pooler_occupancy,
            valid: stages.valid,
            projected: stages.projected,
            layer_0_q_normed: stages.layer_0_q_normed,
            layer_0_k_normed: stages.layer_0_k_normed,
            layer_0_q_rotated: stages.layer_0_q_rotated,
            layer_0_k_rotated: stages.layer_0_k_rotated,
            valid_patches,
            soft_rows,
            hidden_size: stages.hidden_size,
            text_hidden: stages.text_hidden,
            heads: stages.heads,
            head_dim: stages.head_dim,
        }
    }
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

/// `[seq, heads, head_dim]` to `[heads, seq, head_dim]`.
fn to_head_major(x: &[f32], seq: usize, heads: usize, head_dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for t in 0..seq {
        for h in 0..heads {
            let src = (t * heads + h) * head_dim;
            let dst = (h * seq + t) * head_dim;
            out[dst..dst + head_dim].copy_from_slice(&x[src..src + head_dim]);
        }
    }
    out
}

fn softmax_in_place(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in row.iter_mut() {
        *v *= inv;
    }
}

/// Bidirectional attention of the vision tower with scaling 1.0 over `[seq, heads, head_dim]` queries and
/// `[seq, kv_heads, head_dim]` keys and values, returning `[seq, heads, head_dim]`.
///
/// With `window = Some(w)` a query at position `i` attends to the keys `j` with
/// `|i - j| <= w`; with `None` it attends to every key. Query heads share key/value heads
/// in contiguous groups (`kv = head / (heads / kv_heads)`).
pub(crate) fn bidirectional_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
) -> Vec<f32> {
    let n_rep = heads / kv_heads;
    let qh = to_head_major(q, seq, heads, head_dim);
    let kh = to_head_major(k, seq, kv_heads, head_dim);
    let vh = to_head_major(v, seq, kv_heads, head_dim);
    let mut out = vec![0f32; seq * heads * head_dim];

    let tile = ATTN_QUERY_TILE.min(seq);
    let max_keys = window.map_or(seq, |w| (tile + 2 * w).min(seq));
    let mut scores = vec![0f32; tile * max_keys];
    let mut ctx = vec![0f32; tile * head_dim];
    for h in 0..heads {
        let kv = h / n_rep;
        let qs = &qh[h * seq * head_dim..(h + 1) * seq * head_dim];
        let ks = &kh[kv * seq * head_dim..(kv + 1) * seq * head_dim];
        let vs = &vh[kv * seq * head_dim..(kv + 1) * seq * head_dim];
        let mut q0 = 0;
        while q0 < seq {
            let q1 = (q0 + tile).min(seq);
            let rows = q1 - q0;
            let (lo, hi) = match window {
                None => (0, seq),
                Some(w) => (q0.saturating_sub(w), (q1 + w).min(seq)),
            };
            let keys = hi - lo;
            matmul_bt(
                &qs[q0 * head_dim..q1 * head_dim],
                &ks[lo * head_dim..hi * head_dim],
                &mut scores[..rows * keys],
                rows,
                head_dim,
                keys,
            );
            for r in 0..rows {
                let qi = q0 + r;
                let (a, b) = match window {
                    None => (0, keys),
                    Some(w) => (qi.saturating_sub(w) - lo, (qi + w + 1).min(seq) - lo),
                };
                let row = &mut scores[r * keys..(r + 1) * keys];
                softmax_in_place(&mut row[a..b]);
                row[..a].fill(0.0);
                row[b..].fill(0.0);
            }
            matmul_into(
                &scores[..rows * keys],
                &vs[lo * head_dim..hi * head_dim],
                &mut ctx[..rows * head_dim],
                rows,
                keys,
                head_dim,
            );
            for r in 0..rows {
                let dst = ((q0 + r) * heads + h) * head_dim;
                out[dst..dst + head_dim].copy_from_slice(&ctx[r * head_dim..(r + 1) * head_dim]);
            }
            q0 = q1;
        }
    }
    out
}

/// Tower stages for one image part, on the backend `state` names.
///
/// With `state` present the host hands the patch rows to the Metal tower and folds the pass's
/// per-segment times into `timings`; with `state` absent the whole encoding stays on the host.
/// Host runs are never mixed into a Metal pass and a device failure is never replayed on the
/// host.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn vision_part_stages(
    state: Option<&mut MetalEmbeddingGemma2State>,
    weights: &VisionWeights,
    prepared: &PreparedImage,
    should_cancel: &mut dyn FnMut() -> bool,
    timings: &mut VisionTimings,
) -> Result<VisionStages, InferenceError> {
    match state {
        Some(metal) => {
            let (stages, part_timings) = metal.vision_forward(weights, prepared, should_cancel)?;
            timings.add(&part_timings);
            Ok(stages)
        }
        None => Ok(weights.encode(prepared, should_cancel)?.stages),
    }
}

/// Host-only counterpart of [`vision_part_stages`].
///
/// A request that names a Metal state on a build without the `metal-gpu` feature is refused
/// rather than silently answered from the host.
#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
fn vision_part_stages(
    state: Option<&mut MetalEmbeddingGemma2State>,
    weights: &VisionWeights,
    prepared: &PreparedImage,
    should_cancel: &mut dyn FnMut() -> bool,
    _timings: &mut VisionTimings,
) -> Result<VisionStages, InferenceError> {
    if state.is_some() {
        return Err(InferenceError::Inference(
            "EmbeddingGemma 2 Metal forward requires macOS and the metal-gpu feature".to_string(),
        ));
    }
    Ok(weights.encode(prepared, should_cancel)?.stages)
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

/// Consumed inputs from a successful EmbeddingGemma 2 directory load.
///
/// The weight report hashes the complete safetensors backing used by the text
/// loader. It is not a guarantee against concurrent external file mutation.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EmbeddingGemma2LoadReport {
    config: lattice_weights::consumed::ConsumedBytes,
    tokenizer: lattice_weights::consumed::ConsumedBytes,
    weights: lattice_weights::consumed::ConsumedSafetensors,
}

impl EmbeddingGemma2LoadReport {
    /// Exact consumed config bytes, represented by size and SHA-256.
    pub fn config(&self) -> &lattice_weights::consumed::ConsumedBytes {
        &self.config
    }

    /// Exact consumed tokenizer bytes, represented by size and SHA-256.
    pub fn tokenizer(&self) -> &lattice_weights::consumed::ConsumedBytes {
        &self.tokenizer
    }

    /// Header and complete-file evidence from the weight backing.
    pub fn weights(&self) -> &lattice_weights::consumed::ConsumedSafetensors {
        &self.weights
    }
}

/// The EmbeddingGemma 2 encoder.
pub struct EmbeddingGemma2Model {
    cfg: EmbeddingGemma2Config,
    checkpoint: Arc<Checkpoint>,
    /// The token table. Only the gathered rows are widened to f32.
    words: WordTable,
    text: SuccessCache<TextPass>,
    tokenizer: Option<TextTokenizer>,
    max_tokens: Option<usize>,
    vision: LazyVision,
    image_parts: Option<ImagePartsConfig>,
    load_report: Option<EmbeddingGemma2LoadReport>,
    normalization: Normalization,
}

impl EmbeddingGemma2Model {
    /// Selects ordered binary64 normalization before wrapping the loaded model.
    pub fn with_ordered_l2(mut self) -> Self {
        self.normalization = Normalization::L2OrderedF64V1;
        self
    }

    /// Normalization used by this model and its embedding space identity.
    pub fn normalization(&self) -> Normalization {
        self.normalization
    }

    /// Loads `config.json`, `model.safetensors` and `tokenizer.json` from `dir`.
    ///
    /// Only text-tower tensors are read; vision and audio tensors in the same file are ignored.
    pub fn from_model_dir(dir: &Path) -> Result<Self, InferenceError> {
        Self::load_from_model_dir(dir, None)
    }

    /// Load the model and retain a Full report of its consumed input bytes.
    ///
    /// The observer records digest requests and can be called before a later
    /// load error. A report is retained only on a successful returned model.
    pub fn from_model_dir_with_full_report(
        dir: &Path,
        observe: &mut dyn FnMut(lattice_weights::consumed::DigestRequest),
    ) -> Result<Self, InferenceError> {
        Self::load_from_model_dir(dir, Some(observe))
    }

    /// Evidence from the successful reported load, if one was requested.
    pub fn load_report(&self) -> Option<&EmbeddingGemma2LoadReport> {
        self.load_report.as_ref()
    }

    fn load_from_model_dir(
        dir: &Path,
        mut observe: Option<&mut dyn FnMut(lattice_weights::consumed::DigestRequest)>,
    ) -> Result<Self, InferenceError> {
        let config_path = dir.join("config.json");
        if !config_path.exists() {
            return Err(InferenceError::ModelNotFound(format!(
                "missing config.json in {}",
                dir.display()
            )));
        }
        let config_json = read_config_json_bounded(&config_path, "config.json")?;
        let config_input = observe.as_mut().map(|observer| {
            lattice_weights::consumed::ConsumedBytes::capture(
                config_json.as_bytes(),
                "config.json",
                *observer,
            )
        });
        let cfg = EmbeddingGemma2Config::from_config_json_str(&config_json)?;
        let weights_path = dir.join("model.safetensors");
        if !weights_path.exists() {
            return Err(InferenceError::ModelNotFound(format!(
                "missing model.safetensors in {}",
                dir.display()
            )));
        }
        let tokenizer_path = dir.join("tokenizer.json");
        if !tokenizer_path.exists() {
            return Err(InferenceError::ModelNotFound(format!(
                "missing tokenizer.json in {}",
                dir.display()
            )));
        }
        let checkpoint = Arc::new(Checkpoint::open(&weights_path)?);
        let (mut file, weights_input) = if let Some(observer) = observe.as_mut() {
            let (file, report) =
                lattice_weights::__internal::safetensors_from_open_file_with_full_report(
                    checkpoint.file()?,
                    &weights_path,
                    "model.safetensors",
                    *observer,
                )?;
            (file, Some(report))
        } else {
            (checkpoint.parse()?, None)
        };
        let mut model = Self::from_checkpoint(cfg, checkpoint, &mut file)?;
        drop(file);
        let text = std::fs::read_to_string(&tokenizer_path).map_err(InferenceError::Io)?;
        let tokenizer_input = observe.as_mut().map(|observer| {
            lattice_weights::consumed::ConsumedBytes::capture(
                text.as_bytes(),
                "tokenizer.json",
                *observer,
            )
        });
        model.tokenizer = Some(TextTokenizer::from_tokenizer_json_str(
            &text,
            model.cfg.bos_token_id,
            model.cfg.eos_token_id,
        )?);
        model.image_parts = image_parts_config(&config_json, model.cfg.vocab_size);
        model.vision = LazyVision::from_checkpoint(
            config_json,
            model.checkpoint.file()?,
            weights_path,
            model.cfg.hidden_size,
        );
        model.load_report = match (config_input, tokenizer_input, weights_input) {
            (Some(config), Some(tokenizer), Some(weights)) => Some(EmbeddingGemma2LoadReport {
                config,
                tokenizer,
                weights,
            }),
            _ => None,
        };
        Ok(model)
    }

    /// A model over the text tower of `file`, which was read from `checkpoint`, without a
    /// tokenizer and without images.
    fn from_checkpoint(
        cfg: EmbeddingGemma2Config,
        checkpoint: Arc<Checkpoint>,
        file: &mut SafetensorsFile,
    ) -> Result<Self, InferenceError> {
        let model = Self {
            words: WordTable::new(file, &checkpoint, &cfg)?,
            cfg,
            checkpoint,
            text: SuccessCache::default(),
            tokenizer: None,
            max_tokens: Some(EMBEDDINGGEMMA2_DEFAULT_MAX_TOKENS),
            vision: LazyVision::unavailable(),
            image_parts: None,
            load_report: None,
            normalization: Normalization::L2,
        };
        // A build with Metal reads the layers for the CPU at the first call that runs there, so a
        // program that embeds on the GPU holds one copy of them.
        #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
        model.text_pass()?;
        Ok(model)
    }

    fn text_pass(&self) -> Result<Arc<TextPass>, InferenceError> {
        self.text.get_or_try_init(|| {
            let pass = TextPass::load(&mut self.checkpoint.parse()?, &self.cfg)?;
            self.checkpoint.unchanged()?;
            Ok(pass)
        })
    }

    #[allow(
        dead_code,
        reason = "the image forward path consumes this internal cache separately"
    )]
    pub(crate) fn vision_weights(&self) -> Result<Arc<VisionWeights>, InferenceError> {
        self.vision.get()
    }

    /// Sets the longest token sequence [`EmbeddingGemma2Model::tokenize`] produces, or removes the
    /// limit with `None`. The default is [`EMBEDDINGGEMMA2_DEFAULT_MAX_TOKENS`].
    ///
    /// The count includes the beginning and end tokens that wrap every input, so the limit must be
    /// at least 2. Text beyond it is dropped from the end; the end token is kept.
    pub fn with_max_tokens(mut self, max_tokens: Option<usize>) -> Result<Self, InferenceError> {
        if let Some(n) = max_tokens
            && n < 2
        {
            return Err(InferenceError::InvalidInput(format!(
                "max_tokens {n} leaves no room for the beginning and end tokens"
            )));
        }
        self.max_tokens = max_tokens;
        Ok(self)
    }

    /// The longest token sequence [`EmbeddingGemma2Model::tokenize`] produces, beginning and end
    /// tokens included, or `None` when no limit is set.
    pub fn max_tokens(&self) -> Option<usize> {
        self.max_tokens
    }

    /// The parsed configuration.
    pub fn config(&self) -> &EmbeddingGemma2Config {
        &self.cfg
    }

    /// Native embedding width (768 for the released checkpoint).
    pub fn dimensions(&self) -> usize {
        self.cfg.embedding_dim
    }

    /// Token ids for `text`: the beginning token, the text, then the end token.
    ///
    /// With the default limit of [`EMBEDDINGGEMMA2_DEFAULT_MAX_TOKENS`] (see
    /// [`EmbeddingGemma2Model::with_max_tokens`]) the result is at most that long: longer text is
    /// truncated from the end, never rejected, and both wrapping tokens are kept.
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>, InferenceError> {
        let tokenizer = self.tokenizer.as_ref().ok_or_else(|| {
            InferenceError::Tokenizer("this model was built without a tokenizer".to_string())
        })?;
        Ok(tokenizer.tokenize(text, self.max_tokens))
    }

    /// As [`EmbeddingGemma2Model::tokenize`], also reporting the sequence length before and
    /// after the limit. Both counts include the beginning and end tokens, and one tokenization
    /// yields the ids and both figures.
    pub fn tokenize_with_counts(
        &self,
        text: &str,
    ) -> Result<(Vec<u32>, EmbeddingTokenCounts), InferenceError> {
        let tokenizer = self.tokenizer.as_ref().ok_or_else(|| {
            InferenceError::Tokenizer("this model was built without a tokenizer".to_string())
        })?;
        let (ids, before_truncation) = tokenizer.tokenize_counted(text, self.max_tokens);
        let embedded = ids.len();
        Ok((
            ids,
            EmbeddingTokenCounts {
                before_truncation,
                embedded,
            },
        ))
    }

    /// Embedding of `text`, L2-normalized, truncated to `output_dim` leading dimensions when set
    /// and re-normalized.
    ///
    /// The text is used as given: apply [`EmbeddingGemma2Task::format`] or
    /// [`format_titled_document`] first when a prompt is wanted. Input beyond the token limit of
    /// [`EmbeddingGemma2Model::tokenize`] is truncated.
    pub fn encode(
        &self,
        text: &str,
        output_dim: Option<usize>,
    ) -> Result<Vec<f32>, InferenceError> {
        let ids = self.tokenize(text)?;
        self.encode_ids(&ids, output_dim)
    }

    /// Embedding of a token sequence, as [`EmbeddingGemma2Model::encode`].
    ///
    /// Mean pooling covers every token. The sequence is used as given and is not truncated; the
    /// token limit applies in [`EmbeddingGemma2Model::tokenize`].
    pub fn encode_ids(
        &self,
        ids: &[u32],
        output_dim: Option<usize>,
    ) -> Result<Vec<f32>, InferenceError> {
        let dim = output_dim.unwrap_or(self.cfg.embedding_dim);
        let mut out = self.encode_ids_at_widths(ids, &[dim])?;
        out.pop()
            .ok_or_else(|| InferenceError::Inference("encode produced no embedding".to_string()))
    }

    /// One embedding per entry of `widths`, from a single forward pass. Each is the leading
    /// `width` dimensions of the pooled vector, L2-normalized.
    pub fn encode_ids_at_widths(
        &self,
        ids: &[u32],
        widths: &[usize],
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        self.check_widths(widths)?;
        self.encode_rows(&self.scaled_embeddings(ids)?, widths, &mut || false)
    }

    /// One embedding per entry of `widths` of the input rows `rows`.
    fn encode_rows(
        &self,
        rows: &[f32],
        widths: &[usize],
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        let width = widths.iter().copied().max().unwrap_or(1);
        let sums = self.text_pass()?.sums(rows, width, should_cancel)?;
        self.finish(&sums, rows.len() / self.cfg.hidden_size, widths)
    }

    /// One embedding per token sequence at `width` leading dimensions, each with the bits of
    /// [`EmbeddingGemma2Model::encode_ids_at_widths`] with that single width. Every sequence runs
    /// on one thread, and several run at a time.
    pub fn encode_ids_batch(
        &self,
        batch: &[Vec<u32>],
        width: usize,
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        self.check_widths(&[width])?;
        batch
            .par_iter()
            .map(|ids| self.encode_ids(ids, Some(width)))
            .collect()
    }

    /// As [`EmbeddingGemma2Model::encode_ids_batch`], on the GPU through `state`, which must have
    /// been built from this model. Consecutive sequences are packed into shared forward passes of
    /// up to [`PACKED_FORWARD_MAX_TOKENS`] tokens, each one command buffer; a longer sequence runs
    /// alone. Positions restart and attention stays within each sequence. Mean pooling and
    /// normalization run on the host.
    pub fn encode_ids_batch_metal(
        &self,
        state: &mut MetalEmbeddingGemma2State,
        batch: &[Vec<u32>],
        width: usize,
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        self.check_widths(&[width])?;
        state.check_model(self)?;
        let mut out = Vec::with_capacity(batch.len());
        for range in packed_ranges(batch) {
            let pack = &batch[range];
            let segments: Vec<usize> = pack.iter().map(Vec::len).collect();
            let ids: Vec<u32> = pack.iter().flatten().copied().collect();
            let embeddings = self.scaled_embeddings(&ids)?;
            let states = state.forward_segments(&embeddings, &segments)?;
            self.pool_segments(&states, &segments, width, &mut out)?;
        }
        Ok(out)
    }

    /// Pools each packed sequence's rows of `states` (`[tokens, embedding_dim]`, sequences back
    /// to back with token counts `segments`) at `width` and appends the embeddings to `out`.
    fn pool_segments(
        &self,
        states: &[f32],
        segments: &[usize],
        width: usize,
        out: &mut Vec<Vec<f32>>,
    ) -> Result<(), InferenceError> {
        let dim = self.cfg.embedding_dim;
        let mut row = 0;
        for &len in segments {
            let rows = states.get(row * dim..(row + len) * dim).ok_or_else(|| {
                InferenceError::Inference(
                    "packed states are shorter than the packed rows".to_string(),
                )
            })?;
            let mut v = self.pool_widths(rows, len, &[width])?;
            out.push(v.pop().ok_or_else(|| {
                InferenceError::Inference("packed encode produced no embedding".to_string())
            })?);
            row += len;
        }
        Ok(())
    }

    /// Builds the combined token layout from the ordered parts.
    ///
    /// The tokenizer wraps each text part on its own (`beginning, text, end`), so the
    /// interior tokens are the body between the two wrapping tokens; the outer wrap comes
    /// from the sequence itself. An image part expands to begin-image, its soft-row count
    /// of image markers and end-image. Returns the ids and the marker-slot indices where
    /// the image rows land, in part order.
    fn assemble_ids(
        &self,
        parts: &[EmbeddingGemma2Part],
        soft_rows_per_part: &[usize],
    ) -> Result<(Vec<u32>, Vec<usize>), InferenceError> {
        if soft_rows_per_part.len() != parts.len() {
            return Err(image_error("soft-row counts must align with the parts"));
        }
        let tokenizer = self.tokenizer.as_ref().ok_or_else(|| {
            InferenceError::Tokenizer("this model was built without a tokenizer".to_string())
        })?;
        let has_image = parts
            .iter()
            .any(|part| matches!(part, EmbeddingGemma2Part::Image(_)));
        let images = match (has_image, self.image_parts) {
            (false, _) => None,
            (true, Some(layout)) => Some(layout),
            (true, None) => return Err(no_image_layout()),
        };
        let mut ids = Vec::new();
        ids.push(tokenizer.bos);
        let mut slots = Vec::new();
        let mut marker_total = 0usize;
        for (index, part) in parts.iter().enumerate() {
            match part {
                EmbeddingGemma2Part::Text(text) => {
                    let part_ids = tokenizer.tokenize(text, self.max_tokens);
                    if part_ids.len() < 2 {
                        return Err(image_error("a text part tokenized to fewer than two ids"));
                    }
                    ids.extend_from_slice(&part_ids[1..part_ids.len() - 1]);
                }
                EmbeddingGemma2Part::Image(_) => {
                    let Some(images) = images else {
                        return Err(no_image_layout());
                    };
                    let soft = soft_rows_per_part[index];
                    ids.push(images.boi_token_id);
                    marker_total = marker_total
                        .checked_add(soft)
                        .ok_or_else(|| image_error("image marker count overflow"))?;
                    for _ in 0..soft {
                        slots.push(ids.len());
                        ids.push(images.image_token_id);
                    }
                    ids.push(images.eoi_token_id);
                }
            }
        }
        ids.push(tokenizer.eos);
        if slots.len() != marker_total {
            return Err(image_error(
                "the image marker slots do not match the soft-row counts",
            ));
        }
        Ok((ids, slots))
    }

    /// Only the recorded positions are placeholders. A text token can have the same id.
    fn combine_rows(
        &self,
        ids: &[u32],
        slots: &[usize],
        rows: &[f32],
    ) -> Result<Vec<f32>, InferenceError> {
        if slots.is_empty() {
            return self.scaled_embeddings(ids);
        }
        let mut gather = ids.to_vec();
        for &position in slots {
            let id = gather.get_mut(position).ok_or_else(|| {
                InferenceError::InvalidInput(format!(
                    "row position {position} is outside a sequence of {} tokens",
                    ids.len()
                ))
            })?;
            *id = 0;
        }
        let mut combined = self.scaled_embeddings(&gather)?;
        scatter_rows(slots, rows, self.cfg.hidden_size, &mut combined)?;
        Ok(combined)
    }

    pub(crate) fn check_widths(&self, widths: &[usize]) -> Result<(), InferenceError> {
        for &width in widths {
            if width == 0 || width > self.cfg.embedding_dim {
                return Err(InferenceError::InvalidInput(format!(
                    "output dimension {width} is outside 1..={}",
                    self.cfg.embedding_dim
                )));
            }
        }
        Ok(())
    }

    /// As [`EmbeddingGemma2Model::finish`], from the rows `[tokens, embedding_dim]` themselves.
    fn pool_widths(
        &self,
        states: &[f32],
        tokens: usize,
        widths: &[usize],
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        self.finish(&row_sums(states, self.cfg.embedding_dim), tokens, widths)
    }

    /// The L2-normalized leading `width` dimensions, for each entry of `widths`, of the mean of
    /// `tokens` rows that add up to `sums`.
    fn finish(
        &self,
        sums: &[f32],
        tokens: usize,
        widths: &[usize],
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        widths
            .iter()
            .map(|&width| {
                let mut v: Vec<f32> = sums[..width].iter().map(|x| x / tokens as f32).collect();
                if self.normalization == Normalization::L2 {
                    l2_normalize(&mut v)?;
                } else {
                    lattice_compute::pool::normalize_embedding(&mut v, self.normalization)?;
                }
                Ok(v)
            })
            .collect()
    }

    /// Embeds ordered text and image parts at each requested width, from one forward pass.
    ///
    /// The parts are laid out as the model's processor does: the beginning token,
    /// then each part in order, then the end token. A text part contributes its
    /// tokens verbatim; an image part contributes a begin-image marker, its soft-row
    /// count of image marker tokens and an end-image marker. The image soft rows carry
    /// no text embedding scale. Positions are one-dimensional over the whole sequence,
    /// and both the initial hidden state and the per-layer signal are derived from the
    /// same combined rows.
    ///
    /// Text-only calls reproduce [`EmbeddingGemma2Model::encode_ids_at_widths`] on the
    /// identical token sequence and never load the vision weights. An image part returns
    /// a typed error when the checkpoint has no image token layout. `should_cancel` is
    /// polled between preparation, the patch embed, each vision layer and the text
    /// encoder; a predicate that reports cancellation stops the call before the text
    /// encoder runs.
    pub fn encode_parts_at_widths(
        &self,
        parts: &[EmbeddingGemma2Part],
        widths: &[usize],
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<EmbeddingGemma2PartsEncoding, InferenceError> {
        let (encoding, _) = self.encode_parts_impl(parts, widths, should_cancel, None)?;
        Ok(encoding)
    }

    /// As [`EmbeddingGemma2Model::encode_parts_at_widths`], with the vision tower running on the
    /// GPU in f32 through `state`, which must have been built from this model with
    /// [`MetalEmbeddingGemma2State::new`]. The patch embed, pooling, the bridge and the text
    /// encoder stay on the host; the per-segment timings of the whole pass are returned with the
    /// encoding. A device failure returns an error and the call never falls back to the host.
    ///
    /// The caller holds the machine GPU lock for the whole call.
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub fn encode_parts_at_widths_metal(
        &self,
        state: &mut MetalEmbeddingGemma2State,
        parts: &[EmbeddingGemma2Part],
        widths: &[usize],
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<(EmbeddingGemma2PartsEncoding, VisionTimings), InferenceError> {
        state.check_model(self)?;
        self.encode_parts_impl(parts, widths, should_cancel, Some(state))
    }

    /// The shared body of the host and Metal entry points. `state` is `Some` only on the Metal
    /// path, and `None` from the host entry point, which never touches Metal.
    fn encode_parts_impl(
        &self,
        parts: &[EmbeddingGemma2Part],
        widths: &[usize],
        should_cancel: &mut dyn FnMut() -> bool,
        mut state: Option<&mut MetalEmbeddingGemma2State>,
    ) -> Result<(EmbeddingGemma2PartsEncoding, VisionTimings), InferenceError> {
        self.check_widths(widths)?;
        if parts.is_empty() {
            return Err(InferenceError::InvalidInput(
                "cannot embed an empty part list".to_string(),
            ));
        }
        if parts
            .iter()
            .any(|part| matches!(part, EmbeddingGemma2Part::Image(_)))
            && self.image_parts.is_none()
        {
            return Err(no_image_layout());
        }
        if should_cancel() {
            return Err(InferenceError::Inference(
                "cancelled before embedding preparations".to_string(),
            ));
        }
        #[cfg_attr(
            not(all(target_os = "macos", feature = "metal-gpu")),
            allow(unused_mut, reason = "the host-only dispatch leaves the total at zero")
        )]
        let mut timings = VisionTimings::default();
        let mut image_rows: Vec<f32> = Vec::new();
        let mut image_stages: Vec<EmbeddingGemma2ImageStages> = Vec::new();
        let mut soft_rows_per_part = vec![0usize; parts.len()];
        let mut image_row_count = 0usize;
        let mut valid_patches = 0usize;
        for (index, part) in parts.iter().enumerate() {
            let EmbeddingGemma2Part::Image(image) = part else {
                continue;
            };
            let prepared = prepare_image(image)?;
            soft_rows_per_part[index] = prepared.soft_rows();
            valid_patches = valid_patches
                .checked_add(prepared.valid_count())
                .ok_or_else(|| image_error("valid patch count overflow"))?;
            image_row_count = image_row_count
                .checked_add(prepared.soft_rows())
                .ok_or_else(|| image_error("image row count overflow"))?;
            let weights = self.vision.get()?;
            let stages = vision_part_stages(
                state.as_deref_mut(),
                &weights,
                &prepared,
                should_cancel,
                &mut timings,
            )?;
            image_rows.extend_from_slice(&stages.projected);
            image_stages.push(EmbeddingGemma2ImageStages::from_parts(
                prepared.valid_count(),
                prepared.soft_rows(),
                stages,
            ));
            if should_cancel() {
                return Err(InferenceError::Inference(
                    "cancelled before assembling the combined sequence".to_string(),
                ));
            }
        }
        let (input_ids, image_slots) = self.assemble_ids(parts, &soft_rows_per_part)?;
        let combined = self.combine_rows(&input_ids, &image_slots, &image_rows)?;
        let tokens = input_ids.len();
        let states = self.text_pass()?.states(&combined, should_cancel)?;
        let sums = row_sums(&states, self.cfg.embedding_dim);
        let embeddings = self.finish(&sums, tokens, widths)?;
        let pre_normalization = sums.iter().map(|sum| sum / tokens as f32).collect();
        Ok((
            EmbeddingGemma2PartsEncoding {
                embeddings,
                input_ids,
                counts: EmbeddingGemma2PartCounts {
                    sequence_length: tokens,
                    valid_patches,
                    image_rows: image_row_count,
                },
                image_rows,
                image_stages,
                token_states: states,
                pre_normalization,
            },
            timings,
        ))
    }

    /// One embedding per entry of `widths` for `ids` in which the listed positions carry rows
    /// computed outside this model, such as the bridged soft tokens of another modality.
    ///
    /// The id at each listed position is only a placeholder: it is read as padding when the
    /// hard-token embeddings and the per-layer signal are gathered, and the row replaces it
    /// unscaled, as image rows are in [`EmbeddingGemma2Model::encode_parts_at_widths`]. `rows`
    /// must be strictly increasing by position, inside `ids`, and each row `hidden_size` long
    /// and finite. The token limit is not applied; the sequence runs as given.
    /// `should_cancel` is polled before the encoder and between layers.
    pub fn encode_rows_at_widths(
        &self,
        ids: &[u32],
        rows: &[(usize, &[f32])],
        widths: &[usize],
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        self.check_widths(widths)?;
        let combined = self.combine_external_rows(ids, rows)?;
        self.encode_rows(&combined, widths, should_cancel)
    }

    /// As [`EmbeddingGemma2Model::encode_rows_at_widths`], with the forward pass on the GPU
    /// through `state`, which must have been built from this model.
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub fn encode_rows_at_widths_metal(
        &self,
        state: &mut MetalEmbeddingGemma2State,
        ids: &[u32],
        rows: &[(usize, &[f32])],
        widths: &[usize],
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        self.check_widths(widths)?;
        state.check_model(self)?;
        let combined = self.combine_external_rows(ids, rows)?;
        let states = state.forward(&combined, ids.len())?;
        self.pool_widths(&states, ids.len(), widths)
    }

    /// Hard-token rows with `rows` scattered over their placeholder positions.
    fn combine_external_rows(
        &self,
        ids: &[u32],
        rows: &[(usize, &[f32])],
    ) -> Result<Vec<f32>, InferenceError> {
        let hidden = self.cfg.hidden_size;
        let mut slots = Vec::with_capacity(rows.len());
        let mut values = Vec::with_capacity(rows.len() * hidden);
        for &(position, row) in rows {
            if row.len() != hidden || row.iter().any(|value| !value.is_finite()) {
                return Err(InferenceError::InvalidInput(format!(
                    "row at position {position} must hold {hidden} finite values"
                )));
            }
            slots.push(position);
            values.extend_from_slice(row);
        }
        self.combine_rows(ids, &slots, &values)
    }

    /// Per-token states after the final norm and the `hidden -> embedding_dim` projection,
    /// row-major `[ids.len(), embedding_dim]`.
    pub fn token_states(&self, ids: &[u32]) -> Result<Vec<f32>, InferenceError> {
        let rows = self.scaled_embeddings(ids)?;
        self.text_pass()?.states(&rows, &mut || false)
    }

    /// Per-token states as [`EmbeddingGemma2Model::token_states`], computed on the GPU in f32
    /// through `state`, which must have been built from this model with
    /// [`MetalEmbeddingGemma2State::new`]. Requires macOS and the `metal-gpu` feature; the CPU
    /// path stays the default.
    ///
    /// The caller holds the machine GPU lock for the whole call when measuring or testing.
    pub fn token_states_metal(
        &self,
        state: &mut MetalEmbeddingGemma2State,
        ids: &[u32],
    ) -> Result<Vec<f32>, InferenceError> {
        state.check_model(self)?;
        let embeddings = self.scaled_embeddings(ids)?;
        state.forward(&embeddings, ids.len())
    }

    /// As [`EmbeddingGemma2Model::encode_ids_at_widths`], with the forward pass on the GPU.
    /// Mean pooling and normalization run on the host over the `[tokens, embedding_dim]` states
    /// read back from the GPU.
    pub fn encode_ids_at_widths_metal(
        &self,
        state: &mut MetalEmbeddingGemma2State,
        ids: &[u32],
        widths: &[usize],
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        self.check_widths(widths)?;
        let states = self.token_states_metal(state, ids)?;
        self.pool_widths(&states, ids.len(), widths)
    }

    /// Token embeddings times `embed_scale`, row-major `[ids.len(), hidden_size]`. Rejects an
    /// empty sequence and ids outside the vocabulary.
    pub(crate) fn scaled_embeddings(&self, ids: &[u32]) -> Result<Vec<f32>, InferenceError> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        if ids.is_empty() {
            return Err(InferenceError::InvalidInput(
                "cannot embed an empty token sequence".to_string(),
            ));
        }
        if let Some(id) = ids.iter().find(|&&id| id as usize >= cfg.vocab_size) {
            return Err(InferenceError::InvalidInput(format!(
                "token id {id} is outside the {} entry vocabulary",
                cfg.vocab_size
            )));
        }
        let mut h = vec![0f32; ids.len() * hidden];
        self.words.gather(ids, cfg.embed_scale, &mut h)?;
        Ok(h)
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub(crate) fn checkpoint(&self) -> &Arc<Checkpoint> {
        &self.checkpoint
    }
}

/// Token budget of one packed forward pass in [`EmbeddingGemma2Model::encode_ids_batch_metal`].
pub const PACKED_FORWARD_MAX_TOKENS: usize = 1024;

/// Consecutive ranges of `batch` that share one packed forward pass: each holds sequences
/// totalling at most [`PACKED_FORWARD_MAX_TOKENS`] tokens, except that a longer sequence runs
/// alone.
fn packed_ranges(batch: &[Vec<u32>]) -> Vec<std::ops::Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < batch.len() {
        let mut end = start;
        let mut tokens = 0usize;
        while end < batch.len()
            && (end == start || tokens + batch[end].len() <= PACKED_FORWARD_MAX_TOKENS)
        {
            tokens += batch[end].len();
            end += 1;
        }
        ranges.push(start..end);
        start = end;
    }
    ranges
}

/// The sum of the `dim` wide rows, added in their order as the text encoder adds them.
fn row_sums(states: &[f32], dim: usize) -> Vec<f32> {
    let mut sums = vec![0f32; dim];
    for row in states.chunks_exact(dim) {
        for (sum, v) in sums.iter_mut().zip(row) {
            *sum += v;
        }
    }
    sums
}

fn l2_normalize(v: &mut [f32]) -> Result<(), InferenceError> {
    let norm = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() {
        return Err(InferenceError::Inference(
            "embedding contains a non-finite value".to_string(),
        ));
    }
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x = (f64::from(*x) / norm) as f32;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
