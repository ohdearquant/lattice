//! BERT/BGE model loading and inference.
//!
//! The only tokenizer-facing change in this version is that `BertModel` stores a
//! boxed `dyn Tokenizer`, allowing WordPiece, BPE, and SentencePiece tokenizers
//! to share a single inference path.

use lattice_arch::encoder::Normalization;
use lattice_compute::attention::standard::{AttentionBuffers, AttentionProjections};
use lattice_compute::forward::cpu::{
    ProjectionWeight, Q8Projection, Q8ProjectionScratch, add_bias, add_bias_gelu_erf, layer_norm,
    matmul_bt, residual_add_layer_norm,
};
use lattice_compute::lora_hook::{LoraHook, NoopLoraHook, apply_lora_rows};
use lattice_compute::pool::{BertPooling, cls_pool, mean_pool, normalize_embedding};
use lattice_inference_core::InferenceError;
use lattice_inference_core::warn;
use lattice_model_io::download::ensure_model_files;
use lattice_tokenizer::common::{
    EmbeddingTokenCounts, TokenizedInput, Tokenizer, load_tokenizer,
    load_tokenizer_capped_by_config,
};
use lattice_weights::q8_weights::quantize_named_matrix;
use lattice_weights::{BertWeights, SafetensorsFile, Tensor2D, TransformerLayerWeights};
use std::fs;
use std::path::Path;

/// The four attention projections of one BERT layer, as the view `lattice-compute`'s kernels take.
#[inline]
fn bert_attention_projections<'a>(layer: &TransformerLayerWeights<'a>) -> AttentionProjections<'a> {
    AttentionProjections {
        query_weight: layer.query_weight,
        query_bias: layer.query_bias,
        key_weight: layer.key_weight,
        key_bias: layer.key_bias,
        value_weight: layer.value_weight,
        value_bias: layer.value_bias,
        output_weight: layer.attn_output_weight,
        output_bias: layer.attn_output_bias,
    }
}

/// **Unstable**: BERT and classifier weight assembly from safetensors.
pub mod weight_loading;

/// Consumed inputs retained by additive reported-load constructors.
pub mod load_report;

/// Per-layer fused Q/K/V weight+bias, built once at model-load time from a
/// `TransformerLayerWeights` layer's separate `query`/`key`/`value` tensors.
///
/// Kept as its own private structure rather than a field on
/// `TransformerLayerWeights` itself: that struct is an all-public,
/// externally constructible API surface (`lattice_weights::TransformerLayerWeights`),
/// so adding a field there is a breaking change under SemVer (adding a public
/// field to an all-public struct forces every downstream struct literal to
/// change). See `lattice_compute::attention::standard::multi_head_attention_in_place`'s
/// doc comment and PR #678.
struct LayerFusedQkv {
    weight: ProjectionWeight,
    bias: Vec<f32>,
}

impl LayerFusedQkv {
    /// Concatenate `query`/`key`/`value` weight rows (and biases) vertically
    /// into one `[3*hidden_size, hidden_size]` weight (`[3*hidden_size]`
    /// bias), enabling one `matmul_bt` call per layer instead of three
    /// (#674). Building this once per layer at load time, rather than per
    /// forward call, keeps the perf win: the concat cost is amortized over
    /// every subsequent `encode`/`encode_batch` call for this model. The weight
    /// is an owned copy either way, so holding it in the platform's faster
    /// layout ([`ProjectionWeight`]) costs no extra memory.
    fn build(layer: &TransformerLayerWeights<'_>) -> Self {
        let mut weight = Vec::with_capacity(
            layer.query_weight.data.len()
                + layer.key_weight.data.len()
                + layer.value_weight.data.len(),
        );
        weight.extend_from_slice(layer.query_weight.data);
        weight.extend_from_slice(layer.key_weight.data);
        weight.extend_from_slice(layer.value_weight.data);
        let weight = ProjectionWeight::from_rows(
            weight,
            layer.query_weight.rows + layer.key_weight.rows + layer.value_weight.rows,
            layer.query_weight.cols,
        );

        let mut bias = Vec::with_capacity(
            layer.query_bias.data.len() + layer.key_bias.data.len() + layer.value_bias.data.len(),
        );
        bias.extend_from_slice(layer.query_bias.data);
        bias.extend_from_slice(layer.key_bias.data);
        bias.extend_from_slice(layer.value_bias.data);

        Self { weight, bias }
    }
}

/// One layer's attention-output and feed-forward weights, copied out of the mapped checkpoint
/// into [`ProjectionWeight`]s by [`BertModel::with_owned_projection_weights`].
struct LayerProjectionCopies {
    attn_output: ProjectionWeight,
    ffn_intermediate: ProjectionWeight,
    ffn_output: ProjectionWeight,
}

impl LayerProjectionCopies {
    fn build(layer: &TransformerLayerWeights<'_>) -> Self {
        Self {
            attn_output: owned_projection(layer.attn_output_weight),
            ffn_intermediate: owned_projection(layer.ffn_intermediate_weight),
            ffn_output: owned_projection(layer.ffn_output_weight),
        }
    }
}

/// Largest product, in rows, that reads the owned copies; larger products read the mapped rows.
///
/// Measured on an Apple M6 with 12 layers' weights cold between products, as in a forward pass:
/// Accelerate's untransposed product is faster for every projection up to 16 rows, then steps
/// up in cost before 20 rows and is up to 37% slower on the feed-forward intermediate weight.
const OWNED_PROJECTION_MAX_ROWS: usize = 16;

fn owned_projection(weight: Tensor2D<'_>) -> ProjectionWeight {
    ProjectionWeight::from_rows(weight.data.to_vec(), weight.rows, weight.cols)
}

/// One layer's feed-forward weights in 8 bits, built by [`BertModel::with_q8_feed_forward`].
struct LayerQ8FeedForward {
    intermediate: Q8Projection,
    output: Q8Projection,
}

impl LayerQ8FeedForward {
    fn build(index: usize, layer: &TransformerLayerWeights<'_>) -> Result<Self, InferenceError> {
        let projection = |name: &str, weight: Tensor2D<'_>| {
            let name = format!("layer {index} {name}");
            let matrix = quantize_named_matrix(
                weight.data,
                weight.rows,
                weight.cols,
                "BERT encoder",
                &name,
            )?;
            Q8Projection::new(&matrix)
        };
        Ok(Self {
            intermediate: projection("intermediate.dense.weight", layer.ffn_intermediate_weight)?,
            output: projection("output.dense.weight", layer.ffn_output_weight)?,
        })
    }
}

/// What a feed-forward product reads its weight from.
#[derive(Clone, Copy)]
enum FeedForwardWeight<'a> {
    Mapped(&'a [f32]),
    /// The owned copy, and the mapped rows it was made from.
    Copied(&'a ProjectionWeight, &'a [f32]),
    Q8(&'a Q8Projection),
}

/// `c = a · Wᵀ` for `m` rows of `a`, which have `k` values each. Rows of `c` have `n` values.
fn project(
    weight: FeedForwardWeight<'_>,
    a: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scratch: &mut Q8ProjectionScratch,
) {
    #[cfg(test)]
    cls_terminal_tests::observe(|t| {
        let copied = matches!(weight, FeedForwardWeight::Copied(..));
        t.products.push((m, k, n, copied));
    });
    match weight {
        FeedForwardWeight::Mapped(rows) => matmul_bt(a, rows, c, m, k, n),
        FeedForwardWeight::Copied(copy, rows) => copy.matmul_or_rows(rows, a, c, m),
        FeedForwardWeight::Q8(weight) => weight.apply(a, c, scratch),
    }
}

pub use lattice_arch::bert_config::BertConfig;

const MAX_ENCODE_WORKING_SET_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Encode reads a word row for every id the tokenizer can emit and position
/// rows up to `position_offset` plus the smaller of the tokenizer cap and
/// [`BertConfig::max_positions`]. A table shorter than its range is refused at
/// load rather than read out of bounds during encode; extra rows are accepted.
fn check_embedding_rows(
    weights: &BertWeights<'_>,
    config: &BertConfig,
    tokenizer: &dyn Tokenizer,
) -> Result<(), InferenceError> {
    let word_rows = weights.word_embeddings.rows;
    let vocab_size = tokenizer.vocab_size();
    if word_rows < vocab_size {
        return Err(InferenceError::InvalidInput(format!(
            "BERT word_embeddings has {word_rows} rows but the tokenizer vocabulary has {vocab_size} ids"
        )));
    }
    let position_rows = weights.position_embeddings.rows;
    let positions = config.position_offset + config.max_positions().min(tokenizer.max_seq_len());
    if position_rows < positions {
        return Err(InferenceError::InvalidInput(format!(
            "BERT position_embeddings has {position_rows} rows but encode can use {positions} positions"
        )));
    }
    if weights.token_type_embeddings.rows == 0 {
        return Err(InferenceError::InvalidInput(
            "BERT token_type_embeddings has no rows".to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn check_encode_working_set(
    seq_len: usize,
    config: &BertConfig,
) -> Result<(), InferenceError> {
    let seq = seq_len as u64;
    let hidden = config.hidden_size as u64;
    let heads = config.num_attention_heads as u64;
    let intermediate = config.intermediate_size as u64;
    let bytes = (|| {
        let head_dim = hidden.checked_div(heads)?;
        // Include every AttentionBuffers vector and the forward hidden-state vector.
        let scores = seq.checked_mul(seq)?;
        let hidden_buffers = seq.checked_mul(hidden)?.checked_mul(11)?;
        let intermediate_buffer = seq.checked_mul(intermediate)?;
        let head_buffers = seq.checked_mul(head_dim)?.checked_mul(3)?;
        scores
            .checked_add(hidden_buffers)?
            .checked_add(intermediate_buffer)?
            .checked_add(head_buffers)?
            .checked_mul(std::mem::size_of::<f32>() as u64)
    })();
    enforce_encode_working_set(seq_len, None, config, bytes, MAX_ENCODE_WORKING_SET_BYTES)
}

fn packed_encode_working_set_bytes(
    total_tokens: Option<usize>,
    max_seq_len: usize,
    config: &BertConfig,
) -> Option<u64> {
    let seq = max_seq_len as u64;
    let hidden = config.hidden_size as u64;
    let heads = config.num_attention_heads as u64;
    let intermediate = config.intermediate_size as u64;
    let total = total_tokens? as u64;
    let head_dim = hidden.checked_div(heads)?;
    // Keep the original reservation, including the three removed Q/K/V planes.
    // Changing chunk boundaries can change the GEMM shape and rounding.
    let hidden_buffers = total.checked_mul(hidden)?.checked_mul(10)?;
    let intermediate_buffer = total.checked_mul(intermediate)?;
    let transpose = seq.checked_mul(hidden)?;
    let head_buffers = seq.checked_mul(head_dim)?.checked_mul(3)?;
    let scores = seq.checked_mul(seq)?;
    hidden_buffers
        .checked_add(intermediate_buffer)?
        .checked_add(transpose)?
        .checked_add(head_buffers)?
        .checked_add(scores)?
        .checked_mul(std::mem::size_of::<f32>() as u64)
}

fn within_working_set_cap(bytes: Option<u64>, cap: u64) -> bool {
    bytes.is_some_and(|value| value <= cap && usize::try_from(value).is_ok())
}

fn check_packed_encode_working_set(
    total_tokens: Option<usize>,
    max_seq_len: usize,
    config: &BertConfig,
    cap: u64,
) -> Result<(), InferenceError> {
    let bytes = packed_encode_working_set_bytes(total_tokens, max_seq_len, config);
    enforce_encode_working_set(max_seq_len, Some(total_tokens), config, bytes, cap)
}

fn enforce_encode_working_set(
    seq_len: usize,
    total_tokens: Option<Option<usize>>,
    config: &BertConfig,
    bytes: Option<u64>,
    cap: u64,
) -> Result<(), InferenceError> {
    if within_working_set_cap(bytes, cap) {
        return Ok(());
    }
    let computed = bytes.map_or_else(|| "overflow".to_owned(), |value| value.to_string());
    let total = total_tokens.map_or_else(String::new, |count| {
        format!(
            ", total_tokens={}",
            count.map_or_else(|| "overflow".to_owned(), |value| value.to_string())
        )
    });
    Err(InferenceError::InvalidInput(format!(
        "BERT encode working set exceeds limit or overflows: seq_len={seq_len}{total}, hidden_size={}, num_attention_heads={}, intermediate_size={}, computed_bytes={computed}, cap_bytes={cap}",
        config.hidden_size, config.num_attention_heads, config.intermediate_size
    )))
}

/// **Stable**: primary BERT model type consumed by `lattice-embed`; the
/// `encode` / `encode_batch` interface is the stable contract.
///
/// # Self-Referential Pattern and Field Ordering Invariant
///
/// `BertModel` uses a self-referential pattern: `weights` contains `&'static`
/// slices that actually borrow from the memory-mapped file held in `_safetensors`.
/// The `'static` lifetime is achieved via `mem::transmute` in [`BertModel::from_directory`].
///
/// This is sound because:
///
/// 1. **Stable address**: `_safetensors` is `Box`ed, so the mmap address does not
///    move even if `BertModel` itself is relocated (e.g. returned from a function).
///
/// 2. **Drop order**: Rust drops struct fields in declaration order (RFC 1857).
///    `weights` is declared **before** `_safetensors`, so `weights` is dropped
///    first. Since `BertWeights` contains only `&[f32]` slices (whose `Drop` is a
///    no-op), there is no dangling-pointer access during destruction.
///
/// **WARNING**: Do **NOT** reorder these fields. Moving `_safetensors` above
/// `weights` would cause the backing store to be freed before the borrowing
/// slices, which is undefined behavior. The test
/// `bert_model_declares_weights_before_safetensors` checks this declaration order.
pub struct BertModel {
    config: BertConfig,
    tokenizer: Box<dyn Tokenizer>,
    // INVARIANT: `weights` MUST be declared before `_safetensors`.
    // See the struct-level doc comment for the full safety argument.
    weights: BertWeights<'static>,
    _safetensors: Box<SafetensorsFile>,
    /// Pooling strategy used to reduce hidden states to a single embedding vector.
    /// Defaults to `BertPooling::Mean` for backwards compatibility.
    pooling: BertPooling,
    normalization: Normalization,
    /// Per-layer fused Q/K/V weight+bias (#674/#678), built once here at load
    /// time from `weights.layers`. Not part of the self-referential
    /// `weights`/`_safetensors` pair above: this is owned, copied data, so it
    /// carries no lifetime/drop-order constraint.
    fused_qkv: Vec<LayerFusedQkv>,
    /// Empty unless [`BertModel::with_owned_projection_weights`] built one entry per layer.
    projection_copies: Vec<LayerProjectionCopies>,
    /// Empty unless [`BertModel::with_q8_feed_forward`] built one entry per layer.
    q8_feed_forward: Vec<LayerQ8FeedForward>,
    load_report: Option<load_report::BertLoadReport>,
}

trait PackedPass {
    type Output;
    fn hook(&self) -> &dyn LoraHook;
    fn finish(self, hidden: Vec<f32>) -> Self::Output;

    fn compact(&self) -> bool {
        false
    }
}

impl PackedPass for &dyn LoraHook {
    type Output = Vec<f32>;

    fn hook(&self) -> &dyn LoraHook {
        *self
    }

    fn finish(self, hidden: Vec<f32>) -> Self::Output {
        hidden
    }
}

impl BertModel {
    /// **Stable**: load from a directory; primary construction path for `lattice-embed`.
    ///
    /// Every required weight passes the shared ingress validation seam before
    /// `Self` is assembled. A validation failure returns an error and drops all
    /// local loading state; callers cannot observe a partially built model.
    pub fn from_directory(dir: &Path) -> Result<Self, InferenceError> {
        Self::from_directory_selecting_tokenizer(dir, false)
    }

    /// Load a managed cache directory, reading only the tokenizer file its
    /// checksum entry pins, with the sequence-length cap from `config.json` alone.
    fn from_managed_directory(dir: &Path) -> Result<Self, InferenceError> {
        Self::from_directory_selecting_tokenizer(dir, true)
    }

    fn from_directory_selecting_tokenizer(
        dir: &Path,
        managed: bool,
    ) -> Result<Self, InferenceError> {
        let tokenizer = if managed {
            load_tokenizer_capped_by_config(dir, pins_wordpiece_vocab(dir))?
        } else {
            load_tokenizer(dir)?
        };

        let model_path = dir.join("model.safetensors");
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
        let config = match parse_config_json_if_present(&dir.join("config.json"))? {
            Some(config) => config,
            None => infer_config_from_safetensors(&safetensors)?,
        };

        Self::assemble(config, tokenizer, safetensors)
    }

    /// **Stable** (provisional): load from default cache dir, downloading if needed.
    pub fn from_pretrained(model_name: &str) -> Result<Self, InferenceError> {
        Self::from_managed_directory(&ensure_pretrained_dir(model_name)?)
    }

    /// **Unstable**: construct a model from in-memory bytes, without touching the
    /// filesystem; signature may change as this from-bytes loading API matures.
    ///
    /// This is the in-memory counterpart to [`from_directory`](Self::from_directory):
    /// it takes the same three logical inputs a model directory provides
    /// (safetensors weights, `config.json`, `tokenizer.json`) as owned/borrowed
    /// bytes instead of a path. Intended for hosts with no real filesystem:
    /// wasm32-unknown-unknown has no working `mmap` (see
    /// [`SafetensorsFile::from_bytes`]), and for callers that already hold the
    /// model bytes in memory (e.g. bytes handed in from JavaScript).
    ///
    /// `config_json` and `tokenizer_json` must be the UTF-8 text of
    /// `config.json` and `tokenizer.json` respectively. Unlike
    /// `from_directory`, there is no config-from-safetensors-shape inference
    /// fallback and no support for the legacy tokenizer formats
    /// (`vocab.json`+`merges.txt`, `vocab.txt`, `tokenizer.model`), both
    /// require a config and a `tokenizer.json` to be supplied explicitly.
    /// As with [`from_directory`](Self::from_directory), all required weights
    /// are validated before `Self` is assembled, so an error never exposes a
    /// partially built model.
    pub fn from_bytes(
        weights_bytes: Vec<u8>,
        config_json: &str,
        tokenizer_json: &str,
    ) -> Result<Self, InferenceError> {
        Self::from_bytes_capped(weights_bytes, config_json, tokenizer_json, None)
            .map(|(model, _)| model)
    }

    /// **Unstable**: [`from_bytes`](Self::from_bytes) with the input length cap
    /// chosen by the caller instead of derived from `config.json`; signature may
    /// change as the from-bytes loading API matures.
    ///
    /// `max_tokens` counts the tokenizer's special tokens. A longer input is
    /// truncated to `max_tokens` with its closing separator kept, so a caller
    /// can reproduce another runtime's truncation length exactly. The cap never
    /// exceeds the position-embedding table or the 2048-token limit `from_bytes`
    /// applies; a larger value is lowered to them, and
    /// [`tokenizer().max_seq_len()`](Self::tokenizer) reports the cap in force.
    ///
    /// # Errors
    ///
    /// [`InferenceError::InvalidInput`] when `max_tokens` is below 2, which
    /// leaves no room for the opening and closing special tokens, and otherwise
    /// the same errors as [`from_bytes`](Self::from_bytes).
    pub fn from_bytes_with_max_tokens(
        weights_bytes: Vec<u8>,
        config_json: &str,
        tokenizer_json: &str,
        max_tokens: usize,
    ) -> Result<Self, InferenceError> {
        if max_tokens < 2 {
            return Err(InferenceError::InvalidInput(format!(
                "max_tokens must be at least 2 (the opening and closing special tokens), got {max_tokens}"
            )));
        }
        Self::from_bytes_capped(weights_bytes, config_json, tokenizer_json, Some(max_tokens))
            .map(|(model, _)| model)
    }

    fn from_bytes_capped(
        weights_bytes: Vec<u8>,
        config_json: &str,
        tokenizer_json: &str,
        max_tokens: Option<usize>,
    ) -> Result<(Self, &'static str), InferenceError> {
        let safetensors = Box::new(SafetensorsFile::from_bytes(weights_bytes)?);
        let config = BertConfig::from_json_str(config_json)?;
        // The tokenizer's own sequence-length cap has no `tokenizer_config.json`
        // to read here (see `tokenizer_from_json_str`'s doc comment), so derive
        // it from the config we already have, mirroring the directory tokenizer loader's
        // 2048 embedding-workload cap.
        let config_cap = config.max_positions().min(2048);
        let max_seq_len = max_tokens.map_or(config_cap, |cap| cap.min(config_cap));
        let (tokenizer, format) = lattice_tokenizer::common::tokenizer_from_json_str_with_format(
            tokenizer_json,
            max_seq_len,
        )?;
        Ok((Self::assemble(config, tokenizer, safetensors)?, format))
    }

    /// Shared tail of [`from_directory`](Self::from_directory) and
    /// [`from_bytes`](Self::from_bytes): validate, load weights, and assemble `Self`.
    fn assemble(
        config: BertConfig,
        tokenizer: Box<dyn Tokenizer>,
        safetensors: Box<SafetensorsFile>,
    ) -> Result<Self, InferenceError> {
        if tokenizer.vocab_size() != config.vocab_size {
            warn!(
                tokenizer_vocab_size = tokenizer.vocab_size(),
                model_vocab_size = config.vocab_size,
                "tokenizer and model vocab sizes differ"
            );
        }

        let weights_tmp = weight_loading::load_weights(
            &safetensors,
            config.num_hidden_layers,
            config.hidden_size,
        )?;
        check_embedding_rows(&weights_tmp, &config, tokenizer.as_ref())?;
        let fused_qkv: Vec<LayerFusedQkv> = weights_tmp
            .layers
            .iter()
            .map(LayerFusedQkv::build)
            .collect();
        // SAFETY: This transmute extends the lifetime of BertWeights from borrowing
        // `safetensors` to 'static. This is sound because:
        // 1. `_safetensors` is stored in the same struct as `weights`
        // 2. Rust drops struct fields in declaration order (RFC 1857)
        // 3. `weights` is declared BEFORE `_safetensors`, so weights is dropped first
        // 4. Therefore `_safetensors` (the backing store) outlives `weights` (the borrower)
        // 5. `_safetensors` is Box<SafetensorsFile>, so the mmap address is stable
        // WARNING: Preserve field order. See bert_model_declares_weights_before_safetensors.
        let weights: BertWeights<'static> = unsafe { std::mem::transmute(weights_tmp) };

        Ok(Self {
            config,
            tokenizer,
            weights,
            _safetensors: safetensors,
            pooling: BertPooling::default(),
            normalization: Normalization::L2,
            fused_qkv,
            projection_copies: Vec::new(),
            q8_feed_forward: Vec::new(),
            load_report: None,
        })
    }

    /// **Stable**: returns model configuration; used by embed service.
    pub fn config(&self) -> &BertConfig {
        &self.config
    }

    #[cfg(test)]
    pub(crate) fn config_mut_for_test(&mut self) -> &mut BertConfig {
        &mut self.config
    }

    // Classification borrows the existing mmap-backed pooler without changing
    // the independent mean/CLS pooling policy used by embedding callers.
    pub(crate) fn token_type_rows(&self) -> usize {
        self.weights.token_type_embeddings.rows
    }

    pub(crate) fn pooler_parameters(&self) -> (&[f32], &[f32]) {
        (
            self.weights.pooler_weight.data,
            self.weights.pooler_bias.data,
        )
    }

    /// **Unstable**: tokenizer accessor; exposed for testing only, may be removed.
    pub fn tokenizer(&self) -> &dyn Tokenizer {
        self.tokenizer.as_ref()
    }

    /// **Unstable**: lower the input length cap to `max_tokens`, counting the special
    /// tokens. A longer input is truncated with its closing separator kept, as at the
    /// loaded cap. A value at or above the cap in force leaves it unchanged; the cap is
    /// never raised.
    ///
    /// # Errors
    ///
    /// [`InferenceError::InvalidInput`] when `max_tokens` is below 2, which leaves no
    /// room for the opening and closing special tokens, and
    /// [`InferenceError::Tokenizer`] when the loaded tokenizer cannot change its
    /// limit.
    pub fn limit_input_tokens(&mut self, max_tokens: usize) -> Result<(), InferenceError> {
        if max_tokens < 2 {
            return Err(InferenceError::InvalidInput(format!(
                "max_tokens must be at least 2 (the opening and closing special tokens), got {max_tokens}"
            )));
        }
        if max_tokens >= self.tokenizer.max_seq_len() {
            return Ok(());
        }
        let capped = self
            .tokenizer
            .with_max_seq_len_boxed(max_tokens)
            .ok_or_else(|| {
                InferenceError::Tokenizer(
                    "the loaded tokenizer cannot change its sequence limit".into(),
                )
            })?;
        if let Some(report) = &mut self.load_report {
            report.tokenizer_settings = capped.embedding_settings().ok_or_else(|| {
                InferenceError::Tokenizer(
                    "capped tokenizer has no effective-setting declaration".into(),
                )
            })?;
        }
        self.tokenizer = capped;
        Ok(())
    }

    /// **Unstable**: token counts of `text` as `encode` and `encode_batch` consume it.
    ///
    /// `before_truncation` is the tokenizer's own pre-truncation length, special tokens
    /// included, so one tokenization yields both figures. `embedded` is the part of it the
    /// model keeps: the tokenizer's sequence limit and the position-embedding table both cap it.
    pub fn embedding_token_counts(&self, text: &str) -> EmbeddingTokenCounts {
        self.input_counts(&self.tokenizer.tokenize(text))
    }

    fn input_counts(&self, input: &TokenizedInput) -> EmbeddingTokenCounts {
        EmbeddingTokenCounts {
            before_truncation: input.pre_truncation_len,
            embedded: self.usable_len(input),
        }
    }

    /// **Stable**: embedding dimensionality; used by `lattice-embed` to size output buffers.
    pub fn dimensions(&self) -> usize {
        self.config.hidden_size
    }

    /// Selects ordered binary64 normalization before wrapping the loaded model.
    pub fn with_ordered_l2(mut self) -> Self {
        self.normalization = Normalization::L2OrderedF64V1;
        self
    }

    /// Normalization used by this model and its embedding space identity.
    pub fn normalization(&self) -> Normalization {
        self.normalization
    }

    /// **Stable** (provisional): set the pooling strategy.
    ///
    /// Must be called before any encoding.  The `NativeEmbeddingService` uses this to
    /// route BGE models through CLS pooling and E5/MiniLM through mean pooling.
    pub fn set_pooling(&mut self, pooling: BertPooling) {
        self.pooling = pooling;
    }

    /// **Unstable**: pooling strategy accessor for testing.
    pub fn pooling(&self) -> BertPooling {
        self.pooling
    }

    /// **Unstable**: hold an owned copy of every layer's attention-output and feed-forward
    /// weights in the layout this platform's matrix multiply reads fastest, and use the copies
    /// for inputs of up to 16 tokens.
    ///
    /// By default these weights are read in place from the memory-mapped checkpoint. On macOS
    /// this method copies them, transposed, into [`ProjectionWeight`]s, which costs 4 bytes per
    /// weight of those three projections on top of the mapping: about 64 MB for a 384-wide,
    /// 12-layer encoder such as bge-small and about 255 MB for a 768-wide one such as BERT-base.
    /// The mapped weights stay in place, and products of more than 16 rows (a longer input, or a
    /// packed batch of more than 16 tokens in total) keep reading them, because the copied layout
    /// is slower there.
    ///
    /// Measured on an Apple M6 with a bge-small-shaped encoder, a forward pass over 2, 8 or 16
    /// tokens took 20% to 26% less time with the copies; from 24 tokens up the two agreed within
    /// 0.4%.
    ///
    /// For inputs of two or more tokens the embeddings are bit-identical to the default in the
    /// 384-wide and 768-wide shapes tested; a one-token input may differ in the last bits. On
    /// other platforms the model is returned unchanged.
    #[must_use]
    pub fn with_owned_projection_weights(mut self) -> Self {
        if cfg!(target_os = "macos") && self.projection_copies.is_empty() {
            self.projection_copies = self
                .weights
                .layers
                .iter()
                .map(LayerProjectionCopies::build)
                .collect();
        }
        self
    }

    /// The owned copies a product of `rows` rows in layer `layer_idx` reads, if any.
    fn projection_copies_for(
        &self,
        layer_idx: usize,
        rows: usize,
    ) -> Option<&LayerProjectionCopies> {
        if rows <= OWNED_PROJECTION_MAX_ROWS {
            self.projection_copies.get(layer_idx)
        } else {
            None
        }
    }

    /// Compute the feed-forward products of every layer in 8-bit integers, as ADR-127 decides.
    ///
    /// The weights are rounded here, once. Each input row of a product is rounded with a scale of
    /// its own while the model runs, so a text gets the same embedding alone and in a batch as far
    /// as these products go. Everything else stays in `f32`.
    ///
    /// The embeddings belong to a vector space of their own. Do not compare them with embeddings
    /// of the model as it was loaded, and do not store the two together. The load report, which
    /// identifies the space of the loaded model, is dropped.
    ///
    /// # Errors
    ///
    /// Returns an error if this CPU has no kernel for the products, which need an `aarch64` CPU
    /// with the feature `i8mm` or `dotprod`, or if a weight is not finite.
    #[doc(hidden)]
    pub fn with_q8_feed_forward(mut self) -> Result<Self, InferenceError> {
        let layers = self.weights.layers.iter().enumerate();
        self.q8_feed_forward = layers
            .map(|(index, layer)| LayerQ8FeedForward::build(index, layer))
            .collect::<Result<_, _>>()?;
        self.load_report = None;
        Ok(self)
    }

    /// The weights of the two feed-forward products of a layer, for an input of `rows` rows.
    fn feed_forward_weights(&self, layer_idx: usize, rows: usize) -> [FeedForwardWeight<'_>; 2] {
        use FeedForwardWeight::{Copied, Mapped, Q8};
        if let Some(layer) = self.q8_feed_forward.get(layer_idx) {
            return [Q8(&layer.intermediate), Q8(&layer.output)];
        }
        let layer = &self.weights.layers[layer_idx];
        let mapped = [
            layer.ffn_intermediate_weight.data,
            layer.ffn_output_weight.data,
        ];
        match self.projection_copies_for(layer_idx, rows) {
            Some(copies) => [
                Copied(&copies.ffn_intermediate, mapped[0]),
                Copied(&copies.ffn_output, mapped[1]),
            ],
            None => mapped.map(Mapped),
        }
    }

    /// Bytes of `f32` weights this model holds outside the mapped checkpoint.
    #[cfg(test)]
    pub(crate) fn owned_weight_bytes(&self) -> usize {
        let fused: usize = self
            .fused_qkv
            .iter()
            .map(|layer| {
                layer.weight.out_features() * layer.weight.in_features() + layer.bias.len()
            })
            .sum();
        let copies: usize = self
            .projection_copies
            .iter()
            .flat_map(|layer| {
                [
                    &layer.attn_output,
                    &layer.ffn_intermediate,
                    &layer.ffn_output,
                ]
            })
            .map(|weight| weight.out_features() * weight.in_features())
            .sum();
        (fused + copies) * std::mem::size_of::<f32>()
    }

    /// **Stable**: single-text encoding entry point; consumed by `lattice-embed`.
    pub fn encode(&self, text: &str) -> Result<Vec<f32>, InferenceError> {
        self.encode_input(&self.tokenizer.tokenize(text))
    }

    fn encode_input(&self, input: &TokenizedInput) -> Result<Vec<f32>, InferenceError> {
        let seq_len = self.usable_len(input);
        check_encode_working_set(seq_len, &self.config)?;
        let mut buffers = AttentionBuffers::new(
            seq_len,
            self.config.hidden_size,
            self.config.num_attention_heads,
            self.config.intermediate_size,
        );

        let hidden_states = self.forward_tokenized(input, &mut buffers);

        self.pool(&hidden_states, &input.attention_mask[..seq_len], seq_len)
    }

    /// **Stable**: batch-encode entry point; consumed by `lattice-embed`.
    ///
    /// Runs a fused batched forward pass over the texts, using a packed
    /// (padding-free) row layout (#677): every sequence contributes only its real
    /// tokens, concatenated back to back, tracked by a `cu_seqlens` cumulative-offset
    /// index instead of a shared `batch * seq_len` padded stride. The position-wise
    /// stages (embedding lookup, Q/K/V projection, FFN, output projection) are each
    /// batched over real rows. For identified BGE-small-en-v1.5 on Apple silicon,
    /// the final feed-forward step can operate on just the pooled CLS rows.
    /// The O(seq_len^2) attention score/context step runs serially,
    /// one sequence at a time, over disjoint output slices. A batch
    /// whose working set exceeds the cap is encoded in consecutive sub-batches;
    /// only a single sequence over the cap is refused. The implementation detail
    /// may change without API breakage.
    pub fn encode_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, InferenceError> {
        self.encode_batch_reporting(texts, |_| Ok(()))
    }

    /// Reports each row's counts in order before any forward. Callers discard
    /// partial reports if validation or encoding fails.
    #[doc(hidden)]
    pub fn encode_batch_reporting(
        &self,
        texts: &[&str],
        mut report: impl FnMut(EmbeddingTokenCounts) -> Result<(), InferenceError>,
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        match texts {
            [] => Ok(Vec::new()),
            [text] => {
                let input = self.tokenizer.tokenize(text);
                report(self.input_counts(&input))?;
                Ok(vec![self.encode_input(&input)?])
            }
            _ => {
                let inputs = self.tokenizer.tokenize_batch(texts);
                if inputs.len() != texts.len() {
                    return Err(InferenceError::Inference(format!(
                        "BERT tokenizer returned {} rows for {} texts",
                        inputs.len(),
                        texts.len()
                    )));
                }
                for input in &inputs {
                    report(self.input_counts(input))?;
                }
                self.encode_packed(&inputs, MAX_ENCODE_WORKING_SET_BYTES)
            }
        }
    }

    #[cfg(test)]
    fn encode_batch_packed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, InferenceError> {
        self.encode_batch_packed_capped(texts, MAX_ENCODE_WORKING_SET_BYTES)
    }

    #[cfg(test)]
    fn encode_batch_packed_capped(
        &self,
        texts: &[&str],
        cap: u64,
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        self.encode_packed(&self.tokenizer.tokenize_batch(texts), cap)
    }

    fn encode_packed(
        &self,
        tokenized: &[TokenizedInput],
        cap: u64,
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        let mut outputs = Vec::with_capacity(tokenized.len());
        let mut start = 0;
        while start < tokenized.len() {
            let mut total = self.usable_len(&tokenized[start]);
            let mut max_seq_len = total;
            check_packed_encode_working_set(Some(total), max_seq_len, &self.config, cap)?;
            let mut end = start + 1;
            while end < tokenized.len() {
                let len = self.usable_len(&tokenized[end]);
                let next_max = max_seq_len.max(len);
                let Some(next_total) = total.checked_add(len) else {
                    break;
                };
                let bytes =
                    packed_encode_working_set_bytes(Some(next_total), next_max, &self.config);
                if !within_working_set_cap(bytes, cap) {
                    break;
                }
                total = next_total;
                max_seq_len = next_max;
                end += 1;
            }
            self.encode_packed_chunk(&tokenized[start..end], total, &mut outputs)?;
            start = end;
        }
        Ok(outputs)
    }

    fn encode_packed_chunk(
        &self,
        tokenized: &[TokenizedInput],
        total: usize,
        outputs: &mut Vec<Vec<f32>>,
    ) -> Result<(), InferenceError> {
        let hidden_size = self.config.hidden_size;
        let mut cu_seqlens = Vec::with_capacity(tokenized.len() + 1);
        let mut input_ids = Vec::with_capacity(total);
        let mut token_type_ids = Vec::with_capacity(total);
        cu_seqlens.push(0);
        for input in tokenized {
            let real = self.usable_len(input);
            input_ids.extend_from_slice(&input.input_ids[..real]);
            token_type_ids.extend_from_slice(&input.token_type_ids[..real]);
            cu_seqlens.push(input_ids.len());
        }

        if let Some(pass) = cls_terminal::select(self.pooling, tokenized, &cu_seqlens, || {
            cls_terminal::identified(self)
        }) {
            let cls_terminal::ClsRows(rows) =
                self.packed_layers(&input_ids, &token_type_ids, &cu_seqlens, pass);
            for (row, input) in rows.chunks_exact(hidden_size).zip(tokenized) {
                outputs.push(self.pool(row, &input.attention_mask[..1], 1)?);
            }
            return Ok(());
        }
        let hidden = self.forward_batch(&input_ids, &token_type_ids, &cu_seqlens, &NoopLoraHook);

        for (input, pair) in tokenized.iter().zip(cu_seqlens.windows(2)) {
            let rows = &hidden[pair[0] * hidden_size..pair[1] * hidden_size];
            let mask = &input.attention_mask[..pair[1] - pair[0]];
            outputs.push(self.pool(rows, mask, mask.len())?);
        }

        Ok(())
    }

    fn pool(
        &self,
        hidden_states: &[f32],
        attention_mask: &[u32],
        seq_len: usize,
    ) -> Result<Vec<f32>, InferenceError> {
        let mut pooled = pool_hidden_states(
            self.pooling,
            hidden_states,
            attention_mask,
            seq_len,
            self.config.hidden_size,
        );
        normalize_embedding(&mut pooled, self.normalization)?;
        Ok(pooled)
    }

    /// Number of real tokens backed by position embeddings.
    pub(crate) fn usable_len(&self, input: &TokenizedInput) -> usize {
        input.real_length.min(self.config.max_positions())
    }

    /// Forward pass for a pre-tokenized input.
    pub(crate) fn forward_tokenized(
        &self,
        input: &TokenizedInput,
        buffers: &mut AttentionBuffers,
    ) -> Vec<f32> {
        self.forward_tokenized_with_hook(input, buffers, &NoopLoraHook)
    }

    /// Hook-aware forward pass for a pre-tokenized input; used by `CrossEncoderModel`.
    pub(crate) fn forward_tokenized_with_hook(
        &self,
        input: &TokenizedInput,
        buffers: &mut AttentionBuffers,
        lora: &dyn LoraHook,
    ) -> Vec<f32> {
        let seq_len = self.usable_len(input);
        // `lora` here is caller-supplied and may be a real adapter (see
        // `CrossEncoderModel::score_with_hook`). The FFN fast path (#675) is
        // still taken here: `LoraHook::apply` only ever adds a delta that
        // depends on the pre-FFN hidden state, not on the bias-add's output,
        // so doing the adapter add-in before the fused bias+GELU pass gives
        // the same value as adding it in between, up to floating-point
        // summation-order rounding (f32 addition is not associative, so this
        // is a reassociation, not an exact-value guarantee). See
        // `forward_with_hook`'s doc comment for why that reassociation is
        // accepted here.
        self.forward_with_hook(
            &input.input_ids[..seq_len],
            &input.attention_mask[..seq_len],
            &input.token_type_ids[..seq_len],
            buffers,
            lora,
        )
    }

    /// Hook-aware internal full transformer forward pass.
    ///
    /// The FFN intermediate stage always uses the fused `add_bias_gelu_erf`
    /// kernel (#675) instead of separate `add_bias`/`gelu` passes, including
    /// when a real `lora` adapter is active: `LoraHook::apply` only adds
    /// `scale * B @ (A @ x)` into the buffer, a delta that depends on the
    /// pre-FFN hidden state (`x`) rather than on the bias-add's output, so it
    /// can be applied before the fused bias+GELU pass instead of between the
    /// bias-add and GELU as before.
    ///
    /// This reorder changes floating-point summation order. Adding the bias
    /// then the delta, versus adding the delta then the bias, is not
    /// guaranteed to produce a bit-identical result, because f32 addition is
    /// not associative (this can matter under extreme cancellation, e.g.
    /// terms differing by many orders of magnitude). We accept this as a
    /// reassociation, not a bit-exact equivalence, for these reasons:
    ///
    /// - Real BERT FFN pre-activations are O(10-100) with O(1) biases and
    ///   small LoRA deltas, well outside any cancellation regime.
    /// - There is no exact-output consumer on this adapter path.
    /// - The `embed_parity_vs_hf` test empirically confirms parity against
    ///   the reference implementation (cosine similarity at least 0.9998) on
    ///   every shipping BERT-family model.
    /// - lattice's SIMD kernels already reassociate f32 sums routinely
    ///   elsewhere in this crate.
    fn forward_with_hook(
        &self,
        input_ids: &[u32],
        attention_mask: &[u32],
        token_type_ids: &[u32],
        buffers: &mut AttentionBuffers,
        lora: &dyn LoraHook,
    ) -> Vec<f32> {
        let hidden_size = self.config.hidden_size;
        let intermediate_size = self.config.intermediate_size;
        let seq_len = input_ids.len();
        let used_hidden = seq_len * hidden_size;

        debug_assert!(seq_len <= self.config.max_positions());
        debug_assert_eq!(attention_mask.len(), seq_len);
        debug_assert_eq!(token_type_ids.len(), seq_len);

        let mut hidden = vec![0.0f32; used_hidden];

        for i in 0..seq_len {
            let tok_id = input_ids[i] as usize;
            let typ_id = token_type_ids[i] as usize;
            let pos_id = i + self.config.position_offset;

            debug_assert!(tok_id < self.weights.word_embeddings.rows);
            debug_assert!(typ_id < self.weights.token_type_embeddings.rows);
            debug_assert!(pos_id < self.weights.position_embeddings.rows);

            let tok_row = &self.weights.word_embeddings.data
                [tok_id * hidden_size..(tok_id + 1) * hidden_size];
            let pos_row = &self.weights.position_embeddings.data
                [pos_id * hidden_size..(pos_id + 1) * hidden_size];
            let typ_row = &self.weights.token_type_embeddings.data
                [typ_id * hidden_size..(typ_id + 1) * hidden_size];
            let out_row = &mut hidden[i * hidden_size..(i + 1) * hidden_size];

            for d in 0..hidden_size {
                out_row[d] = tok_row[d] + pos_row[d] + typ_row[d];
            }
        }

        layer_norm(
            &mut hidden,
            self.weights.embedding_layer_norm_weight.data,
            self.weights.embedding_layer_norm_bias.data,
            hidden_size,
            self.config.layer_norm_eps,
        );

        let mut q8_scratch = Q8ProjectionScratch::default();
        for layer_idx in 0..self.config.num_hidden_layers {
            let layer = &self.weights.layers[layer_idx];
            let fused = &self.fused_qkv[layer_idx];
            let copies = self.projection_copies_for(layer_idx, seq_len);
            let [intermediate_weight, output_weight] =
                self.feed_forward_weights(layer_idx, seq_len);

            lattice_compute::__internal::multi_head_attention_in_place(
                &hidden,
                &bert_attention_projections(layer),
                &fused.weight,
                &fused.bias,
                copies.map(|layer| &layer.attn_output),
                attention_mask,
                seq_len,
                hidden_size,
                self.config.num_attention_heads,
                self.config.head_dim(),
                buffers,
                lora,
                layer_idx,
            );

            {
                let temp = &buffers.temp[..used_hidden];
                residual_add_layer_norm(
                    &mut hidden,
                    temp,
                    layer.attn_layer_norm_weight.data,
                    layer.attn_layer_norm_bias.data,
                    hidden_size,
                    self.config.layer_norm_eps,
                );
            }

            let used_intermediate = seq_len * intermediate_size;
            {
                let ffn_intermediate = &mut buffers.ffn_intermediate[..used_intermediate];
                project(
                    intermediate_weight,
                    &hidden,
                    ffn_intermediate,
                    seq_len,
                    hidden_size,
                    intermediate_size,
                    &mut q8_scratch,
                );
                // #675: adapter add-in before the fused bias+GELU pass (see
                // `forward_with_hook`'s doc comment for the accepted
                // f32-reassociation argument versus the previous
                // add_bias-then-adapter-then-gelu ordering). Extracted into
                // `apply_ffn_intermediate_lora_and_activation` so this
                // ordering can be unit-tested directly, without a model
                // (see that function's doc comment).
                apply_ffn_intermediate_lora_and_activation(
                    lora,
                    layer_idx,
                    &hidden,
                    ffn_intermediate,
                    layer.ffn_intermediate_bias.data,
                    hidden_size,
                    intermediate_size,
                );
            }

            {
                let ffn_intermediate = &buffers.ffn_intermediate[..used_intermediate];
                let temp = &mut buffers.temp[..used_hidden];
                project(
                    output_weight,
                    ffn_intermediate,
                    temp,
                    seq_len,
                    intermediate_size,
                    hidden_size,
                    &mut q8_scratch,
                );
                add_bias(temp, layer.ffn_output_bias.data, hidden_size);
                apply_lora_rows(
                    lora,
                    layer_idx,
                    "ffn_output",
                    ffn_intermediate,
                    temp,
                    intermediate_size,
                    hidden_size,
                );
                let temp = &buffers.temp[..used_hidden];
                residual_add_layer_norm(
                    &mut hidden,
                    temp,
                    layer.ffn_layer_norm_weight.data,
                    layer.ffn_layer_norm_bias.data,
                    hidden_size,
                    self.config.layer_norm_eps,
                );
            }
        }

        hidden
    }

    /// Fused batched forward pass over a packed (padding-free) row layout (#677).
    ///
    /// `input_ids`/`token_type_ids` are the concatenation of every sequence's REAL
    /// tokens, with no padding rows anywhere; `cu_seqlens` (length `batch + 1`,
    /// `cu_seqlens[0] == 0`) gives the cumulative row offsets, so sequence `b`
    /// occupies rows `cu_seqlens[b]..cu_seqlens[b + 1]`. Returns a flat
    /// `[total, hidden_size]` hidden-state tensor (`total == cu_seqlens[batch]`);
    /// callers slice out each sequence's `cu_seqlens[b]..cu_seqlens[b + 1]` region
    /// and pool it individually.
    fn forward_batch(
        &self,
        input_ids: &[u32],
        token_type_ids: &[u32],
        cu_seqlens: &[usize],
        lora: &dyn LoraHook,
    ) -> Vec<f32> {
        self.packed_layers(input_ids, token_type_ids, cu_seqlens, lora)
    }

    fn packed_layers<P: PackedPass>(
        &self,
        input_ids: &[u32],
        token_type_ids: &[u32],
        cu_seqlens: &[usize],
        pass: P,
    ) -> P::Output {
        let lora = pass.hook();
        let hidden_size = self.config.hidden_size;
        let intermediate_size = self.config.intermediate_size;
        let num_heads = self.config.num_attention_heads;
        let head_dim = self.config.head_dim();

        debug_assert!(!cu_seqlens.is_empty());
        debug_assert_eq!(cu_seqlens[0], 0);
        let batch = cu_seqlens.len() - 1;
        let total = cu_seqlens[batch];

        debug_assert_eq!(input_ids.len(), total);
        debug_assert_eq!(token_type_ids.len(), total);

        let used_hidden = total * hidden_size;
        let used_intermediate = total * intermediate_size;

        let mut hidden = vec![0.0f32; used_hidden];

        // Embedding lookup: position id resets to `i` (the in-sequence index, plus
        // the config's position offset) for every sequence `b`, derived from
        // `cu_seqlens` rather than a uniform stride -- the one correctness-critical
        // detail carried over from the pre-#677 padded path's flattening. Callers
        // (`encode_packed_chunk`) are responsible for capping each sequence's real
        // length at `max_positions()` before building `cu_seqlens`/`input_ids`.
        for b in 0..batch {
            let start = cu_seqlens[b];
            let end = cu_seqlens[b + 1];
            for (i, row) in (start..end).enumerate() {
                let tok_id = input_ids[row] as usize;
                let typ_id = token_type_ids[row] as usize;
                let pos_id = i + self.config.position_offset;

                debug_assert!(tok_id < self.weights.word_embeddings.rows);
                debug_assert!(typ_id < self.weights.token_type_embeddings.rows);
                debug_assert!(pos_id < self.weights.position_embeddings.rows);

                let tok_row = &self.weights.word_embeddings.data
                    [tok_id * hidden_size..(tok_id + 1) * hidden_size];
                let pos_row = &self.weights.position_embeddings.data
                    [pos_id * hidden_size..(pos_id + 1) * hidden_size];
                let typ_row = &self.weights.token_type_embeddings.data
                    [typ_id * hidden_size..(typ_id + 1) * hidden_size];
                let out_row = &mut hidden[row * hidden_size..(row + 1) * hidden_size];

                for d in 0..hidden_size {
                    out_row[d] = tok_row[d] + pos_row[d] + typ_row[d];
                }
            }
        }

        // Embedding LayerNorm: one call over every row in the batch -- unchanged,
        // row-count-generic kernel (lattice_compute::forward::cpu::layer_norm).
        layer_norm(
            &mut hidden,
            self.weights.embedding_layer_norm_weight.data,
            self.weights.embedding_layer_norm_bias.data,
            hidden_size,
            self.config.layer_norm_eps,
        );

        // The FFN reuses QKV and concat.
        let mut work = vec![0.0f32; (4 * used_hidden).max(used_intermediate)];
        let mut temp = vec![0.0f32; used_hidden];
        let max_seq_len = cu_seqlens
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .max()
            .unwrap_or(0);
        // On macOS the strided path reads Q, K and V in place and never touches
        // the per-head copy scratch, so those four stay empty there.
        let copy_len = |len: usize| if cfg!(target_os = "macos") { 0 } else { len };
        let mut q_head = vec![0.0f32; copy_len(max_seq_len * head_dim)];
        let mut k_head = vec![0.0f32; copy_len(max_seq_len * head_dim)];
        let mut v_all_t = vec![0.0f32; copy_len(hidden_size * max_seq_len)];
        let mut scores_head = vec![0.0f32; max_seq_len * max_seq_len];
        let mut context_head = vec![0.0f32; copy_len(max_seq_len * head_dim)];

        let mut q8_scratch = Q8ProjectionScratch::default();
        for layer_idx in 0..self.config.num_hidden_layers {
            let layer = &self.weights.layers[layer_idx];
            let fused = &self.fused_qkv[layer_idx];
            let copies = self.projection_copies_for(layer_idx, total);
            let [intermediate_weight, output_weight] = self.feed_forward_weights(layer_idx, total);

            let (qkv, concat) = work[..4 * used_hidden].split_at_mut(3 * used_hidden);
            lattice_compute::__internal::multi_head_attention_batched_fused_qkv(
                &hidden,
                &bert_attention_projections(layer),
                &fused.weight,
                &fused.bias,
                copies.map(|layer| &layer.attn_output),
                cu_seqlens,
                hidden_size,
                num_heads,
                head_dim,
                qkv,
                concat,
                &mut temp,
                &mut q_head,
                &mut k_head,
                &mut v_all_t,
                &mut scores_head,
                &mut context_head,
                lora,
                layer_idx,
            );

            residual_add_layer_norm(
                &mut hidden,
                &temp,
                layer.attn_layer_norm_weight.data,
                layer.attn_layer_norm_bias.data,
                hidden_size,
                self.config.layer_norm_eps,
            );

            let (total, used_intermediate) =
                if pass.compact() && layer_idx + 1 == self.config.num_hidden_layers {
                    cls_terminal::gather(&mut hidden, cu_seqlens, hidden_size);
                    temp.truncate(hidden.len());
                    (batch, batch * intermediate_size)
                } else {
                    (total, used_intermediate)
                };

            let intermediate = &mut work[..used_intermediate];
            project(
                intermediate_weight,
                &hidden,
                intermediate,
                total,
                hidden_size,
                intermediate_size,
                &mut q8_scratch,
            );
            // #675: route through the shared `apply_ffn_intermediate_lora_and_activation`
            // helper so this batched path and `forward_with_hook` cannot drift.
            // `encode_batch` only ever supplies `NoopLoraHook`, so the adapter
            // add-in is a no-op here and this stays a direct swap for the old
            // add_bias + gelu pair.
            apply_ffn_intermediate_lora_and_activation(
                lora,
                layer_idx,
                &hidden,
                intermediate,
                layer.ffn_intermediate_bias.data,
                hidden_size,
                intermediate_size,
            );

            project(
                output_weight,
                intermediate,
                &mut temp,
                total,
                intermediate_size,
                hidden_size,
                &mut q8_scratch,
            );
            add_bias(&mut temp, layer.ffn_output_bias.data, hidden_size);
            apply_lora_rows(
                lora,
                layer_idx,
                "ffn_output",
                intermediate,
                &mut temp,
                intermediate_size,
                hidden_size,
            );
            residual_add_layer_norm(
                &mut hidden,
                &temp,
                layer.ffn_layer_norm_weight.data,
                layer.ffn_layer_norm_bias.data,
                hidden_size,
                self.config.layer_norm_eps,
            );
        }

        pass.finish(hidden)
    }

    /// Pre-#677 padded batched-encode pipeline, preserved as a test-only reference.
    ///
    /// Rebuilds the `batch * seq_len` padded tensor `encode_batch` used to build
    /// before the packed/varlen rewrite, and runs it through
    /// [`forward_batch_padded_reference`](Self::forward_batch_padded_reference).
    /// Exists solely so the parity test has an independently-computed ground truth
    /// that does not share code with the packed production path.
    #[cfg(test)]
    fn encode_batch_padded_reference(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        let tokenized = self.tokenizer.tokenize_batch(texts);
        let batch = tokenized.len();
        let hidden_size = self.config.hidden_size;

        let seq_len = tokenized
            .iter()
            .map(|input| input.input_ids.len())
            .max()
            .unwrap_or(2)
            .max(1);

        let rows = batch * seq_len;
        let mut input_ids = Vec::with_capacity(rows);
        let mut attention_mask = Vec::with_capacity(rows);
        let mut token_type_ids = Vec::with_capacity(rows);
        for input in &tokenized {
            let real = input.input_ids.len();
            input_ids.extend_from_slice(&input.input_ids);
            input_ids.extend(std::iter::repeat_n(0u32, seq_len - real));
            attention_mask.extend_from_slice(&input.attention_mask);
            attention_mask.extend(std::iter::repeat_n(0u32, seq_len - real));
            token_type_ids.extend_from_slice(&input.token_type_ids);
            token_type_ids.extend(std::iter::repeat_n(0u32, seq_len - real));
        }

        let hidden = self.forward_batch_padded_reference(
            &input_ids,
            &attention_mask,
            &token_type_ids,
            batch,
            seq_len,
            &NoopLoraHook,
        );

        let mut outputs = Vec::with_capacity(batch);
        for b in 0..batch {
            let off = b * seq_len * hidden_size;
            let hidden_b = &hidden[off..off + seq_len * hidden_size];
            let mask_b = &attention_mask[b * seq_len..(b + 1) * seq_len];
            outputs.push(self.pool(hidden_b, mask_b, seq_len).unwrap());
        }

        outputs
    }

    /// Pre-#677 padded batched forward pass, preserved as a test-only reference.
    ///
    /// This is [`Self::forward_batch`] as it existed before the packed/varlen
    /// rewrite: `input_ids`/`attention_mask`/`token_type_ids` are flat
    /// `batch * seq_len` arrays (row `b * seq_len + i` is token `i` of sequence
    /// `b`), every sequence padded to the same `seq_len`. It exists solely to give
    /// the parity test an independent ground truth for the packed production path,
    /// computed through a genuinely different (not just relabeled) code path.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn forward_batch_padded_reference(
        &self,
        input_ids: &[u32],
        attention_mask: &[u32],
        token_type_ids: &[u32],
        batch: usize,
        padded_seq_len: usize,
        lora: &dyn LoraHook,
    ) -> Vec<f32> {
        use crate::bert::padded_reference::multi_head_attention_batched_padded_reference;

        let hidden_size = self.config.hidden_size;
        let intermediate_size = self.config.intermediate_size;
        let num_heads = self.config.num_attention_heads;
        let head_dim = self.config.head_dim();

        debug_assert_eq!(input_ids.len(), batch * padded_seq_len);
        debug_assert_eq!(attention_mask.len(), batch * padded_seq_len);
        debug_assert_eq!(token_type_ids.len(), batch * padded_seq_len);

        let seq_len = padded_seq_len.min(self.config.max_positions());
        let rows = batch * seq_len;

        let used_hidden = rows * hidden_size;
        let used_intermediate = rows * intermediate_size;

        let mut hidden = vec![0.0f32; used_hidden];

        for b in 0..batch {
            let src_offset = b * padded_seq_len;
            let dst_offset = b * seq_len;
            for i in 0..seq_len {
                let src_row = src_offset + i;
                let dst_row = dst_offset + i;
                let tok_id = input_ids[src_row] as usize;
                let typ_id = token_type_ids[src_row] as usize;
                let pos_id = i + self.config.position_offset;

                let tok_row = &self.weights.word_embeddings.data
                    [tok_id * hidden_size..(tok_id + 1) * hidden_size];
                let pos_row = &self.weights.position_embeddings.data
                    [pos_id * hidden_size..(pos_id + 1) * hidden_size];
                let typ_row = &self.weights.token_type_embeddings.data
                    [typ_id * hidden_size..(typ_id + 1) * hidden_size];
                let out_row = &mut hidden[dst_row * hidden_size..(dst_row + 1) * hidden_size];

                for d in 0..hidden_size {
                    out_row[d] = tok_row[d] + pos_row[d] + typ_row[d];
                }
            }
        }

        layer_norm(
            &mut hidden,
            self.weights.embedding_layer_norm_weight.data,
            self.weights.embedding_layer_norm_bias.data,
            hidden_size,
            self.config.layer_norm_eps,
        );

        let attention_mask_clamped: Vec<u32>;
        let attention_mask: &[u32] = if seq_len == padded_seq_len {
            attention_mask
        } else {
            attention_mask_clamped = (0..batch)
                .flat_map(|b| {
                    let off = b * padded_seq_len;
                    attention_mask[off..off + seq_len].iter().copied()
                })
                .collect();
            &attention_mask_clamped
        };

        let mut q = vec![0.0f32; used_hidden];
        let mut k = vec![0.0f32; used_hidden];
        let mut v = vec![0.0f32; used_hidden];
        let mut qkv = vec![0.0f32; used_hidden * 3];
        let mut concat = vec![0.0f32; used_hidden];
        let mut attn_out = vec![0.0f32; used_hidden];
        let mut ffn_intermediate = vec![0.0f32; used_intermediate];
        let mut temp = vec![0.0f32; used_hidden];

        for layer_idx in 0..self.config.num_hidden_layers {
            let layer = &self.weights.layers[layer_idx];
            let fused = &self.fused_qkv[layer_idx];

            multi_head_attention_batched_padded_reference(
                &hidden,
                layer,
                &fused.weight,
                &fused.bias,
                attention_mask,
                batch,
                seq_len,
                hidden_size,
                num_heads,
                head_dim,
                &mut q,
                &mut k,
                &mut v,
                &mut qkv,
                &mut concat,
                &mut attn_out,
                lora,
                layer_idx,
            );

            residual_add_layer_norm(
                &mut hidden,
                &attn_out,
                layer.attn_layer_norm_weight.data,
                layer.attn_layer_norm_bias.data,
                hidden_size,
                self.config.layer_norm_eps,
            );

            matmul_bt(
                &hidden,
                layer.ffn_intermediate_weight.data,
                &mut ffn_intermediate,
                rows,
                hidden_size,
                intermediate_size,
            );
            apply_ffn_intermediate_lora_and_activation(
                lora,
                layer_idx,
                &hidden,
                &mut ffn_intermediate,
                layer.ffn_intermediate_bias.data,
                hidden_size,
                intermediate_size,
            );

            matmul_bt(
                &ffn_intermediate,
                layer.ffn_output_weight.data,
                &mut temp,
                rows,
                intermediate_size,
                hidden_size,
            );
            add_bias(&mut temp, layer.ffn_output_bias.data, hidden_size);
            apply_lora_rows(
                lora,
                layer_idx,
                "ffn_output",
                &ffn_intermediate,
                &mut temp,
                intermediate_size,
                hidden_size,
            );
            residual_add_layer_norm(
                &mut hidden,
                &temp,
                layer.ffn_layer_norm_weight.data,
                layer.ffn_layer_norm_bias.data,
                hidden_size,
                self.config.layer_norm_eps,
            );
        }

        hidden
    }
}

/// Apply the `"ffn_intermediate"` LoRA adapter delta, then the fused
/// bias+GELU pass, in that order (#675).
///
/// Extracted out of `BertModel::forward_with_hook` as a free function so the
/// ordering invariant it encodes (the adapter delta must land before GELU,
/// not after) can be unit-tested directly against small synthetic buffers,
/// without needing a full model
/// (`test_ffn_intermediate_stage_lora_delta_lands_before_gelu`). The
/// model-backed `test_ffn_intermediate_lora_delta_lands_before_gelu` test
/// covers the same invariant end to end through a real `BertModel`, gated
/// behind `LATTICE_INFERENCE_MODEL_DIR` since it needs a downloaded model.
fn apply_ffn_intermediate_lora_and_activation(
    lora: &dyn LoraHook,
    layer_idx: usize,
    hidden: &[f32],
    ffn_intermediate: &mut [f32],
    bias: &[f32],
    hidden_size: usize,
    intermediate_size: usize,
) {
    apply_lora_rows(
        lora,
        layer_idx,
        "ffn_intermediate",
        hidden,
        ffn_intermediate,
        hidden_size,
        intermediate_size,
    );
    add_bias_gelu_erf(ffn_intermediate, bias, intermediate_size);
}

/// Managed models whose `config.json` changes how the weights are read: a
/// RoBERTa-family checkpoint numbers positions from `pad_token_id + 1`, which only
/// its config states. The cache holds the weights and tokenizer, so these also
/// fetch the pinned config. Other managed models load without one.
const CONFIG_REQUIRED_MODELS: [&str; 1] = ["multilingual-e5-base"];

/// Cache directory of a managed model, with its pinned `config.json` when the
/// model needs one to load correctly. A `config.json` already in the directory
/// is read by the load, so it must match its pin for every managed model.
pub(crate) fn ensure_pretrained_dir(
    model_name: &str,
) -> Result<std::path::PathBuf, InferenceError> {
    let cache_dir = lattice_model_io::default_cache_dir()?;
    let model_dir = ensure_model_files(model_name, &cache_dir)?;
    let canonical = model_dir.file_name().and_then(|name| name.to_str());
    if canonical.is_some_and(|name| CONFIG_REQUIRED_MODELS.contains(&name)) {
        lattice_model_io::download::materialize_pinned_config(model_name, &cache_dir)?;
    } else {
        lattice_model_io::download::verify_pinned_config(model_name, &cache_dir)?;
    }
    Ok(model_dir)
}

/// Whether a managed directory's checksum entry pins `vocab.txt`. Such a
/// directory loads that file alone: a `tokenizer.json` beside it is not
/// verified by the download path, so it is not read.
fn pins_wordpiece_vocab(dir: &Path) -> bool {
    lattice_model_io::download::pinned_tokenizer_filename(dir) == Some("vocab.txt")
}

fn parse_config_json_if_present(path: &Path) -> Result<Option<BertConfig>, InferenceError> {
    if !path.exists() {
        return Ok(None);
    }

    let text = fs::read_to_string(path)?;
    BertConfig::from_json_str(&text).map(Some)
}

/// Infer the standalone encoder geometry for a two-file BERT checkpoint.
#[doc(hidden)]
pub fn infer_config_from_safetensors(file: &SafetensorsFile) -> Result<BertConfig, InferenceError> {
    let word_shape = file
        .tensor_shape("embeddings.word_embeddings.weight")
        .ok_or_else(|| InferenceError::MissingTensor("embeddings.word_embeddings.weight".into()))?;
    let pos_shape = file
        .tensor_shape("embeddings.position_embeddings.weight")
        .ok_or_else(|| {
            InferenceError::MissingTensor("embeddings.position_embeddings.weight".into())
        })?;
    let type_shape = file
        .tensor_shape("embeddings.token_type_embeddings.weight")
        .ok_or_else(|| {
            InferenceError::MissingTensor("embeddings.token_type_embeddings.weight".into())
        })?;
    let inter_shape = file
        .tensor_shape("encoder.layer.0.intermediate.dense.weight")
        .ok_or_else(|| {
            InferenceError::MissingTensor("encoder.layer.0.intermediate.dense.weight".into())
        })?;

    if word_shape.len() != 2
        || pos_shape.len() != 2
        || type_shape.len() != 2
        || inter_shape.len() != 2
    {
        return Err(InferenceError::Inference(
            "unable to infer config from malformed tensor shapes".into(),
        ));
    }

    let mut max_layer = None::<usize>;
    for name in file.tensor_names() {
        if let Some(rest) = name.strip_prefix("encoder.layer.")
            && let Some(index_str) = rest.split('.').next()
            && let Ok(index) = index_str.parse::<usize>()
        {
            max_layer = Some(max_layer.map_or(index, |curr| curr.max(index)));
        }
    }

    let max_layer = max_layer
        .ok_or_else(|| InferenceError::Inference("failed to infer number of layers".into()))?;
    let num_hidden_layers = max_layer.checked_add(1).ok_or_else(|| {
        InferenceError::Inference(format!(
            "inferred BERT layer index {max_layer} overflows layer count"
        ))
    })?;
    let hidden_size = word_shape[1];
    let num_attention_heads = infer_num_attention_heads(hidden_size)?;

    let config = BertConfig {
        vocab_size: word_shape[0],
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        intermediate_size: inter_shape[0],
        max_position_embeddings: pos_shape[0],
        type_vocab_size: type_shape[0],
        layer_norm_eps: 1e-12,
        position_offset: 0,
    };
    config.validate().map_err(|error| match error {
        InferenceError::Inference(message) => InferenceError::Inference(format!(
            "invalid BERT config inferred from safetensors: {message}"
        )),
        other => other,
    })?;
    Ok(config)
}

fn infer_num_attention_heads(hidden_size: usize) -> Result<usize, InferenceError> {
    match hidden_size {
        384 => Ok(12),
        768 => Ok(12),
        1024 => Ok(16),
        h if h % 64 == 0 => Ok(h / 64),
        h if h % 32 == 0 => Ok(h / 32),
        _ => Err(InferenceError::Inference(format!(
            "unable to infer num_attention_heads for hidden_size {hidden_size}"
        ))),
    }
}

/// `BertPooling` is `#[non_exhaustive]` and defined in `lattice-compute`, so this match needs
/// a wildcard arm and cannot fail to compile on a new variant;
/// `tests::bert_model_pool_has_an_arm_for_every_pooling_variant` fails instead.
fn pool_hidden_states(
    pooling: BertPooling,
    hidden_states: &[f32],
    attention_mask: &[u32],
    seq_len: usize,
    hidden_size: usize,
) -> Vec<f32> {
    match pooling {
        BertPooling::Mean => mean_pool(hidden_states, attention_mask, seq_len, hidden_size),
        BertPooling::CLS => cls_pool(hidden_states, seq_len, hidden_size),
        _ => mean_pool(hidden_states, attention_mask, seq_len, hidden_size),
    }
}

#[cfg(test)]
mod tests;
#[cfg(any(test, feature = "test-utils"))]
mod tokenization_probe;

mod cls_terminal;
#[cfg(test)]
mod cls_terminal_tests;
#[cfg(test)]
mod embedding_rows_tests;

#[cfg(test)]
mod managed_tokenizer_tests;

/// Checks the order of the two fields in the source declaration of `BertModel`.
#[cfg(test)]
mod drop_order_tests;

#[cfg(test)]
mod projection_copies_tests;
#[cfg(test)]
mod q8_feed_forward_tests;

#[cfg(test)]
mod padded_reference;
