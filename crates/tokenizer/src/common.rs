//! Shared tokenizer types, utilities, and auto-detection.
//!
//! This module contains the model-facing `TokenizedInput` representation,
//! the object-safe `Tokenizer` trait used by `BertModel`, a tiny JSON parser
//! used for dependency-free `tokenizer.json` loading, a thread-safe LRU cache,
//! and tokenizer auto-detection helpers.

use crate::bpe::{
    BpeTokenizer, VocabFormat,
    merge::{MergeRows, Ranks},
};
use crate::piece_table::{PieceRow, PieceTable};
use crate::sentencepiece::SentencePieceTokenizer;
use crate::wordpiece::WordPieceTokenizer;
use lattice_inference_core::InferenceError;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::hash::Hash;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// **Stable**: tokenized representation passed into model forward calls; field
/// layout is stable once `BertModel::encode` is stable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizedInput {
    /// Token IDs: tokenizer-specific special tokens plus the payload tokens,
    /// padded to the requested sequence length.
    pub input_ids: Vec<u32>,
    /// Attention mask: 1 for real tokens, 0 for padding.
    pub attention_mask: Vec<u32>,
    /// Token type IDs: all zeros for single-sequence encoding.
    pub token_type_ids: Vec<u32>,
    /// Number of real tokens before padding.
    pub real_length: usize,
    /// Number of tokens produced before any max-sequence-length truncation
    /// was applied. Equal to `real_length` when the tokenizer did not
    /// truncate; larger than `real_length` (and than `input_ids.len()`) when
    /// it did. Context-window admission checks must compare against this
    /// field, not `real_length`, since `real_length` can never exceed the
    /// tokenizer's own `max_seq_len` and so cannot signal an over-limit
    /// input when `max_seq_len <= max_position_embeddings`.
    pub pre_truncation_len: usize,
}

/// **Unstable**: token counts for one embedding input, measured on the sequence the
/// embedding model consumes.
///
/// Special tokens and any end-of-sequence token the model appends are counted. A
/// model-specific `embedding_token_counts` method fills this in from the tokenizer's
/// own pre-truncation length, so measuring costs no second tokenization pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingTokenCounts {
    /// Length of the sequence before any limit was applied.
    pub before_truncation: usize,
    /// Length of the sequence the model embeds. Never above `before_truncation`.
    pub embedded: usize,
}

/// **Stable**: object-safe tokenizer trait; concrete impls (`WordPieceTokenizer`,
/// `BpeTokenizer`, `SentencePieceTokenizer`) are boxed behind this.
pub trait Tokenizer: Send + Sync {
    /// Resolved single-sequence settings, or no authoritative declaration.
    /// Vocabulary and merge/piece data remain covered by consumed input bytes.
    fn embedding_settings(&self) -> Option<Vec<(String, TokenizerPolicyValue)>> {
        None
    }
    /// **Stable**: tokenize a single text, padded to the configured maximum.
    fn tokenize(&self, text: &str) -> TokenizedInput;

    /// **Stable**: tokenize a batch, padding to batch-local max.
    fn tokenize_batch(&self, texts: &[&str]) -> Vec<TokenizedInput>;

    /// **Stable**: token ID span, used for config validation: one more than the
    /// largest ID the tokenizer can emit. Sparse added-token IDs can make it larger
    /// than the number of vocabulary entries, which the `vocab_size` key of
    /// `embedding_settings` reports instead.
    fn vocab_size(&self) -> usize;

    /// **Stable**: configured maximum sequence length.
    fn max_seq_len(&self) -> usize;

    /// **Unstable**: a copy of this tokenizer whose maximum sequence length is
    /// `max_seq_len`, or `None` when the tokenizer cannot change its limit.
    ///
    /// The copy truncates as the original does at its own limit, closing special
    /// token included.
    fn with_max_seq_len_boxed(&self, max_seq_len: usize) -> Option<Box<dyn Tokenizer>> {
        let _ = max_seq_len;
        None
    }

    /// Whether this tokenizer supports BERT-style query/document pair encoding.
    ///
    /// Returns `false` by default; only `WordPieceTokenizer` overrides to `true`.
    fn supports_pair_tokenization(&self) -> bool {
        false
    }

    /// Encode a query/document pair as `[CLS] query [SEP] doc [SEP]` with token type IDs.
    ///
    /// `token_type_ids` are 0 for the query segment and 1 for the document segment.
    ///
    /// # Panics
    ///
    /// The default implementation panics.  Callers must check
    /// [`supports_pair_tokenization`](Self::supports_pair_tokenization) before
    /// calling this method.  Use [`try_tokenize_pair`](Self::try_tokenize_pair)
    /// to avoid the panic.
    fn tokenize_pair(&self, query: &str, document: &str) -> TokenizedInput {
        self.try_tokenize_pair(query, document)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Non-panicking variant of [`tokenize_pair`](Self::tokenize_pair).
    ///
    /// Returns [`InferenceError::Tokenizer`] when pair encoding is unsupported.
    /// Tokenizers that support pairs should override both methods.
    fn try_tokenize_pair(
        &self,
        query: &str,
        document: &str,
    ) -> Result<TokenizedInput, InferenceError> {
        let _ = (query, document);
        Err(InferenceError::Tokenizer(
            "tokenize_pair is not implemented for this tokenizer".into(),
        ))
    }

    /// **Stable**: decode token IDs back to text.
    ///
    /// Returns `None` for tokenizers that do not support detokenization —
    /// encoder-only embedding tokenizers (WordPiece/SentencePiece for
    /// BERT/BGE) have no generative decode use. Generative tokenizers
    /// (`BpeTokenizer`) override this with a real implementation.
    fn decode(&self, ids: &[u32]) -> Option<String> {
        let _ = ids;
        None
    }
}

/// Pad an ID sequence and explicit token type IDs to a fixed target length.
///
/// `pre_truncation_len` is the token count before any max-sequence-length
/// truncation the caller applied; it must be `>= ids.len()` before padding.
/// Required rather than defaulted so a construction site cannot silently omit
/// it and make the context-window admission guard unreachable (see
/// `TokenizedInput::pre_truncation_len`'s doc for why the guard depends on it).
pub(crate) fn pad_ids_with_token_types(
    mut ids: Vec<u32>,
    mut token_type_ids: Vec<u32>,
    pad_to: usize,
    pad_id: u32,
    pre_truncation_len: usize,
) -> TokenizedInput {
    let real_length = ids.len();
    assert_eq!(
        token_type_ids.len(),
        real_length,
        "token_type_ids length must match input_ids before padding"
    );
    let mut attention_mask = vec![1u32; real_length];
    ids.resize(pad_to, pad_id);
    attention_mask.resize(pad_to, 0);
    token_type_ids.resize(pad_to, 0);
    TokenizedInput {
        input_ids: ids,
        attention_mask,
        token_type_ids,
        real_length,
        pre_truncation_len,
    }
}

/// Pad an ID sequence to a fixed target length.
///
/// `pre_truncation_len` is the token count before any max-sequence-length
/// truncation the caller applied; it must be `>= ids.len()` before padding.
/// Required rather than defaulted so a construction site cannot silently omit
/// it and make the context-window admission guard unreachable (see
/// `TokenizedInput::pre_truncation_len`'s doc for why the guard depends on it).
pub(crate) fn pad_ids(
    mut ids: Vec<u32>,
    pad_to: usize,
    pad_id: u32,
    pre_truncation_len: usize,
) -> TokenizedInput {
    let real_length = ids.len();
    let mut attention_mask = vec![1u32; real_length];
    ids.resize(pad_to, pad_id);
    attention_mask.resize(pad_to, 0);
    let token_type_ids = vec![0u32; pad_to];

    TokenizedInput {
        input_ids: ids,
        attention_mask,
        token_type_ids,
        real_length,
        pre_truncation_len,
    }
}

pub(crate) fn push_eos_preserving_limit(ids: &mut Vec<u32>, eos_id: u32, max_seq_len: usize) {
    if max_seq_len == 0 {
        ids.clear();
        return;
    }

    if ids.len() >= max_seq_len {
        ids.truncate(max_seq_len - 1);
    }
    ids.push(eos_id);
}

/// Files the max-length inference reads, in priority order.
const LENGTH_FILES: [&str; 2] = ["tokenizer_config.json", "config.json"];

/// Length source for a directory whose verified inputs are its tokenizer file and an
/// optional `config.json`.
const CONFIG_LENGTH_FILE: [&str; 1] = ["config.json"];

/// Best-effort model max-length inference from the named files of `model_dir`.
fn infer_model_max_seq_len_with_inputs(
    model_dir: &Path,
    length_files: &[&str],
    default_value: usize,
    observe: &mut dyn FnMut(&str, &[u8]),
) -> usize {
    for path in length_files.iter().map(|name| model_dir.join(name)) {
        if !path.exists() {
            continue;
        }

        let Ok(bytes) = fs::read(&path) else {
            continue;
        };

        if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
            observe(name, &bytes);
        }

        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        let Ok(json) = parse_json(text) else {
            continue;
        };

        let keys = [
            &["model_max_length"][..],
            &["max_position_embeddings"][..],
            &["n_positions"][..],
            &["max_seq_len"][..],
            &["truncation", "max_length"][..],
        ];

        for path in keys {
            if let Some(value) = json_path(&json, path).and_then(JsonValue::as_u64)
                && let Some(value) = usable_positions(&json, path, value)
                && value > 0
            {
                // Cap at 2048 for embedding workloads. Models like Qwen3 advertise
                // 32K positions, but the tokenizer truncates input to this limit, so
                // the model embeds at most 2048 tokens however large the config value.
                // This is a fixed limit, not a buffer size: the Metal buffers follow
                // `ModelInferenceConfig::gpu_max_seq_len`, and a longer Metal forward
                // falls back to the CPU path.
                let capped = (value as usize).min(2048);
                return capped;
            }
        }
    }

    default_value
}

/// RoBERTa-family checkpoints number positions from `pad_token_id + 1`, so their
/// `max_position_embeddings` counts rows no token can use. This list mirrors the
/// one `lattice_arch::bert_config` applies to the forward pass.
const PADDING_OFFSET_MODEL_TYPES: [&str; 3] = ["xlm-roberta", "roberta", "camembert"];

fn usable_positions(json: &JsonValue, path: &[&str], value: u64) -> Option<u64> {
    let padding_offset = path == ["max_position_embeddings"]
        && json_path(json, &["model_type"])
            .and_then(JsonValue::as_str)
            .is_some_and(|model_type| PADDING_OFFSET_MODEL_TYPES.contains(&model_type));
    if !padding_offset {
        return Some(value);
    }
    let pad_token_id = json_path(json, &["pad_token_id"]).and_then(JsonValue::as_u64)?;
    value.checked_sub(pad_token_id.checked_add(1)?)
}

/// Exact auxiliary bytes consumed by tokenizer selection and cap resolution.
#[derive(Clone, Debug)]
pub struct ConsumedTokenizerInput {
    /// Stable filename role within the model directory.
    pub logical_identifier: String,
    /// Exact bytes supplied to the parser.
    pub bytes: Vec<u8>,
}

/// Exact inputs and selected interpretation of a successful tokenizer load.
#[derive(Clone, Debug)]
pub struct TokenizerLoadReport {
    /// Every successfully read tokenizer or length candidate, in actual read order.
    pub inputs: Vec<ConsumedTokenizerInput>,
    /// Selected tokenizer construction path.
    pub format: &'static str,
    /// Effective settings from the constructed tokenizer, after defaults and caps.
    pub settings: Vec<(String, TokenizerPolicyValue)>,
}

/// How a loaded tokenizer was built. The `_observed` loaders return it and keep no input bytes.
#[derive(Clone, Debug)]
pub struct TokenizerSelection {
    /// Selected tokenizer construction path.
    pub format: &'static str,
    /// Effective settings from the constructed tokenizer, after defaults and caps.
    pub settings: Vec<(String, TokenizerPolicyValue)>,
}

/// Neutral typed tokenizer settings without an architecture or hashing dependency.
#[derive(Clone, Debug, PartialEq)]
pub enum TokenizerPolicyValue {
    /// Boolean selector.
    Boolean(bool),
    /// Resolved count or token ID.
    Unsigned(u64),
    /// Explicit implementation/program selector.
    String(String),
    /// A resolved floating-point setting.
    F32(f32),
}

pub(crate) fn base_settings(
    max_seq_len: usize,
    entries: usize,
    program: &str,
) -> Vec<(String, TokenizerPolicyValue)> {
    use TokenizerPolicyValue as V;
    vec![
        ("max_seq_len".into(), V::Unsigned(max_seq_len as u64)),
        ("vocab_size".into(), V::Unsigned(entries as u64)),
        ("program".into(), V::String(program.into())),
    ]
}

pub(crate) fn report_id(
    settings: &mut Vec<(String, TokenizerPolicyValue)>,
    key: &str,
    id: Option<u32>,
) {
    settings.push((
        format!("{key}.present"),
        TokenizerPolicyValue::Boolean(id.is_some()),
    ));
    if let Some(id) = id {
        settings.push((
            format!("{key}.value"),
            TokenizerPolicyValue::Unsigned(u64::from(id)),
        ));
    }
}

pub(crate) fn report_tokens(
    settings: &mut Vec<(String, TokenizerPolicyValue)>,
    key: &str,
    tokens: &HashMap<String, u32>,
) {
    let mut tokens: Vec<_> = tokens.iter().collect();
    tokens.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    settings.push((
        format!("{key}.count"),
        TokenizerPolicyValue::Unsigned(tokens.len() as u64),
    ));
    for (index, (token, id)) in tokens.into_iter().enumerate() {
        settings.push((
            format!("{key}.{index}.text"),
            TokenizerPolicyValue::String(token.clone()),
        ));
        settings.push((
            format!("{key}.{index}.id"),
            TokenizerPolicyValue::Unsigned(u64::from(*id)),
        ));
    }
}

/// Load with exact consumed-input reporting, without reopening inputs for reporting.
pub fn load_tokenizer_with_report(
    model_dir: &Path,
) -> Result<(Box<dyn Tokenizer>, TokenizerLoadReport), InferenceError> {
    load_with_report(model_dir, false, &LENGTH_FILES)
}

/// **Unstable**: [`load_wordpiece_vocab`] with the same consumed-input
/// reporting as [`load_tokenizer_with_report`].
pub fn load_wordpiece_vocab_with_report(
    model_dir: &Path,
) -> Result<(Box<dyn Tokenizer>, TokenizerLoadReport), InferenceError> {
    load_with_report(model_dir, true, &LENGTH_FILES)
}

/// **Unstable**: [`load_tokenizer_capped_by_config`] with the same consumed-input
/// reporting as [`load_tokenizer_with_report`].
pub fn load_tokenizer_capped_by_config_with_report(
    model_dir: &Path,
    wordpiece_vocab_only: bool,
) -> Result<(Box<dyn Tokenizer>, TokenizerLoadReport), InferenceError> {
    load_with_report(model_dir, wordpiece_vocab_only, &CONFIG_LENGTH_FILE)
}

/// **Unstable**: [`load_tokenizer`] that shows `observe` the name and exact bytes of every
/// consumed input, in read order.
///
/// The bytes are freed as soon as they are parsed. [`load_tokenizer_with_report`] copies them
/// and keeps the copies, which for a multilingual `tokenizer.json` is many megabytes.
pub fn load_tokenizer_observed(
    model_dir: &Path,
    observe: &mut dyn FnMut(&str, &[u8]),
) -> Result<(Box<dyn Tokenizer>, TokenizerSelection), InferenceError> {
    load_observed(model_dir, false, &LENGTH_FILES, observe)
}

/// **Unstable**: [`load_tokenizer_capped_by_config`] that shows `observe` its inputs as
/// [`load_tokenizer_observed`] does.
pub fn load_tokenizer_capped_by_config_observed(
    model_dir: &Path,
    wordpiece_vocab_only: bool,
    observe: &mut dyn FnMut(&str, &[u8]),
) -> Result<(Box<dyn Tokenizer>, TokenizerSelection), InferenceError> {
    load_observed(
        model_dir,
        wordpiece_vocab_only,
        &CONFIG_LENGTH_FILE,
        observe,
    )
}

enum TokenizerFormat {
    WordPieceVocab,
    WordPieceJson,
    BpeJson,
    BpeVocab(VocabFormat),
    SentencePieceJson,
    SentencePieceModel,
}

impl TokenizerFormat {
    const fn name(self) -> &'static str {
        match self {
            Self::WordPieceVocab => "wordpiece-vocab-txt",
            Self::WordPieceJson => "wordpiece-json",
            Self::BpeJson => "bpe-json",
            Self::BpeVocab(VocabFormat::Json) => "bpe-vocab-json",
            Self::BpeVocab(VocabFormat::Text) => "bpe-vocab-txt",
            Self::SentencePieceJson => "sentencepiece-json",
            Self::SentencePieceModel => "sentencepiece-model",
        }
    }
}

type LoadedTokenizer = (Box<dyn Tokenizer>, TokenizerFormat);

fn load_with_report(
    model_dir: &Path,
    wordpiece_vocab_only: bool,
    length_files: &[&str],
) -> Result<(Box<dyn Tokenizer>, TokenizerLoadReport), InferenceError> {
    let mut inputs = Vec::new();
    let (tokenizer, TokenizerSelection { format, settings }) = load_observed(
        model_dir,
        wordpiece_vocab_only,
        length_files,
        &mut |name, bytes| {
            inputs.push(ConsumedTokenizerInput {
                logical_identifier: name.into(),
                bytes: bytes.to_vec(),
            });
        },
    )?;
    Ok((
        tokenizer,
        TokenizerLoadReport {
            inputs,
            format,
            settings,
        },
    ))
}

fn load_observed(
    model_dir: &Path,
    wordpiece_vocab_only: bool,
    length_files: &[&str],
    observe: &mut dyn FnMut(&str, &[u8]),
) -> Result<(Box<dyn Tokenizer>, TokenizerSelection), InferenceError> {
    let (tokenizer, format) =
        load_tokenizer_recording(model_dir, wordpiece_vocab_only, length_files, observe)?;
    let settings = tokenizer.embedding_settings().ok_or_else(|| {
        InferenceError::Tokenizer("loaded tokenizer has no effective-setting declaration".into())
    })?;
    let format = format.name();
    Ok((tokenizer, TokenizerSelection { format, settings }))
}

/// **Stable**: auto-detect and load a tokenizer from a model directory.
///
/// Priority order:
/// 1. `tokenizer.json`
/// 2. `vocab.json` + `merges.txt` or `vocab.txt` + `merges.txt`
/// 3. `vocab.txt`
/// 4. `tokenizer.model`
pub fn load_tokenizer(model_dir: &Path) -> Result<Box<dyn Tokenizer>, InferenceError> {
    load_tokenizer_recording(model_dir, false, &LENGTH_FILES, &mut |_, _| {})
        .map(|(tokenizer, _)| tokenizer)
}

/// **Unstable**: load `vocab.txt` from a model directory as a WordPiece
/// tokenizer, without reading any other tokenizer file in it.
///
/// For a directory whose verified tokenizer input is `vocab.txt`: a
/// `tokenizer.json` beside it, which [`load_tokenizer`] would prefer, is not
/// read. The sequence-length cap is resolved as [`load_tokenizer`] resolves it.
pub fn load_wordpiece_vocab(model_dir: &Path) -> Result<Box<dyn Tokenizer>, InferenceError> {
    load_tokenizer_recording(model_dir, true, &LENGTH_FILES, &mut |_, _| {})
        .map(|(tokenizer, _)| tokenizer)
}

/// **Unstable**: [`load_tokenizer`], or [`load_wordpiece_vocab`] when
/// `wordpiece_vocab_only` is set, with the sequence-length cap read from
/// `config.json` alone.
///
/// For a directory whose verified inputs are its tokenizer file and an optional
/// `config.json`: a `tokenizer_config.json` beside them is not read, so it cannot
/// change the length the tokenizer truncates to. Without a `config.json` the cap
/// is the default of 512 tokens.
pub fn load_tokenizer_capped_by_config(
    model_dir: &Path,
    wordpiece_vocab_only: bool,
) -> Result<Box<dyn Tokenizer>, InferenceError> {
    load_tokenizer_recording(
        model_dir,
        wordpiece_vocab_only,
        &CONFIG_LENGTH_FILE,
        &mut |_, _| {},
    )
    .map(|(tokenizer, _)| tokenizer)
}

pub(crate) fn read_text_file(path: &Path) -> Result<String, InferenceError> {
    fs::read_to_string(path)
        .map_err(|e| InferenceError::Tokenizer(format!("failed to read {}: {e}", path.display())))
}

fn load_tokenizer_recording(
    model_dir: &Path,
    wordpiece_vocab_only: bool,
    length_files: &[&str],
    observe: &mut dyn FnMut(&str, &[u8]),
) -> Result<LoadedTokenizer, InferenceError> {
    let read_text =
        |name: &str, observe: &mut dyn FnMut(&str, &[u8])| -> Result<String, InferenceError> {
            let text = read_text_file(&model_dir.join(name))?;
            observe(name, text.as_bytes());
            Ok(text)
        };
    let tokenizer_json = model_dir.join("tokenizer.json");
    let mut wordpiece_settings = Ok(());
    if !wordpiece_vocab_only && tokenizer_json.exists() {
        // The text is freed here, before the tokenizer is built.
        let json = parse_tokenizer_json(&read_text("tokenizer.json", observe)?)?;
        let model_type = tokenizer_type(&json.root).to_string();
        if model_type.is_empty() {
            // Older BERT files omit model.type. Only enforce these settings if
            // probing actually selects the WordPiece vocabulary.
            wordpiece_settings = WordPieceTokenizer::check_settings(&json.root);
        }
        let max_seq_len =
            infer_model_max_seq_len_with_inputs(model_dir, length_files, 512, observe);

        if let Some(loaded) = json_tokenizer(&model_type, json, max_seq_len)? {
            return Ok(loaded);
        }
        if !model_type.is_empty() {
            return Err(InferenceError::UnsupportedModel(format!(
                "unsupported tokenizer model type {model_type:?} in {}",
                tokenizer_json.display()
            )));
        }
        // Fall through to file-based probing when tokenizer.json is missing a model type.
    }

    let max_seq_len = infer_model_max_seq_len_with_inputs(model_dir, length_files, 512, observe);

    if !wordpiece_vocab_only && model_dir.join("merges.txt").exists() {
        for (name, format) in [
            ("vocab.json", VocabFormat::Json),
            ("vocab.txt", VocabFormat::Text),
        ] {
            if model_dir.join(name).exists() {
                let vocab = read_text(name, observe)?;
                let merges = read_text("merges.txt", observe)?;
                let tokenizer = BpeTokenizer::from_vocab_texts(&vocab, &merges, format)?;
                return Ok((
                    Box::new(tokenizer.into_limited(max_seq_len)),
                    TokenizerFormat::BpeVocab(format),
                ));
            }
        }
    }
    if wordpiece_vocab_only || model_dir.join("vocab.txt").exists() {
        wordpiece_settings?;
        let vocab = read_text("vocab.txt", observe)?;
        return Ok((
            Box::new(WordPieceTokenizer::from_str(&vocab)?.into_limited(max_seq_len)),
            TokenizerFormat::WordPieceVocab,
        ));
    }

    let tokenizer_model = model_dir.join("tokenizer.model");
    if tokenizer_model.exists() {
        let bytes = fs::read(&tokenizer_model).map_err(|e| {
            InferenceError::Tokenizer(format!("failed to read {}: {e}", tokenizer_model.display()))
        })?;
        observe("tokenizer.model", &bytes);
        return Ok((
            Box::new(SentencePieceTokenizer::from_model_bytes(&bytes)?.into_limited(max_seq_len)),
            TokenizerFormat::SentencePieceModel,
        ));
    }

    Err(InferenceError::ModelNotFound(format!(
        "no supported tokenizer files found in {}",
        model_dir.display()
    )))
}

/// **Unstable**: build a tokenizer directly from `tokenizer.json` text, without
/// touching the filesystem; signature may change as the from-bytes model
/// loading API matures.
///
/// This covers the primary (and by far most common) branch of
/// [`load_tokenizer`]'s auto-detection: models that ship a `tokenizer.json`.
/// The legacy fallback formats `load_tokenizer` also understands
/// (`vocab.json`+`merges.txt`, `vocab.txt`, `tokenizer.model`) are file-based
/// constructions with no in-memory equivalent here: a caller with only those
/// formats in hand cannot use this function.
///
/// `max_seq_len` is taken as an explicit parameter rather than inferred from
/// `tokenizer_config.json`/`config.json` (as `load_tokenizer` does via
/// `infer_model_max_seq_len_with_inputs`) because callers using this path already have
/// the model's config in hand (that is how they got here without a
/// filesystem) and can pass its `max_position_embeddings` directly.
pub fn tokenizer_from_json_str(
    tokenizer_json: &str,
    max_seq_len: usize,
) -> Result<Box<dyn Tokenizer>, InferenceError> {
    tokenizer_from_json_str_with_format(tokenizer_json, max_seq_len).map(|(tokenizer, _)| tokenizer)
}

/// Return the format selected by this parse along with the loaded tokenizer.
#[doc(hidden)]
pub fn tokenizer_from_json_str_with_format(
    tokenizer_json: &str,
    max_seq_len: usize,
) -> Result<(Box<dyn Tokenizer>, &'static str), InferenceError> {
    let json = parse_tokenizer_json(tokenizer_json)?;
    let model_type = tokenizer_type(&json.root).to_string();

    json_tokenizer(&model_type, json, max_seq_len)?
        .map(|(tokenizer, format)| (tokenizer, format.name()))
        .ok_or_else(|| {
            InferenceError::UnsupportedModel(format!(
                "unsupported or missing tokenizer model type {model_type:?} in tokenizer.json"
            ))
        })
}

fn tokenizer_type(root: &JsonValue) -> &str {
    json_path(root, &["model", "type"])
        .and_then(JsonValue::as_str)
        .unwrap_or("")
}

pub(super) fn check_pretokenizer(
    root: &JsonValue,
    check: impl FnOnce(&JsonValue) -> Result<(), String>,
) -> Result<(), InferenceError> {
    if let Some(step) = root.get("pre_tokenizer")
        && !matches!(step, JsonValue::Null)
        && let Err(reason) = check(step)
    {
        return Err(InferenceError::Tokenizer(format!(
            "tokenizer.json declares an unsupported {} pre_tokenizer ({reason})",
            match tokenizer_type(root) {
                "" => "WordPiece",
                kind => kind,
            }
        )));
    }
    Ok(())
}

pub(super) fn describe_pretokenizer(pt: &JsonValue) -> String {
    let pt_type = pt
        .get("type")
        .and_then(JsonValue::as_str)
        .unwrap_or("<untyped>");
    if pt_type == "ByteLevel" {
        let use_regex = pt
            .get("use_regex")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        return format!("ByteLevel{{use_regex:{use_regex}}}");
    }
    if pt_type == "Sequence" {
        let children = pt
            .get("pretokenizers")
            .and_then(JsonValue::as_array)
            .map(|children| {
                children
                    .iter()
                    .map(describe_pretokenizer)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        return format!("Sequence[{children}]");
    }
    pt_type.to_string()
}

pub(super) fn parse_typed_json(
    text: &str,
    expected: &str,
) -> Result<TokenizerJson, InferenceError> {
    let json = parse_tokenizer_json(text)?;
    let found = tokenizer_type(&json.root);
    let alias = expected == "Unigram" && found == "SentencePieceUnigram";
    if found != expected && !alias {
        return Err(InferenceError::Tokenizer(format!(
            "expected {expected} tokenizer.json model type, found {found:?}"
        )));
    }
    Ok(json)
}

fn json_tokenizer(
    model_type: &str,
    json: TokenizerJson,
    max_seq_len: usize,
) -> Result<Option<LoadedTokenizer>, InferenceError> {
    let loaded: LoadedTokenizer = match model_type {
        "WordPiece" => (
            Box::new(WordPieceTokenizer::from_json(&json.root)?.into_limited(max_seq_len)),
            TokenizerFormat::WordPieceJson,
        ),
        "BPE" => (
            Box::new(BpeTokenizer::from_json(&json.root)?.into_limited(max_seq_len)),
            TokenizerFormat::BpeJson,
        ),
        "Unigram" | "SentencePieceUnigram" => (
            Box::new(SentencePieceTokenizer::from_json(json)?.into_limited(max_seq_len)),
            TokenizerFormat::SentencePieceJson,
        ),
        _ => return Ok(None),
    };
    Ok(Some(loaded))
}

/// **Unstable**: internal JSON representation for tokenizer metadata parsing;
/// not intended for direct use outside this crate.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub(super) fn setting_value(&self) -> String {
        match self {
            Self::Null => "null".into(),
            Self::Bool(value) => value.to_string(),
            Self::Number(value) => value.to_string(),
            Self::String(s) if s.len() > 64 => "<long string>".into(),
            Self::String(s) if matches!(s.as_str(), "true" | "false" | "null" | "") => {
                format!("{s:?}")
            }
            Self::String(s) => s.escape_debug().to_string(),
            Self::Array(_) => "<array>".into(),
            Self::Object(_) => "<object>".into(),
        }
    }

    pub(super) fn has_type(&self, name: &str) -> bool {
        self.get("type").and_then(Self::as_str) == Some(name)
    }

    /// **Unstable**: accessor for the internal JSON parser; subject to removal.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(value) => Some(value.as_str()),
            _ => None,
        }
    }

    /// **Unstable**: accessor for the internal JSON parser.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(values) => Some(values.as_slice()),
            _ => None,
        }
    }

    /// **Unstable**: accessor for the internal JSON parser.
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(values) => Some(values),
            _ => None,
        }
    }

    /// **Unstable**: accessor for the internal JSON parser.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::Number(value) if *value >= 0.0 && value.fract() == 0.0 => {
                Some(*value as u64)
            }
            _ => None,
        }
    }

    /// **Unstable**: accessor for the internal JSON parser.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Number(value) if value.fract() == 0.0 => Some(*value as i64),
            _ => None,
        }
    }

    /// **Unstable**: accessor for the internal JSON parser.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(value) => Some(*value),
            _ => None,
        }
    }

    /// **Unstable**: accessor for the internal JSON parser.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// **Unstable**: accessor for the internal JSON parser.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(map) => map.get(key),
            _ => None,
        }
    }
}

pub(crate) fn json_path<'a>(root: &'a JsonValue, path: &[&str]) -> Option<&'a JsonValue> {
    let mut current = root;
    for key in path {
        current = current.get(key)?;
    }
    Some(current)
}

/// The refusal of a declared regex that only the `declared-patterns` feature can run.
#[cfg(not(feature = "declared-patterns"))]
pub(crate) fn needs_declared_patterns(what: &str, pattern: &str) -> InferenceError {
    InferenceError::Tokenizer(format!(
        "tokenizer.json declares a {what} regex that this build cannot run; enable the \
         `declared-patterns` feature of lattice-tokenizer or lattice-embed to load it: {pattern:?}"
    ))
}

pub(crate) fn parse_json(text: &str) -> Result<JsonValue, InferenceError> {
    JsonParser::new(text).parse_document()
}

/// A parsed `tokenizer.json`.
#[derive(Debug)]
pub(crate) struct TokenizerJson {
    pub(crate) root: JsonValue,
    /// `model.vocab` as `(piece, score)` entries when it is a list of such pairs, the Unigram
    /// layout. `root` then holds an empty array in its place. As tree nodes, the quarter of a
    /// million entries of a multilingual vocabulary take several times the memory of the pieces
    /// kept from them.
    pub(crate) scored_vocab: Option<Vec<(String, f64)>>,
}

pub(crate) fn parse_tokenizer_json(text: &str) -> Result<TokenizerJson, InferenceError> {
    let mut parser = JsonParser::new(text);
    parser.lift = Lift::ScoredVocab;
    let root = parser.parse_document()?;
    Ok(TokenizerJson {
        root,
        scored_vocab: parser.scored_vocab,
    })
}

/// A parsed `tokenizer.json` of a BPE model whose two long lists are read into the tables the
/// tokenizer keeps.
pub(crate) struct BpeJson {
    pub(crate) root: JsonValue,
    /// `model.vocab` and `model.merges`, or `None` where the list is not of the plain form. `root`
    /// then holds it as a tree, and otherwise an empty one in its place.
    pub(crate) vocab: Option<PieceTable>,
    pub(crate) merges: Option<Ranks>,
}

pub(crate) fn parse_bpe_json(text: &str) -> Result<BpeJson, InferenceError> {
    let mut parser = JsonParser::new(text);
    parser.lift = Lift::BpeTables;
    let root = parser.parse_document()?;
    Ok(BpeJson {
        root,
        vocab: parser.pieces,
        merges: parser.merges,
    })
}

/// Which parts of `model` a [`JsonParser`] reads past the tree.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lift {
    Nothing,
    ScoredVocab,
    BpeTables,
}

/// Maximum number of nested JSON arrays and objects [`parse_json`] accepts.
///
/// The parser recurses once per container, so without a bound a deeply nested
/// `tokenizer.json` exhausts the thread stack and aborts the process. Real
/// tokenizer and model config files nest at most about ten containers deep,
/// so 64 leaves ample headroom.
const MAX_JSON_DEPTH: usize = 64;

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    /// Containers currently open, checked against [`MAX_JSON_DEPTH`] in [`Self::parse_nested`].
    depth: usize,
    /// What [`Self::parse_member`] reads into the fields below where it can.
    lift: Lift,
    in_model: bool,
    scored_vocab: Option<Vec<(String, f64)>>,
    pieces: Option<PieceTable>,
    merges: Option<Ranks>,
}

impl<'a> JsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
            depth: 0,
            lift: Lift::Nothing,
            in_model: false,
            scored_vocab: None,
            pieces: None,
            merges: None,
        }
    }

    fn parse_document(&mut self) -> Result<JsonValue, InferenceError> {
        let value = self.parse_value()?;
        self.skip_whitespace();
        if !self.is_eof() {
            return Err(InferenceError::Tokenizer(format!(
                "unexpected trailing JSON data at byte {}",
                self.pos
            )));
        }
        Ok(value)
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.pos += 1;
        Some(byte)
    }

    fn skip_whitespace(&mut self) {
        while let Some(byte) = self.peek() {
            if matches!(byte, b' ' | b'\n' | b'\r' | b'\t') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, InferenceError> {
        self.skip_whitespace();
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_nested(Self::parse_array),
            Some(b'{') => self.parse_nested(Self::parse_object),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(InferenceError::Tokenizer(format!(
                "unexpected JSON byte 0x{other:02x} at offset {}",
                self.pos
            ))),
            None => Err(InferenceError::Tokenizer(
                "unexpected end of JSON input".into(),
            )),
        }
    }

    fn parse_nested(
        &mut self,
        parse: fn(&mut Self) -> Result<JsonValue, InferenceError>,
    ) -> Result<JsonValue, InferenceError> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(InferenceError::Tokenizer(format!(
                "JSON nesting exceeds depth limit of {MAX_JSON_DEPTH} at offset {}",
                self.pos
            )));
        }
        self.depth += 1;
        let value = parse(self);
        self.depth -= 1;
        value
    }

    fn parse_literal(
        &mut self,
        literal: &[u8],
        value: JsonValue,
    ) -> Result<JsonValue, InferenceError> {
        if self.bytes.get(self.pos..self.pos + literal.len()) == Some(literal) {
            self.pos += literal.len();
            Ok(value)
        } else {
            Err(InferenceError::Tokenizer(format!(
                "invalid JSON literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, InferenceError> {
        let mut out = String::new();
        self.parse_string_onto(&mut out)?;
        Ok(out)
    }

    /// Appends the string to `out`. After an error `out` may hold a part of it.
    fn parse_string_onto(&mut self, out: &mut String) -> Result<(), InferenceError> {
        if self.next() != Some(b'"') {
            return Err(InferenceError::Tokenizer(format!(
                "expected JSON string at offset {}",
                self.pos
            )));
        }

        while let Some(byte) = self.next() {
            match byte {
                b'"' => return Ok(()),
                b'\\' => {
                    let escaped = self.next().ok_or_else(|| {
                        InferenceError::Tokenizer("unterminated JSON escape sequence".into())
                    })?;
                    match escaped {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_u16_hex()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.next() != Some(b'\\') || self.next() != Some(b'u') {
                                    return Err(InferenceError::Tokenizer(
                                        "invalid JSON surrogate pair".into(),
                                    ));
                                }
                                let low = self.parse_u16_hex()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(InferenceError::Tokenizer(
                                        "invalid JSON low surrogate".into(),
                                    ));
                                }
                                let high_ten = (code as u32) - 0xD800;
                                let low_ten = (low as u32) - 0xDC00;
                                let scalar = 0x10000 + ((high_ten << 10) | low_ten);
                                let ch = char::from_u32(scalar).ok_or_else(|| {
                                    InferenceError::Tokenizer("invalid JSON unicode scalar".into())
                                })?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(code as u32).ok_or_else(|| {
                                    InferenceError::Tokenizer("invalid JSON unicode scalar".into())
                                })?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(InferenceError::Tokenizer(format!(
                                "invalid JSON escape 0x{other:02x}"
                            )));
                        }
                    }
                }
                byte if byte < 0x20 => {
                    return Err(InferenceError::Tokenizer(
                        "control byte inside JSON string".into(),
                    ));
                }
                _ => {
                    let start = self.pos - 1;
                    let mut end = self.pos;
                    while end < self.bytes.len()
                        && self.bytes[end] != b'"'
                        && self.bytes[end] != b'\\'
                        && self.bytes[end] >= 0x20
                    {
                        end += 1;
                    }
                    out.push_str(std::str::from_utf8(&self.bytes[start..end]).map_err(|e| {
                        InferenceError::Tokenizer(format!("invalid UTF-8 in JSON string: {e}"))
                    })?);
                    self.pos = end;
                }
            }
        }

        Err(InferenceError::Tokenizer("unterminated JSON string".into()))
    }

    fn parse_u16_hex(&mut self) -> Result<u16, InferenceError> {
        let digits = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| InferenceError::Tokenizer("truncated JSON unicode escape".into()))?;
        // `from_str_radix` also accepts a leading `+`, which JSON does not allow here.
        if !digits.iter().all(u8::is_ascii_hexdigit) {
            return Err(InferenceError::Tokenizer(format!(
                "invalid JSON unicode escape at offset {}",
                self.pos
            )));
        }
        self.pos += 4;
        let raw = std::str::from_utf8(digits)
            .map_err(|e| InferenceError::Tokenizer(format!("invalid JSON unicode escape: {e}")))?;
        u16::from_str_radix(raw, 16)
            .map_err(|e| InferenceError::Tokenizer(format!("invalid JSON unicode escape: {e}")))
    }

    fn parse_number(&mut self) -> Result<JsonValue, InferenceError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }

        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(InferenceError::Tokenizer(format!(
                    "invalid JSON number at offset {start}"
                )));
            }
        }

        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(InferenceError::Tokenizer(format!(
                    "invalid JSON fractional part at offset {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(InferenceError::Tokenizer(format!(
                    "invalid JSON exponent at offset {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| InferenceError::Tokenizer(format!("invalid JSON number UTF-8: {e}")))?;
        let value = raw.parse::<f64>().map_err(|e| {
            InferenceError::Tokenizer(format!("failed to parse JSON number {raw:?}: {e}"))
        })?;
        Ok(JsonValue::Number(value))
    }

    fn parse_array(&mut self) -> Result<JsonValue, InferenceError> {
        if self.next() != Some(b'[') {
            return Err(InferenceError::Tokenizer(format!(
                "expected JSON array at offset {}",
                self.pos
            )));
        }

        let mut values = Vec::new();
        loop {
            self.skip_whitespace();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(JsonValue::Array(values));
            }
            values.push(self.parse_value()?);
            self.skip_whitespace();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => return Ok(JsonValue::Array(values)),
                _ => {
                    return Err(InferenceError::Tokenizer(format!(
                        "expected ',' or ']' in JSON array at offset {}",
                        self.pos
                    )));
                }
            }
        }
    }

    /// Parse the value of `key` in the object being read. A repeated key replaces the earlier
    /// value in the tree, so it also replaces an earlier table.
    fn parse_member(&mut self, key: &str) -> Result<JsonValue, InferenceError> {
        match (self.depth, key) {
            (1, "model") if self.lift != Lift::Nothing => {
                self.scored_vocab = None;
                self.pieces = None;
                self.merges = None;
                self.in_model = true;
                let value = self.parse_value();
                self.in_model = false;
                value
            }
            (2, "vocab") if self.in_model && self.lift == Lift::BpeTables => {
                let start = self.pos;
                self.pieces = self.parse_piece_table();
                if self.pieces.is_some() {
                    return Ok(JsonValue::Object(BTreeMap::new()));
                }
                self.pos = start;
                self.parse_value()
            }
            (2, "merges") if self.in_model && self.lift == Lift::BpeTables => {
                let start = self.pos;
                self.merges = self.parse_merge_rows().map(MergeRows::into_ranks);
                if self.merges.is_some() {
                    return Ok(JsonValue::Array(Vec::new()));
                }
                self.pos = start;
                self.parse_value()
            }
            (2, "vocab") if self.in_model => {
                let start = self.pos;
                self.scored_vocab = self.parse_scored_vocab();
                if self.scored_vocab.is_some() {
                    return Ok(JsonValue::Array(Vec::new()));
                }
                self.pos = start;
                self.parse_value()
            }
            _ => self.parse_value(),
        }
    }

    /// Read an array of `[string, number]` pairs, or `None` at the first thing that is not one.
    /// The caller then reads the array again as a tree, which reports any error in it.
    fn parse_scored_vocab(&mut self) -> Option<Vec<(String, f64)>> {
        self.skip_whitespace();
        if self.next()? != b'[' {
            return None;
        }
        let mut vocab = Vec::new();
        loop {
            self.skip_whitespace();
            match self.next()? {
                b']' => return Some(vocab),
                b'[' => {}
                _ => return None,
            }
            self.skip_whitespace();
            let piece = self.parse_string().ok()?;
            self.skip_whitespace();
            if self.next()? != b',' {
                return None;
            }
            self.skip_whitespace();
            let score = self.parse_number().ok()?.as_f64()?;
            self.skip_whitespace();
            if self.next()? != b']' {
                return None;
            }
            vocab.push((piece, score));
            self.skip_whitespace();
            match self.next()? {
                b',' => {}
                b']' => return Some(vocab),
                _ => return None,
            }
        }
    }

    /// Read an object of ids by piece, or `None` at the first thing that is not one or for a
    /// vocabulary [`PieceTable::from_rows`] leaves to the tree.
    fn parse_piece_table(&mut self) -> Option<PieceTable> {
        self.skip_whitespace();
        if self.next()? != b'{' {
            return None;
        }
        let mut text = String::new();
        let mut rows = Vec::new();
        loop {
            self.skip_whitespace();
            if self.peek()? == b'}' {
                self.pos += 1;
                break;
            }
            let start = u32::try_from(text.len()).ok()?;
            self.parse_string_onto(&mut text).ok()?;
            let end = u32::try_from(text.len()).ok()?;
            self.skip_whitespace();
            if self.next()? != b':' {
                return None;
            }
            self.skip_whitespace();
            let id = self.parse_number().ok()?.as_u64()?;
            let id = u32::try_from(id).ok()?;
            rows.push(PieceRow { start, end, id });
            self.skip_whitespace();
            match self.next()? {
                b',' => {}
                b'}' => break,
                _ => return None,
            }
        }
        PieceTable::from_rows(&text, rows)
    }

    /// Read an array of merges, each `"left right"` or `["left", "right"]`, or `None` at the first
    /// thing that is not one.
    fn parse_merge_rows(&mut self) -> Option<MergeRows> {
        self.skip_whitespace();
        if self.next()? != b'[' {
            return None;
        }
        let mut rows = MergeRows::default();
        let mut left = String::new();
        let mut right = String::new();
        loop {
            self.skip_whitespace();
            left.clear();
            match self.peek()? {
                b']' => {
                    self.pos += 1;
                    return Some(rows);
                }
                b'[' => {
                    self.pos += 1;
                    right.clear();
                    self.skip_whitespace();
                    self.parse_string_onto(&mut left).ok()?;
                    self.skip_whitespace();
                    if self.next()? != b',' {
                        return None;
                    }
                    self.skip_whitespace();
                    self.parse_string_onto(&mut right).ok()?;
                    self.skip_whitespace();
                    if self.next()? != b']' {
                        return None;
                    }
                    rows.push(&left, &right)?;
                }
                _ => {
                    self.parse_string_onto(&mut left).ok()?;
                    let mut parts = left.split_whitespace();
                    rows.push(parts.next()?, parts.next()?)?;
                }
            }
            self.skip_whitespace();
            match self.next()? {
                b',' => {}
                b']' => return Some(rows),
                _ => return None,
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, InferenceError> {
        if self.next() != Some(b'{') {
            return Err(InferenceError::Tokenizer(format!(
                "expected JSON object at offset {}",
                self.pos
            )));
        }

        let mut map = BTreeMap::new();
        loop {
            self.skip_whitespace();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(JsonValue::Object(map));
            }
            let key = self.parse_string()?;
            self.skip_whitespace();
            if self.next() != Some(b':') {
                return Err(InferenceError::Tokenizer(format!(
                    "expected ':' after JSON object key at offset {}",
                    self.pos
                )));
            }
            let value = self.parse_member(&key)?;
            map.insert(key, value);
            self.skip_whitespace();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => return Ok(JsonValue::Object(map)),
                _ => {
                    return Err(InferenceError::Tokenizer(format!(
                        "expected ',' or '}}' in JSON object at offset {}",
                        self.pos
                    )));
                }
            }
        }
    }
}

/// Extract a token->id vocabulary map from a JSON object.
pub(crate) fn json_object_to_vocab(
    value: &JsonValue,
) -> Result<HashMap<String, u32>, InferenceError> {
    let object = value
        .as_object()
        .ok_or_else(|| InferenceError::Tokenizer("expected JSON object for vocabulary".into()))?;

    let mut vocab = HashMap::with_capacity(object.len());
    for (token, id_value) in object {
        let id = id_value.as_u64().ok_or_else(|| {
            InferenceError::Tokenizer(format!("invalid non-integer token id for {token:?}"))
        })?;
        // Token ids are stored as u32 everywhere downstream. A JSON value past u32::MAX
        // would silently wrap under `as u32` (e.g. 2^32 -> 0) and alias an unrelated
        // token; reject it instead of corrupting the vocabulary.
        let id = u32::try_from(id).map_err(|_| {
            InferenceError::Tokenizer(format!("token id {id} for {token:?} exceeds u32 range"))
        })?;
        vocab.insert(token.clone(), id);
    }
    Ok(vocab)
}

/// Extract a token->id vocabulary map from a `vocab.txt`-style line list.
pub(crate) fn vocab_txt_to_map(vocab_text: &str) -> HashMap<String, u32> {
    let mut vocab = HashMap::new();
    for (idx, line) in vocab_text.lines().enumerate() {
        let token = line.trim_end_matches('\r').to_string();
        // The line index is the token id. Stop rather than wrap if it would exceed u32
        // range (a vocab.txt past 2^32 lines is malformed); enumerate is monotonic, so no
        // later line could fit either.
        let Ok(id) = u32::try_from(idx) else {
            break;
        };
        vocab.insert(token, id);
    }
    vocab
}

/// Convert a token->id vocabulary map into an ID-indexed token table.
pub(crate) fn invert_vocab(vocab: &HashMap<String, u32>) -> Result<Vec<String>, InferenceError> {
    invert_vocab_entries(
        vocab.iter().map(|(token, &id)| (token.as_str(), id)),
        vocab.len(),
    )
}

fn invert_vocab_entries<'a>(
    entries: impl Iterator<Item = (&'a str, u32)> + Clone,
    vocab_len: usize,
) -> Result<Vec<String>, InferenceError> {
    let max_id = entries.clone().map(|(_, id)| id).max().unwrap_or(0) as usize;
    // `id_to_token` is a dense table sized to the largest id. Real tokenizer vocabs are
    // dense (ids 0..len), so gaps are small and tolerated. A malformed tokenizer.json with
    // a single sparse huge id (e.g. 4_294_967_295) would otherwise force a ~100 GB
    // allocation here and abort the process at load. Cap the table at 16x the entry count:
    // generous headroom for any real gap, a hard ceiling on the malformed-input blast radius.
    let max_slots = vocab_len.saturating_mul(16);
    if max_id >= max_slots {
        return Err(InferenceError::Tokenizer(format!(
            "vocabulary id {max_id} out of range for {vocab_len} entries (sparse or malformed)"
        )));
    }
    let mut id_to_token = vec![String::new(); max_id + 1];
    let mut occupied = vec![false; max_id + 1];
    for (token, id) in entries {
        let index = id as usize;
        if occupied[index] {
            return Err(InferenceError::Tokenizer(format!(
                "duplicate token id {id} for {token:?}"
            )));
        }
        occupied[index] = true;
        id_to_token[index] = token.to_owned();
    }
    Ok(id_to_token)
}

/// One well-formed `added_tokens` entry: an object with string `content` and an `id`
/// that fits `u32`.
///
/// The three added-token parsers below read entries only through `added_token_entries`,
/// so they skip the same malformed entries. An entry with empty content is passed
/// through, and each parser handles it as follows:
///
/// - `parse_added_tokens` keeps it. Every loader drops zero-length keys from its match
///   map before matching, because an empty key matches at every position. The BPE
///   loader builds its decode skip set before that drop, so an empty-content entry
///   marked special still hides its id from BPE decode; the Gemma BPE loader drops the
///   key first.
/// - `parse_added_token_ids` drops it: an entry that maps no text must not bound the
///   vocabulary size or satisfy a template BOS/EOS check.
/// - `parse_rendered_added_tokens` keeps a non-special one, which decodes as empty text.
struct AddedTokenEntry<'a> {
    content: &'a str,
    id: u32,
    special: Option<&'a JsonValue>,
}

fn added_token_entries(root: &JsonValue) -> impl Iterator<Item = AddedTokenEntry<'_>> {
    root.get("added_tokens")
        .and_then(JsonValue::as_array)
        .into_iter()
        .flatten()
        .filter_map(|item| {
            let object = item.as_object()?;
            let content = object.get("content").and_then(JsonValue::as_str)?;
            // An id past u32::MAX is skipped rather than wrapped under `as u32` into a
            // colliding id.
            let id = object
                .get("id")
                .and_then(JsonValue::as_u64)
                .and_then(|v| u32::try_from(v).ok())?;
            Some(AddedTokenEntry {
                content,
                id,
                special: object.get("special"),
            })
        })
}

/// Parse `added_tokens` special-token metadata from `tokenizer.json`, keyed by content.
/// Malformed and empty-content entries are handled as `AddedTokenEntry` states.
pub(crate) fn parse_added_tokens(root: &JsonValue) -> HashMap<String, u32> {
    added_token_entries(root)
        .map(|entry| (entry.content.to_string(), entry.id))
        .collect()
}

/// Added-token IDs may be sparse; the span they may reach is bounded relative to the
/// number of base vocabulary entries plus distinct added IDs.
///
/// The bound refuses an added ID far past the vocabulary table, which would otherwise
/// become the span `Tokenizer::vocab_size` reports and callers validate a model
/// config against. The BPE, Gemma BPE, SentencePiece and WordPiece loaders share this
/// one factor. The BPE vocabularies lattice loads today place their added tokens
/// directly after the base table, so their largest added ID is about one sixteenth of
/// the bound. That leaves room for sparser added IDs while still refusing one that is
/// out of all proportion to the table.
pub(crate) const ADDED_TOKEN_SPAN_FACTOR: usize = 16;

/// Every id `added_tokens` declares with non-empty content, whatever its `special`
/// flag. Two entries may
/// share content, and the content-keyed `parse_added_tokens` map keeps only the
/// last of them, so an id a template or the token span must account for can be
/// missing from that map. An entry that is not an object, has no string content, or
/// has no id that fits `u32` is skipped, as in that parser. An entry with empty content
/// is skipped as well: the BPE constructor drops every zero-length added token from its
/// token map, so such an entry maps no text and must not bound the vocabulary size or
/// satisfy a template BOS/EOS check. `AddedTokenEntry` lists how the other two parsers
/// treat empty content.
pub(crate) fn parse_added_token_ids(root: &JsonValue) -> Vec<u32> {
    added_token_entries(root)
        .filter(|entry| !entry.content.is_empty())
        .map(|entry| entry.id)
        .collect()
}

/// Parse the subset of `added_tokens` that should be **rendered as literal text**
/// when decoding, i.e. those whose `"special"` flag is `false` (or absent).
///
/// HF's `decode(skip_special_tokens=True)` — the chat default — skips only the
/// `special=true` set (control/chat/vision markers like `<|im_end|>`), while
/// `special=false` added tokens (`<think>`/`</think>`, `<tool_call>`, FIM markers)
/// are emitted verbatim. The base BPE vocab does not contain any added-token ids,
/// so without this map their decode falls through to nothing and they are silently
/// swallowed from the output stream. Returns `id -> content`.
///
/// Keyed by ID, not by content, and the direction is load-bearing rather than a
/// convenience for the callers that used to invert it. `added_tokens` may declare
/// the same content twice at two ids, and keying by content silently kept only
/// whichever entry parsed last. Every consumer wants `id -> content` anyway
/// (decode-side rendering, and the alias set behind reasoning-close-marker
/// validation), so the content-keyed intermediate existed only to lose the
/// duplicate on the way. An id can render exactly one spelling, so this direction
/// collapses nothing.
pub(crate) fn parse_rendered_added_tokens(root: &JsonValue) -> HashMap<u32, String> {
    added_token_entries(root)
        .filter(|entry| {
            // Absent "special" defaults to false (matches HF AddedToken), so render it.
            // A "special" value that parses as neither true nor false (a string, a
            // number, ...) fails closed to special rather than reusing `false` via
            // `unwrap_or` -- a malformed flag must never silently admit a token to
            // literal-text rendering (#1722).
            let is_special = match entry.special {
                None => false,
                Some(JsonValue::Bool(value)) => *value,
                Some(_) => true,
            };
            !is_special
        })
        .map(|entry| (entry.id, entry.content.to_string()))
        .collect()
}

pub(crate) fn known_special_id(vocab: &HashMap<String, u32>, names: &[&str]) -> Option<u32> {
    names.iter().find_map(|name| vocab.get(*name).copied())
}

pub(crate) struct PostProcessorFlags {
    pub add_bos: bool,
    pub add_eos: bool,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
}

pub(crate) fn parse_post_processor_flags(root: &JsonValue) -> PostProcessorFlags {
    let default = PostProcessorFlags {
        add_bos: false,
        add_eos: false,
        bos_id: None,
        eos_id: None,
    };

    let Some(pp) = root.get("post_processor") else {
        return default;
    };

    let Some(template) = find_template_processing(pp) else {
        return default;
    };

    let Some(single) = template.get("single").and_then(JsonValue::as_array) else {
        return default;
    };

    let special_tokens = template.get("special_tokens");
    let mut add_bos = false;
    let mut add_eos = false;
    let mut bos_id = None;
    let mut eos_id = None;
    let mut seen_sequence = false;

    for item in single {
        if let Some(st) = item.get("SpecialToken") {
            let token_name = st.get("id").and_then(JsonValue::as_str);
            if !seen_sequence {
                add_bos = true;
                if let Some(name) = token_name {
                    bos_id = resolve_template_token_id(special_tokens, name);
                }
            } else {
                add_eos = true;
                if let Some(name) = token_name {
                    eos_id = resolve_template_token_id(special_tokens, name);
                }
            }
        } else if item.get("Sequence").is_some() {
            seen_sequence = true;
        }
    }

    PostProcessorFlags {
        add_bos,
        add_eos,
        bos_id,
        eos_id,
    }
}

fn find_template_processing(pp: &JsonValue) -> Option<&JsonValue> {
    let pp_type = pp.get("type")?.as_str()?;
    match pp_type {
        "TemplateProcessing" => Some(pp),
        "Sequence" => {
            let processors = pp.get("processors")?.as_array()?;
            processors
                .iter()
                .find(|p| p.get("type").and_then(JsonValue::as_str) == Some("TemplateProcessing"))
        }
        _ => None,
    }
}

fn resolve_template_token_id(special_tokens: Option<&JsonValue>, name: &str) -> Option<u32> {
    let ids = special_tokens?.get(name)?.get("ids")?.as_array()?;
    // An id past u32::MAX is treated as absent rather than wrapped into a wrong id.
    ids.first()?.as_u64().and_then(|v| u32::try_from(v).ok())
}

// A long text can appear in many pending LRU records. Keep only one copy per live key.
pub(crate) type TokenCache = ThreadSafeLruCache<Arc<str>, Vec<u32>>;

/// **Unstable**: internal LRU cache used by tokenizer implementations;
/// not part of the public embedding API.
///
/// The cache uses a monotonic stamp plus a duplicate-tolerant queue to avoid
/// per-entry linked-list pointers while preserving LRU behavior.
#[derive(Debug)]
pub struct ThreadSafeLruCache<K, V>
where
    K: Eq + Hash + Clone,
{
    capacity: usize,
    state: Mutex<LruState<K, V>>,
}

#[derive(Debug)]
struct LruState<K, V>
where
    K: Eq + Hash + Clone,
{
    clock: u64,
    map: HashMap<K, LruEntry<V>>,
    order: VecDeque<(K, u64)>,
}

#[derive(Debug)]
struct LruEntry<V> {
    stamp: u64,
    value: Arc<V>,
}

impl<K, V> ThreadSafeLruCache<K, V>
where
    K: Eq + Hash + Clone,
{
    /// **Unstable**: construct with given capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            state: Mutex::new(LruState {
                clock: 0,
                map: HashMap::new(),
                order: VecDeque::new(),
            }),
        }
    }

    /// **Unstable**: returns configured capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// **Unstable**: get a cached value by key.
    pub fn get(&self, key: &K) -> Option<Arc<V>> {
        self.get_borrowed(key)
    }

    pub(crate) fn get_borrowed<Q: ?Sized + Hash + Eq>(&self, key: &Q) -> Option<Arc<V>>
    where
        K: std::borrow::Borrow<Q>,
    {
        if self.capacity == 0 {
            return None;
        }

        let mut state = self.state.lock().ok()?;
        let (stored, entry) = state.map.get_key_value(key)?;
        let queued = stored.clone();
        let value = entry.value.clone();
        state.clock = state.clock.wrapping_add(1);
        let stamp = state.clock;
        if let Some(entry) = state.map.get_mut(key) {
            entry.stamp = stamp;
        }
        state.order.push_back((queued, stamp));
        Self::evict_if_needed(self.capacity, &mut state);
        Some(value)
    }

    /// **Unstable**: insert a value, returns an `Arc` to it.
    pub fn insert(&self, key: K, value: V) -> Arc<V> {
        let value = Arc::new(value);
        self.insert_arc(key, value.clone());
        value
    }

    /// **Unstable**: insert a pre-boxed `Arc` value.
    pub fn insert_arc(&self, key: K, value: Arc<V>) {
        if self.capacity == 0 {
            return;
        }

        if let Ok(mut state) = self.state.lock() {
            state.clock = state.clock.wrapping_add(1);
            let stamp = state.clock;
            let entry = state.map.entry(key).insert_entry(LruEntry { stamp, value });
            let key = entry.key().clone();
            state.order.push_back((key, stamp));
            Self::evict_if_needed(self.capacity, &mut state);
        }
    }

    fn evict_if_needed(capacity: usize, state: &mut LruState<K, V>) {
        while state.map.len() > capacity {
            let Some((key, stamp)) = state.order.pop_front() else {
                break;
            };
            let should_remove = match state.map.get(&key) {
                Some(entry) => entry.stamp == stamp,
                None => false,
            };
            if should_remove {
                state.map.remove(&key);
            }
        }
        // Hits and replacements leave stale queue records even when the map
        // stays below capacity. Keep their retained count proportional to the
        // configured capacity without changing the order of live records.
        if state.order.len() > capacity.saturating_mul(2) {
            let LruState { map, order, .. } = state;
            order.retain(|(key, stamp)| map.get(key).is_some_and(|entry| entry.stamp == *stamp));
        }
    }
}

impl<K, V> Clone for ThreadSafeLruCache<K, V>
where
    K: Eq + Hash + Clone,
{
    fn clone(&self) -> Self {
        Self::new(self.capacity)
    }
}

#[cfg(test)]
mod tests;
