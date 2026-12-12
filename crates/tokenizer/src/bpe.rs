//! Byte-level BPE tokenizer.
//!
//! This module implements a dependency-free GPT-2/Qwen-style tokenizer with
//! byte-level pre-tokenization, merge-rank driven BPE, a per-word LRU cache,
//! and `tokenizer.json` / `vocab.json` + `merges.txt` loading.

use crate::common::{
    JsonValue, ThreadSafeLruCache, TokenizedInput, Tokenizer, invert_vocab, json_object_to_vocab,
    json_path, known_special_id, pad_ids, parse_added_token_ids, parse_added_tokens, parse_json,
    parse_post_processor_flags, parse_rendered_added_tokens, push_eos_preserving_limit,
    vocab_txt_to_map,
};
use lattice_inference_core::InferenceError;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use tracing::warn;
use unicode_categories::UnicodeCategories;
use unicode_normalization_alignments::{UnicodeNormalization, is_nfc};

mod declared_split;
use declared_split::DeclaredSplit;

pub(crate) const DEFAULT_BPE_CACHE_CAPACITY: usize = 8_192;
pub(crate) const DEFAULT_BPE_MAX_SEQ_LEN: usize = 4_096;

const BPE_ADDED_TOKEN_SPAN_FACTOR: usize = crate::common::ADDED_TOKEN_SPAN_FACTOR;

/// The `Split` pattern `gpt4_regex_pretokenize` implements by hand, as Qwen2-family
/// `tokenizer.json` files declare it.
const QWEN2_SPLIT_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The `Split` pattern `qwen35_pretokenize` implements by hand, as Qwen3.5-family
/// `tokenizer.json` files declare it: the Qwen2 pattern with combining marks counted as
/// part of a word.
const QWEN35_SPLIT_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Debug, Clone)]
enum PreTokenizeMode {
    /// The hand-written splitter for [`QWEN2_SPLIT_PATTERN`], also the default
    /// when no pattern is declared.
    Gpt4Regex,
    /// The hand-written splitter for [`QWEN35_SPLIT_PATTERN`]. The declared regex
    /// splits the same way, but its lazy automaton builds states on each new thread
    /// and on text a thread has not seen, which the first encodes pay for.
    Qwen35,
    /// Any other declared regex `Split`, run as declared.
    Declared(Arc<DeclaredSplit>),
}

pub(crate) struct BpeOptions<'a> {
    pub(crate) added_tokens: HashMap<String, u32>,
    pub(crate) rendered_added: HashMap<u32, String>,
    pub(crate) declared_added_ids: &'a [u32],
    pub(crate) cache_capacity: usize,
    pub(crate) max_seq_len: usize,
    pub(crate) ignore_merges: bool,
}

/// **Unstable**: byte-level BPE tokenizer for Qwen-family models; API evolving.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    inner: Arc<BpeInner>,
}

#[derive(Debug)]
struct BpeInner {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    vocab_size: usize,
    merges: HashMap<String, HashMap<String, usize>>,
    byte_encoder: Vec<char>,
    special_tokens: HashMap<String, u32>,
    special_tokens_sorted: Vec<String>,
    /// Added tokens `tokenizer.json` marks `normalized: true`, as `(spelling, id)` pairs,
    /// longest spelling first. Each spelling is the token's content under the declared
    /// normalizer, and it is matched in the normalized text between the other added tokens.
    /// Their contents are not in `special_tokens_sorted`.
    normalized_tokens: Vec<(String, u32)>,
    /// Decode-side map for added tokens with `special=false` (`<think>`/`</think>`,
    /// `<tool_call>`, FIM markers). These ids are absent from the base BPE `vocab`,
    /// so `token_for_id` falls back to this map to render them as literal text
    /// instead of silently dropping them. `special=true` markers are deliberately
    /// excluded so they stay swallowed (matching `skip_special_tokens=True`).
    added_render: HashMap<u32, String>,
    /// Ids `added_tokens` marks special (`special: true`, or a `"special"`
    /// value that is present but not a JSON boolean, which fails closed to
    /// special -- see `common::parse_rendered_added_tokens`). Computed as
    /// every id in `added_render`'s source map that did *not* make it into
    /// `added_render` itself, i.e. the complement of the render set within
    /// the full added-token set (mirrors `GemmaBpeTokenizer`'s
    /// `special_skip_ids`). These ids must contribute no bytes anywhere --
    /// `append_token_bytes` and `token_for_id` both check this set before
    /// falling back to `added_render` or the base `vocab`, so a control
    /// token declared special can never leak the base-vocab spelling it
    /// happens to collide with (#1722).
    special_skip_ids: HashSet<u32>,
    pad_id: u32,
    unk_id: Option<u32>,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    ignore_merges: bool,
    pre_tokenize_mode: PreTokenizeMode,
    /// The file declares NFC normalization, applied to the text between added tokens
    /// before pre-tokenization.
    nfc: bool,
    max_seq_len: usize,
    cache: ThreadSafeLruCache<String, Vec<u32>>,
    newline_boundary: OnceLock<Arc<[bool]>>,
}

/// The tokenizer being loaded holds the only reference to its state, so the loader adjusts fields in
/// place instead of rebuilding the state through the copying `with_*` methods.
fn loading_inner(tokenizer: &mut BpeTokenizer) -> Result<&mut BpeInner, InferenceError> {
    Arc::get_mut(&mut tokenizer.inner).ok_or_else(|| {
        InferenceError::Tokenizer("BPE tokenizer unexpectedly shared during loading".into())
    })
}

#[derive(Debug, Clone)]
struct BpeNode {
    token: String,
    prev: Option<usize>,
    next: Option<usize>,
    alive: bool,
    version: u64,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct Candidate {
    rank: usize,
    left: usize,
    right: usize,
    left_version: u64,
    right_version: u64,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.right.cmp(&self.right))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Default)]
struct TokenizeScratch {
    ids: Vec<u32>,
    word_ids: Vec<u32>,
}

fn has_token_mapping(inner: &BpeInner, declared_added_ids: &[u32], id: u32) -> bool {
    declared_added_ids.contains(&id)
        || inner.vocab.values().any(|&mapped| mapped == id)
        || inner.special_tokens.values().any(|&mapped| mapped == id)
}

/// A `padding` section that names a pad id or pad token must name one the vocabulary or
/// the added tokens map, the same contract as the template BOS and EOS ids. A file with
/// no `padding` section, or a null one, loads as before.
///
/// Returns the declared `pad_id`, which then pads every sequence in place of the id
/// derived from the vocabulary's pad-like tokens. A declared `pad_token` alone leaves
/// the derived id in place.
fn declared_pad_id(
    inner: &BpeInner,
    declared_added_ids: &[u32],
    root: &JsonValue,
) -> Result<Option<u32>, InferenceError> {
    let padding = match root.get("padding") {
        None | Some(JsonValue::Null) => return Ok(None),
        Some(JsonValue::Object(padding)) => padding,
        Some(_) => {
            return Err(InferenceError::Tokenizer(
                "BPE padding must be an object or null".into(),
            ));
        }
    };
    let declared = match padding.get("pad_id") {
        None | Some(JsonValue::Null) => None,
        Some(value) => {
            let pad_id = value
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| {
                    InferenceError::Tokenizer(
                        "BPE padding.pad_id must be a token id or null".into(),
                    )
                })?;
            if !has_token_mapping(inner, declared_added_ids, pad_id) {
                return Err(InferenceError::Tokenizer(format!(
                    "BPE padding pad_id {pad_id} has no vocabulary or added-token mapping"
                )));
            }
            Some(pad_id)
        }
    };
    match padding.get("pad_token") {
        None | Some(JsonValue::Null) => Ok(declared),
        Some(JsonValue::String(pad_token)) => {
            if inner.vocab.contains_key(pad_token) || inner.special_tokens.contains_key(pad_token) {
                Ok(declared)
            } else {
                Err(InferenceError::Tokenizer(format!(
                    "BPE padding pad_token {pad_token:?} has no vocabulary or added-token mapping"
                )))
            }
        }
        Some(_) => Err(InferenceError::Tokenizer(
            "BPE padding.pad_token must be a string or null".into(),
        )),
    }
}

impl BpeTokenizer {
    /// **Unstable**: load from vocab.json + merges.txt (GPT-2 format).
    pub fn from_files(vocab_path: &Path, merges_path: &Path) -> Result<Self, InferenceError> {
        let vocab_text = fs::read_to_string(vocab_path).map_err(|e| {
            InferenceError::Tokenizer(format!("failed to read {}: {e}", vocab_path.display()))
        })?;
        let merges_text = fs::read_to_string(merges_path).map_err(|e| {
            InferenceError::Tokenizer(format!("failed to read {}: {e}", merges_path.display()))
        })?;
        Self::from_vocab_texts(&vocab_text, &merges_text, true)
    }

    pub(crate) fn from_vocab_texts(
        vocab_text: &str,
        merges_text: &str,
        json: bool,
    ) -> Result<Self, InferenceError> {
        let vocab = if json {
            let vocab_json = parse_json(vocab_text)?;
            json_object_to_vocab(&vocab_json)?
        } else {
            vocab_txt_to_map(vocab_text)
        };
        Self::from_vocab_and_merges(vocab, parse_merges_txt(merges_text))
    }

    /// **Unstable**: load from plain vocab.txt + merges.txt.
    pub fn from_vocab_txt_and_merges(
        vocab_txt_path: &Path,
        merges_path: &Path,
    ) -> Result<Self, InferenceError> {
        let vocab_text = fs::read_to_string(vocab_txt_path).map_err(|e| {
            InferenceError::Tokenizer(format!("failed to read {}: {e}", vocab_txt_path.display()))
        })?;
        let merges_text = fs::read_to_string(merges_path).map_err(|e| {
            InferenceError::Tokenizer(format!("failed to read {}: {e}", merges_path.display()))
        })?;
        Self::from_vocab_texts(&vocab_text, &merges_text, false)
    }

    /// **Unstable**: load from Hugging Face tokenizer.json file.
    pub fn from_tokenizer_json(path: &Path) -> Result<Self, InferenceError> {
        Self::from_tokenizer_json_recording(path, &mut |_| {})
    }

    /// Observe the input that yielded the tokenizer without reopening its path.
    #[doc(hidden)]
    pub fn from_tokenizer_json_recording(
        path: &Path,
        observe: &mut dyn FnMut(&[u8]),
    ) -> Result<Self, InferenceError> {
        let text = fs::read_to_string(path).map_err(|e| {
            InferenceError::Tokenizer(format!("failed to read {}: {e}", path.display()))
        })?;
        let tokenizer = Self::from_tokenizer_json_str(&text)?;
        observe(text.as_bytes());
        Ok(tokenizer)
    }

    /// **Unstable**: load from a Hugging Face tokenizer.json string.
    pub fn from_tokenizer_json_str(text: &str) -> Result<Self, InferenceError> {
        let root = parse_json(text)?;
        let model_type = json_path(&root, &["model", "type"])
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        if model_type != "BPE" {
            return Err(InferenceError::Tokenizer(format!(
                "expected BPE tokenizer.json model type, found {model_type:?}"
            )));
        }
        validate_bpe_model_fields(&root)?;

        let vocab =
            json_object_to_vocab(json_path(&root, &["model", "vocab"]).ok_or_else(|| {
                InferenceError::Tokenizer("tokenizer.json missing model.vocab".into())
            })?)?;

        let merges_value = json_path(&root, &["model", "merges"]).ok_or_else(|| {
            InferenceError::Tokenizer("tokenizer.json missing model.merges".into())
        })?;
        let merges = parse_merges_json(merges_value)?;
        let added = parse_added_tokens(&root);
        let rendered_added = parse_rendered_added_tokens(&root);
        let declared_added_ids = parse_added_token_ids(&root);
        let ignore_merges = match json_path(&root, &["model", "ignore_merges"]) {
            None | Some(JsonValue::Null) => false,
            Some(JsonValue::Bool(value)) => *value,
            Some(_) => {
                return Err(InferenceError::Tokenizer(
                    "BPE ignore_merges must be a boolean or null".into(),
                ));
            }
        };

        let mut tokenizer = Self::from_vocab_and_merges_with_config(
            vocab,
            merges,
            BpeOptions {
                added_tokens: added,
                rendered_added,
                declared_added_ids: &declared_added_ids,
                cache_capacity: DEFAULT_BPE_CACHE_CAPACITY,
                max_seq_len: DEFAULT_BPE_MAX_SEQ_LEN,
                ignore_merges,
            },
        )?;

        match json_path(&root, &["model", "unk_token"]) {
            Some(JsonValue::Null) => loading_inner(&mut tokenizer)?.unk_id = None,
            Some(JsonValue::String(unk_token)) => {
                let inner = loading_inner(&mut tokenizer)?;
                // The reference BPE model resolves its unknown token in `model.vocab` only, so
                // a spelling that only `added_tokens` (or nothing) carries has no id to emit.
                let unk_id = inner.vocab.get(unk_token.as_str()).copied().ok_or_else(|| {
                    InferenceError::Tokenizer(format!(
                        "BPE model.unk_token declares {unk_token:?} but model.vocab has no {unk_token:?} entry"
                    ))
                })?;
                inner.unk_id = Some(unk_id);
            }
            None => {}
            Some(_) => {
                return Err(InferenceError::Tokenizer(
                    "BPE unk_token must be a string or null".into(),
                ));
            }
        }

        let pp = parse_post_processor_flags(&root);
        if pp.add_bos {
            let inner = loading_inner(&mut tokenizer)?;
            inner.add_bos = true;
            if let Some(bos_id) = pp.bos_id {
                if !has_token_mapping(inner, &declared_added_ids, bos_id) {
                    return Err(InferenceError::Tokenizer(format!(
                        "BPE template BOS ID {bos_id} has no vocabulary or added-token mapping"
                    )));
                }
                inner.bos_id = Some(bos_id);
            }
        }
        if pp.add_eos {
            loading_inner(&mut tokenizer)?.add_eos = true;
            if let Some(eos_id) = pp.eos_id {
                if !has_token_mapping(&tokenizer.inner, &declared_added_ids, eos_id) {
                    return Err(InferenceError::Tokenizer(format!(
                        "BPE template EOS ID {eos_id} has no vocabulary or added-token mapping"
                    )));
                }
                loading_inner(&mut tokenizer)?.eos_id = Some(eos_id);
            }
        }
        if let Some(pad_id) = declared_pad_id(&tokenizer.inner, &declared_added_ids, &root)? {
            loading_inner(&mut tokenizer)?.pad_id = pad_id;
        }

        validate_bpe_pretokenizer(&root)?;
        if let Some(mode) = declared_pretokenize_mode(&root)? {
            loading_inner(&mut tokenizer)?.pre_tokenize_mode = mode;
        }
        loading_inner(&mut tokenizer)?.nfc = declares_nfc_normalizer(&root)?;
        let normalized = parse_normalized_added_contents(&root)?;
        if !normalized.is_empty() {
            match_after_normalizing(loading_inner(&mut tokenizer)?, &normalized);
        }

        Ok(tokenizer)
    }

    /// **Unstable**: build from in-memory vocabulary and merge list.
    pub fn from_vocab_and_merges(
        vocab: HashMap<String, u32>,
        merges: Vec<(String, String)>,
    ) -> Result<Self, InferenceError> {
        Self::from_vocab_and_merges_with_config(
            vocab,
            merges,
            BpeOptions {
                added_tokens: HashMap::new(),
                rendered_added: HashMap::new(),
                declared_added_ids: &[],
                cache_capacity: DEFAULT_BPE_CACHE_CAPACITY,
                max_seq_len: DEFAULT_BPE_MAX_SEQ_LEN,
                ignore_merges: false,
            },
        )
    }

    pub(crate) fn from_vocab_and_merges_with_config(
        vocab: HashMap<String, u32>,
        merges: Vec<(String, String)>,
        options: BpeOptions<'_>,
    ) -> Result<Self, InferenceError> {
        let BpeOptions {
            added_tokens,
            rendered_added,
            declared_added_ids,
            cache_capacity,
            max_seq_len,
            ignore_merges,
        } = options;
        let id_to_token = invert_vocab(&vocab)?;
        // Invert the renderable added-token set to id -> content for decode-side
        // lookup. Built once at construction; consulted by `token_for_id` only
        // when the base table misses (added-token ids exceed the base vocab range).
        let added_render: HashMap<u32, String> = rendered_added;
        // The complement of `added_render` within the full added-token set: ids
        // `added_tokens` declares (any `special` value) that did not make it into
        // the render set are exactly the ids that read as special, including a
        // non-boolean `"special"` value (`parse_rendered_added_tokens` fails that
        // closed to special). Mirrors `GemmaBpeTokenizer`'s `special_skip_ids`.
        // The set is built before the zero-length `retain` below, so it also holds the
        // id of an empty-content entry marked special. That id maps no text, so
        // skipping it changes no decoded output.
        let special_skip_ids: HashSet<u32> = added_tokens
            .values()
            .copied()
            .filter(|id| !added_render.contains_key(id))
            .collect();
        let mut merge_ranks: HashMap<String, HashMap<String, usize>> = HashMap::new();
        for (rank, (left, right)) in merges.into_iter().enumerate() {
            // First occurrence defines the rank: merges are listed in priority
            // order, so a duplicate pair must not demote it to a later rank.
            merge_ranks
                .entry(left)
                .or_default()
                .entry(right)
                .or_insert(rank);
        }

        let mut special_tokens = added_tokens;
        // A zero-length special token would match at every position
        // (`"".starts_with(_)` is always true), so match_special returns the
        // same `pos` and tokenize() never advances — an infinite loop with
        // unbounded output. A malformed tokenizer.json (an added_token whose
        // "content" is empty) must not be able to wedge the engine: drop
        // zero-length specials at construction.
        special_tokens.retain(|name, _| !name.is_empty());
        let added_ids: HashSet<u32> = special_tokens
            .values()
            .chain(declared_added_ids)
            .copied()
            .collect();
        let max_slots = vocab
            .len()
            .checked_add(added_ids.len())
            .and_then(|count| count.checked_mul(BPE_ADDED_TOKEN_SPAN_FACTOR))
            .ok_or_else(|| {
                InferenceError::Tokenizer(format!(
                    "BPE vocabulary span overflow ({BPE_ADDED_TOKEN_SPAN_FACTOR}x ({} base entries + {} distinct added IDs))",
                    vocab.len(),
                    added_ids.len()
                ))
            })?;
        let mut vocab_size = id_to_token.len();
        for &id in &added_ids {
            let id = usize::try_from(id).map_err(|_| {
                InferenceError::Tokenizer("BPE added token ID exceeds usize".into())
            })?;
            if id >= max_slots {
                return Err(InferenceError::Tokenizer(format!(
                    "BPE added token ID {id} out of range for vocabulary span {max_slots} ({BPE_ADDED_TOKEN_SPAN_FACTOR}x ({} base entries + {} distinct added IDs))",
                    vocab.len(),
                    added_ids.len()
                )));
            }
            let bound = id.checked_add(1).ok_or_else(|| {
                InferenceError::Tokenizer("BPE added token ID bound overflow".into())
            })?;
            vocab_size = vocab_size.max(bound);
        }
        for name in [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<pad>",
            "<|pad|>",
            "<bos>",
            "<eos>",
            "<unk>",
        ] {
            if let Some(&id) = vocab.get(name) {
                special_tokens.entry(name.to_string()).or_insert(id);
            }
        }

        let pad_id = known_special_id(&vocab, &["<|pad|>", "<pad>", "[PAD]"])
            .or_else(|| known_special_id(&special_tokens, &["<|pad|>", "<pad>"]))
            .or_else(|| known_special_id(&vocab, &["<|endoftext|>", "</s>"]))
            .unwrap_or(0);
        let unk_id = known_special_id(&vocab, &["<unk>", "[UNK]"]);
        let bos_id = known_special_id(&vocab, &["<bos>", "<s>"]);
        let eos_id = known_special_id(&vocab, &["<eos>", "</s>", "<|endoftext|>"]);

        let mut special_tokens_sorted: Vec<String> = special_tokens.keys().cloned().collect();
        special_tokens_sorted.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

        let inner = BpeInner {
            vocab,
            id_to_token,
            vocab_size,
            merges: merge_ranks,
            byte_encoder: bytes_to_unicode(),
            special_tokens,
            special_tokens_sorted,
            normalized_tokens: Vec::new(),
            added_render,
            special_skip_ids,
            pad_id,
            unk_id,
            bos_id,
            eos_id,
            add_bos: false,
            add_eos: false,
            ignore_merges,
            // #330: default to the GPT-2 regex pretokenizer, not the naive
            // `byte_level_pretokenize` heuristic. Every real GPT-2-format
            // tokenizer HF ships (raw vocab.json+merges.txt with no
            // tokenizer.json, or a tokenizer.json declaring
            // `"pre_tokenizer": {"type": "ByteLevel"}`) uses the standard
            // GPT-2 regex for word-boundary splitting: it's what the "slow"
            // Python `GPT2Tokenizer` implements directly, and it's what the
            // fast `ByteLevel` pre_tokenizer's `use_regex` flag defaults to
            // (`true`) when absent, which is the case for both `gpt2` and
            // `roberta-base` on the Hub. `from_tokenizer_json_str` below can
            // still detect an explicit regex `Split`/`Sequence` pre_tokenizer
            // and set this mode explicitly, but when there is no
            // pre_tokenizer metadata to inspect at all — the case this
            // default governs — GPT-2 regex is the correct assumption, not
            // the hand-rolled fallback.
            pre_tokenize_mode: PreTokenizeMode::Gpt4Regex,
            nfc: false,
            max_seq_len,
            cache: ThreadSafeLruCache::new(cache_capacity),
            newline_boundary: OnceLock::new(),
        };

        let tokenizer = Self {
            inner: Arc::new(inner),
        };
        drop(tokenizer.newline_boundary_table());
        Ok(tokenizer)
    }

    fn rebuilt_inner(&self) -> BpeInner {
        BpeInner {
            vocab: self.inner.vocab.clone(),
            id_to_token: self.inner.id_to_token.clone(),
            vocab_size: self.inner.vocab_size,
            merges: self.inner.merges.clone(),
            byte_encoder: self.inner.byte_encoder.clone(),
            special_tokens: self.inner.special_tokens.clone(),
            special_tokens_sorted: self.inner.special_tokens_sorted.clone(),
            normalized_tokens: self.inner.normalized_tokens.clone(),
            added_render: self.inner.added_render.clone(),
            special_skip_ids: self.inner.special_skip_ids.clone(),
            pad_id: self.inner.pad_id,
            unk_id: self.inner.unk_id,
            bos_id: self.inner.bos_id,
            eos_id: self.inner.eos_id,
            add_bos: self.inner.add_bos,
            add_eos: self.inner.add_eos,
            ignore_merges: self.inner.ignore_merges,
            pre_tokenize_mode: self.inner.pre_tokenize_mode.clone(),
            nfc: self.inner.nfc,
            max_seq_len: self.inner.max_seq_len,
            cache: self.inner.cache.clone(),
            newline_boundary: self.inner.newline_boundary.clone(),
        }
    }

    /// **Unstable**: clone tokenizer with a new max sequence length.
    pub fn with_max_seq_len(&self, max_seq_len: usize) -> Self {
        let mut inner = self.rebuilt_inner();
        inner.max_seq_len = max_seq_len;
        Self {
            inner: Arc::new(inner),
        }
    }

    /// **Unstable**: clone tokenizer with a different unknown token.
    pub fn with_unk_token(&self, token: &str) -> Self {
        self.with_unk_id(self.inner.vocab.get(token).copied())
    }

    fn with_unk_id(&self, unk_id: Option<u32>) -> Self {
        let mut inner = self.rebuilt_inner();
        inner.unk_id = unk_id;
        Self {
            inner: Arc::new(inner),
        }
    }

    /// **Unstable**: enable EOS appending for last-token pooling (decoder-only embedding models).
    ///
    /// Required for decoder-only embedding models (e.g., Qwen3-Embedding) that
    /// use last-token pooling: the EOS token (`<|endoftext|>`) provides a
    /// learned summary representation. Without it, last-token pooling grabs
    /// a random content token, producing poorly discriminative embeddings.
    pub fn with_add_eos(self) -> Self {
        let mut inner = self.rebuilt_inner();
        inner.add_eos = true;
        Self {
            inner: Arc::new(inner),
        }
    }

    #[cfg(test)]
    fn with_eos_id(self, eos_id: u32) -> Self {
        let mut inner = self.rebuilt_inner();
        inner.eos_id = Some(eos_id);
        Self {
            inner: Arc::new(inner),
        }
    }

    #[cfg(test)]
    fn with_pre_tokenize_mode(self, mode: PreTokenizeMode) -> Self {
        let mut inner = self.rebuilt_inner();
        inner.pre_tokenize_mode = mode;
        Self {
            inner: Arc::new(inner),
        }
    }

    /// **Unstable**: configured maximum sequence length.
    pub fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len
    }

    /// **Unstable**: token id span: one more than the largest vocabulary or added-token id,
    /// and never less than the vocabulary length.
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    /// **Unstable**: reverse lookup; internal id_to_token table layout may change.
    ///
    /// Reverse lookup for debugging.
    pub fn token_for_id(&self, id: u32) -> Option<&str> {
        // An id `added_tokens` marks special stays swallowed even when it also
        // exists in the base `vocab` -- checked first so that case can never fall
        // through to the base-vocab spelling below (#1722). Added tokens with
        // `special=false` (think/tool/FIM markers) live beyond the base range, so
        // fall back to `added_render` to render them as text instead of dropping
        // them.
        if self.inner.special_skip_ids.contains(&id) {
            return None;
        }
        self.inner
            .id_to_token
            .get(id as usize)
            .map(String::as_str)
            .or_else(|| self.inner.added_render.get(&id).map(String::as_str))
    }

    /// **Unstable**: look up special token ID by name; set of known special tokens may change.
    ///
    /// Look up special token ID by name (e.g. "<|im_end|>").
    pub fn special_token_id(&self, name: &str) -> Option<u32> {
        self.inner.special_tokens.get(name).copied()
    }

    /// Look up a token ID by its exact rendered spelling (e.g. `"</think>"`,
    /// `"<|im_end|>"`), not by decoded/detokenized text. `content` must match
    /// the literal token string as it appears in the tokenizer's vocabulary or
    /// added-tokens table -- it is never partial text, a text fragment
    /// containing the token plus surrounding characters, or output that has
    /// passed through [`Self::token_for_id`] / decoding.
    ///
    /// Lookup precedence (first match wins):
    /// 1. `special_tokens` -- the fast-path table for tokens marked
    ///    `special: true` in `tokenizer.json` (e.g. `<|im_end|>`).
    /// 2. `vocab` -- the base BPE vocabulary (a `</think>`-style marker can
    ///    live here if the tokenizer declares it as an ordinary vocab entry
    ///    rather than a `special_tokens` entry or an added token).
    /// 3. `added_render` -- added tokens with `special: false` (e.g.
    ///    `<think>`/`</think>`, `<tool_call>`, FIM markers); this tier is an
    ///    O(added_render.len()) linear scan, the only one of the three.
    ///
    /// This is the single resolution path for the `</think>` reasoning-close
    /// marker: the reasoning-close resolver in the inference engine (the
    /// actual generation-time validation, shared by the CPU and Metal decode
    /// loops) and the Metal cross-turn prefix-cache fingerprint
    /// (`cross_turn_metadata`) both call this directly rather than each
    /// owning a separate cached/uncached copy of the lookup.
    ///
    /// EVERY matching id is returned, not the first, and the tiers make that
    /// distinction load-bearing rather than pedantic: `vocab` and
    /// `rendered_added` are independent constructor inputs with nothing
    /// reconciling them, and added-token ids deliberately live beyond the base
    /// vocabulary range, so one spelling can carry *different* ids in two tiers.
    /// A caller that took only the head would silently discard the rest, and the
    /// model could then emit a discarded alias that renders as the marker while
    /// an id comparison against the head says it did not. Collapsing to a single
    /// id is therefore only sound once a caller has established there is exactly
    /// one, which is why no single-id accessor exists here: the check and the
    /// lookup would be separable, and separable is how they drift.
    pub(crate) fn token_ids_for_content(&self, content: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = Vec::new();
        for id in self
            .inner
            .special_tokens
            .get(content)
            .into_iter()
            .chain(self.inner.vocab.get(content))
            .copied()
            .chain(
                self.inner
                    .added_render
                    .iter()
                    .filter(|(_, token)| token.as_str() == content)
                    .map(|(&id, _)| id),
            )
        {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        ids
    }

    /// **Unstable**: return the byte representation of every model token ID.
    ///
    /// `vocab_bytes(vocab_size)?[i]` is the byte sequence that token `i` decodes
    /// to. Base BPE entries use GPT-2 byte-level reversal; renderable added tokens
    /// use their literal UTF-8 bytes. Unknown and skipped control-token slots are
    /// empty so grammar masking fails closed across the model's full logit space --
    /// including a `special: true` added-token id that also exists in the base
    /// `vocab` (gets no bytes regardless of its base-vocab spelling), and a
    /// base-vocab token containing a character outside the 256-entry GPT-2
    /// byte-level alphabet (gets no bytes rather than a partially-decoded,
    /// possibly-colliding sequence) (#1722).
    ///
    /// Used by `GrammarEngine::new` in the inference engine to build
    /// the precomputed vocabulary partition for grammar-constrained decoding (ADR-046).
    ///
    /// Cost: O(vocab_size) — called once at engine initialisation.
    pub fn vocab_bytes(&self, vocab_size: usize) -> Result<Vec<Vec<u8>>, InferenceError> {
        let required_vocab_size = self
            .inner
            .special_tokens
            .values()
            .chain(self.inner.added_render.keys())
            .copied()
            .max()
            .map_or(0usize, |id| id as usize + 1);
        let required_vocab_size = self.inner.id_to_token.len().max(required_vocab_size);
        if vocab_size < required_vocab_size {
            return Err(InferenceError::Tokenizer(format!(
                "model vocabulary size {vocab_size} cannot represent tokenizer token ID {}",
                required_vocab_size - 1
            )));
        }

        let byte_decoder = byte_decoder();
        let mut vocab_bytes = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let mut bytes = Vec::new();
            self.append_token_bytes(id as u32, &byte_decoder, &mut bytes);
            vocab_bytes.push(bytes);
        }
        Ok(vocab_bytes)
    }

    /// **Unstable**: resolve one token ID to the exact bytes it emits.
    ///
    /// Base BPE entries are GPT-2 byte-decoded. Added tokens with `special=false`
    /// are returned as literal UTF-8, while unknown and skipped special IDs return
    /// `None` -- even when the special id also exists in the base `vocab`. A
    /// base-vocab entry containing a character outside the byte-level alphabet
    /// also returns `None` rather than a partial decode (#1722).
    pub fn token_bytes_for_id(&self, id: u32) -> Option<Vec<u8>> {
        let byte_decoder = byte_decoder();
        let mut bytes = Vec::new();
        self.append_token_bytes(id, &byte_decoder, &mut bytes)
            .then_some(bytes)
    }

    /// **Unstable**: per-id newline table for reasoning-close deferral.
    ///
    /// The table is built when the tokenizer is constructed and cached on its
    /// shared internals, so a cloned tokenizer observes the same table and a
    /// loaded tokenizer pays for it at most once. Ids outside the table are
    /// not consulted and therefore are not boundaries.
    pub(crate) fn newline_boundary_table(&self) -> Arc<[bool]> {
        self.inner
            .newline_boundary
            .get_or_init(|| {
                let byte_decoder = byte_decoder();
                let mut len = self.inner.id_to_token.len();
                if let Some(max_added) = self.inner.added_render.keys().max() {
                    let required = (*max_added as usize).saturating_add(1);
                    if required <= len.saturating_mul(16) {
                        len = len.max(required);
                    }
                }
                let mut table = vec![false; len];
                let mut bytes = Vec::new();
                for (id, boundary) in table.iter_mut().enumerate() {
                    bytes.clear();
                    if self.append_token_bytes(id as u32, &byte_decoder, &mut bytes) {
                        *boundary = bytes.contains(&b'\n');
                    }
                }
                Arc::from(table)
            })
            .clone()
    }

    pub(crate) fn append_token_bytes(
        &self,
        id: u32,
        byte_decoder: &HashMap<char, u8>,
        out: &mut Vec<u8>,
    ) -> bool {
        // An id `added_tokens` marks special must contribute no bytes even when
        // it also exists in the base `vocab` -- checked before the base-vocab
        // fallback below so that case can never leak the base-vocab spelling
        // into the grammar byte table or decoded output (#1722). This is the
        // single call site every consumer of token bytes goes through (the
        // grammar vocabulary in `vocab_bytes`, `token_bytes_for_id`, this
        // tokenizer's own `decode`, and the streaming detokenizer), so masking
        // here masks it everywhere uniformly.
        if self.inner.special_skip_ids.contains(&id) {
            return false;
        }
        if let Some(content) = self.inner.added_render.get(&id) {
            out.extend_from_slice(content.as_bytes());
            return true;
        }
        let Some(token_str) = self.inner.id_to_token.get(id as usize) else {
            return false;
        };
        // A base-vocab token containing a character outside the 256-entry
        // GPT-2 byte-level alphabet is masked in full rather than partially
        // decoded: `append_byte_decoded_token_bytes`'s `filter_map` drops only
        // the unmappable characters, which would let this token decode to
        // fewer bytes than its spelling implies and collide with an unrelated
        // token that decodes to that same shortened sequence (#1722). Masking
        // the whole token here -- exactly like a special id above -- closes
        // that gap without refusing tokenizers this loader already accepts:
        // non-byte-level test/synthetic vocabularies (e.g. a raw `" "` token)
        // construct and tokenize as before, they just never contribute bytes
        // to decode/grammar output for that one id.
        if !token_str.chars().all(|ch| byte_decoder.contains_key(&ch)) {
            return false;
        }
        append_byte_decoded_token_bytes(token_str, byte_decoder, out);
        true
    }

    /// Largest number of input-text bytes a single produced token can cover.
    ///
    /// Lets a caller lower-bound a token count from a raw byte length without
    /// tokenizing: no produced token spans more than this, so the token count is at
    /// least `ceil(bytes / span)`. Base vocabulary entries are measured by decoded
    /// byte length; special and added tokens are measured by their content string
    /// length instead, because `match_special` consumes the matched literal text
    /// while the token id itself may decode to fewer bytes than that (a control
    /// token marked special decodes to none at all).
    pub(crate) fn max_token_byte_span(&self) -> usize {
        let byte_decoder = byte_decoder();
        let mut span = 0usize;
        let mut bytes = Vec::new();
        for id in 0..self.inner.id_to_token.len() {
            bytes.clear();
            if self.append_token_bytes(id as u32, &byte_decoder, &mut bytes) {
                span = span.max(bytes.len());
            }
        }
        for content in self
            .inner
            .special_tokens
            .keys()
            .chain(self.inner.added_render.values())
        {
            span = span.max(content.len());
        }
        span
    }

    #[cfg(test)]
    fn tokenize_to_ids(&self, text: &str) -> Vec<u32> {
        let mut scratch = TokenizeScratch::default();
        self.tokenize_to_ids_into(text, &mut scratch).0
    }

    pub(crate) fn tokenize_fragments_with_inserted_ids(
        &self,
        before: &str,
        inserted_ids: &[u32],
        after: &str,
    ) -> Vec<u32> {
        let mut scratch = TokenizeScratch::default();
        scratch.ids.clear();
        if self.inner.add_bos
            && let Some(bos_id) = self.inner.bos_id
        {
            scratch.ids.push(bos_id);
        }
        self.tokenize_text_into(before, &mut scratch);
        scratch.ids.extend_from_slice(inserted_ids);
        self.tokenize_text_into(after, &mut scratch);
        if self.inner.add_eos
            && let Some(eos_id) = self.inner.eos_id
        {
            scratch.ids.push(eos_id);
        }
        scratch.ids
    }

    /// The ids of `text` encoded as ordinary text. No added token is matched, so an added
    /// token's spelling inside `text` becomes the ids of its characters. No begin- or
    /// end-of-sequence id is added and nothing is truncated.
    pub(crate) fn encode_text_without_added_tokens(&self, text: &str) -> Vec<u32> {
        let mut scratch = TokenizeScratch::default();
        if !text.is_empty() {
            self.tokenize_regular_segment_into(text, &mut scratch);
        }
        scratch.ids
    }

    /// The added tokens the file does not mark special, as `(spelling, id)` pairs, without those
    /// whose spelling is in `excluded`, longest spelling first.
    pub(crate) fn non_special_added_tokens(&self, excluded: &[&str]) -> Vec<(String, u32)> {
        let mut tokens: Vec<(String, u32)> = self
            .inner
            .added_render
            .iter()
            .filter(|(_, spelling)| !spelling.is_empty() && !excluded.contains(&spelling.as_str()))
            .map(|(&id, spelling)| (spelling.clone(), id))
            .collect();
        tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        tokens
    }

    /// The ids of `text` with each spelling in `tokens` encoded as its id, trying longer
    /// spellings first as [`Self::non_special_added_tokens`] orders them. Every other added
    /// token's spelling becomes the ids of its characters. No begin- or end-of-sequence id is
    /// added and nothing is truncated.
    pub(crate) fn encode_text_with_added_tokens(
        &self,
        text: &str,
        tokens: &[(String, u32)],
    ) -> Vec<u32> {
        let mut scratch = TokenizeScratch::default();
        let mut segment_start = 0usize;
        let mut pos = 0usize;
        while pos < text.len() {
            let tail = &text[pos..];
            if let Some((spelling, id)) = tokens
                .iter()
                .find(|(spelling, _)| !spelling.is_empty() && tail.starts_with(spelling.as_str()))
            {
                if segment_start < pos {
                    self.tokenize_regular_segment_into(&text[segment_start..pos], &mut scratch);
                }
                scratch.ids.push(*id);
                pos += spelling.len();
                segment_start = pos;
                continue;
            }
            let Some(ch) = tail.chars().next() else {
                break;
            };
            pos += ch.len_utf8();
        }
        if segment_start < text.len() {
            self.tokenize_regular_segment_into(&text[segment_start..], &mut scratch);
        }
        scratch.ids
    }

    /// Tokenizes into `scratch.ids`, returning the resulting ids and the
    /// pre-truncation token count (equal to `ids.len()` unless truncation to
    /// `max_seq_len` was applied, in which case it reports the larger,
    /// pre-truncation count -- including the EOS token when `add_eos` adds one).
    fn tokenize_to_ids_into(&self, text: &str, scratch: &mut TokenizeScratch) -> (Vec<u32>, usize) {
        scratch.ids.clear();
        if self.inner.add_bos
            && let Some(bos_id) = self.inner.bos_id
        {
            scratch.ids.push(bos_id);
        }

        self.tokenize_text_into(text, scratch);

        let pre_truncation_len = if self.inner.add_eos && self.inner.eos_id.is_some() {
            scratch.ids.len() + 1
        } else {
            scratch.ids.len()
        };

        if self.inner.add_eos {
            if let Some(eos_id) = self.inner.eos_id {
                if scratch.ids.len() >= self.inner.max_seq_len {
                    warn!(
                        original_len = scratch.ids.len().saturating_add(1),
                        max_seq_len = self.inner.max_seq_len,
                        "truncating BPE tokenized input to preserve EOS within max_seq_len"
                    );
                }
                push_eos_preserving_limit(&mut scratch.ids, eos_id, self.inner.max_seq_len);
            } else if scratch.ids.len() > self.inner.max_seq_len {
                warn!(
                    original_len = scratch.ids.len(),
                    max_seq_len = self.inner.max_seq_len,
                    "truncating BPE tokenized input to max_seq_len"
                );
                scratch.ids.truncate(self.inner.max_seq_len);
            }
        } else if scratch.ids.len() > self.inner.max_seq_len {
            warn!(
                original_len = scratch.ids.len(),
                max_seq_len = self.inner.max_seq_len,
                "truncating BPE tokenized input to max_seq_len"
            );
            scratch.ids.truncate(self.inner.max_seq_len);
        }

        (scratch.ids.clone(), pre_truncation_len)
    }

    fn tokenize_text_into(&self, text: &str, scratch: &mut TokenizeScratch) {
        let mut segment_start = 0usize;
        let mut pos = 0usize;
        while pos < text.len() {
            if let Some((special_end, special_id)) = self.match_special(text, pos) {
                if segment_start < pos {
                    self.tokenize_between_added_tokens_into(&text[segment_start..pos], scratch);
                }
                scratch.ids.push(special_id);
                pos = special_end;
                segment_start = pos;
                continue;
            }

            let Some(ch) = text[pos..].chars().next() else {
                break;
            };
            pos += ch.len_utf8();
        }

        if segment_start < text.len() {
            self.tokenize_between_added_tokens_into(&text[segment_start..], scratch);
        }
    }

    /// Encodes the text between two added tokens matched in the raw text. When the file marks
    /// added tokens `normalized: true`, the text is normalized first and those tokens are
    /// matched in the result, leftmost and then longest, as the reference tokenizer's second
    /// added-token pass does.
    #[inline]
    fn tokenize_between_added_tokens_into(&self, text: &str, scratch: &mut TokenizeScratch) {
        if self.inner.normalized_tokens.is_empty() {
            self.tokenize_regular_segment_into(text, scratch);
        } else {
            self.tokenize_with_normalized_added_tokens_into(text, scratch);
        }
    }

    /// The `normalized: true` case of [`Self::tokenize_between_added_tokens_into`], kept out of
    /// line so the common case without such tokens stays a direct call.
    #[inline(never)]
    fn tokenize_with_normalized_added_tokens_into(
        &self,
        text: &str,
        scratch: &mut TokenizeScratch,
    ) {
        let composed: String;
        let text = if self.inner.nfc && !is_nfc(text) {
            composed = text.nfc().map(|(ch, _)| ch).collect();
            composed.as_str()
        } else {
            text
        };
        let mut segment_start = 0usize;
        let mut pos = 0usize;
        while pos < text.len() {
            let tail = &text[pos..];
            if let Some((spelling, id)) = self
                .inner
                .normalized_tokens
                .iter()
                .find(|(spelling, _)| tail.starts_with(spelling.as_str()))
            {
                if segment_start < pos {
                    self.tokenize_regular_segment_into(&text[segment_start..pos], scratch);
                }
                scratch.ids.push(*id);
                pos += spelling.len();
                segment_start = pos;
                continue;
            }
            let Some(ch) = tail.chars().next() else {
                break;
            };
            pos += ch.len_utf8();
        }
        if segment_start < text.len() {
            self.tokenize_regular_segment_into(&text[segment_start..], scratch);
        }
    }

    fn tokenize_regular_segment_into(&self, text: &str, scratch: &mut TokenizeScratch) {
        let composed: String;
        let text = if self.inner.nfc && !is_nfc(text) {
            composed = text.nfc().map(|(ch, _)| ch).collect();
            composed.as_str()
        } else {
            text
        };
        let pieces = match &self.inner.pre_tokenize_mode {
            PreTokenizeMode::Gpt4Regex => gpt4_regex_pretokenize(text),
            PreTokenizeMode::Qwen35 => qwen35_pretokenize(text),
            PreTokenizeMode::Declared(split) => split.split(text),
        };
        for piece in pieces {
            let encoded = self.inner.ignore_merges.then(|| self.byte_encode(&piece));
            if let Some(encoded) = &encoded
                && let Some(&id) = self.inner.vocab.get(encoded)
            {
                scratch.ids.push(id);
                continue;
            }
            if let Some(cached) = self.inner.cache.get(&piece) {
                scratch.ids.extend(cached.iter().copied());
                continue;
            }

            scratch.word_ids.clear();
            let encoded = encoded.unwrap_or_else(|| self.byte_encode(&piece));
            self.encode_piece_to_ids(&encoded, &mut scratch.word_ids);
            self.inner.cache.insert(piece, scratch.word_ids.clone());
            scratch.ids.extend(scratch.word_ids.iter().copied());
        }
    }

    fn match_special(&self, text: &str, pos: usize) -> Option<(usize, u32)> {
        let tail = &text[pos..];
        for token in &self.inner.special_tokens_sorted {
            if tail.starts_with(token)
                && let Some(&id) = self.inner.special_tokens.get(token)
            {
                return Some((pos + token.len(), id));
            }
        }
        None
    }

    fn encode_piece_to_ids(&self, encoded: &str, out: &mut Vec<u32>) {
        let merged = self.bpe_merge(encoded);
        for token in merged {
            if let Some(&id) = self.inner.vocab.get(token.as_str()) {
                out.push(id);
                continue;
            }

            // Byte-fallback: decompose the unmatched token into single
            // characters. Commit only if EVERY character resolves — a partial
            // match must roll back, otherwise the resolved ids are orphaned
            // alongside the <unk> pushed below.
            let fallback_start = out.len();
            let mut recovered = true;
            for ch in token.chars() {
                let one = ch.to_string();
                if let Some(&id) = self.inner.vocab.get(one.as_str()) {
                    out.push(id);
                } else {
                    recovered = false;
                    break;
                }
            }
            if recovered {
                continue;
            }
            out.truncate(fallback_start);

            if let Some(unk_id) = self.inner.unk_id {
                out.push(unk_id);
            }
        }
    }

    fn byte_encode(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        for &byte in text.as_bytes() {
            out.push(self.inner.byte_encoder[byte as usize]);
        }
        out
    }

    fn merge_rank(&self, left: &str, right: &str) -> Option<usize> {
        self.inner
            .merges
            .get(left)
            .and_then(|inner| inner.get(right))
            .copied()
    }

    fn push_candidate(&self, nodes: &[BpeNode], heap: &mut BinaryHeap<Candidate>, left: usize) {
        let Some(right) = nodes[left].next else {
            return;
        };
        if !nodes[left].alive || !nodes[right].alive {
            return;
        }
        let Some(rank) = self.merge_rank(nodes[left].token.as_str(), nodes[right].token.as_str())
        else {
            return;
        };
        heap.push(Candidate {
            rank,
            left,
            right,
            left_version: nodes[left].version,
            right_version: nodes[right].version,
        });
    }

    fn bpe_merge(&self, encoded: &str) -> Vec<String> {
        let mut nodes: Vec<BpeNode> = encoded
            .chars()
            .enumerate()
            .map(|(idx, ch)| BpeNode {
                token: ch.to_string(),
                prev: idx.checked_sub(1),
                next: None,
                alive: true,
                version: 0,
            })
            .collect();

        if nodes.is_empty() {
            return Vec::new();
        }
        for idx in 0..nodes.len().saturating_sub(1) {
            nodes[idx].next = Some(idx + 1);
        }

        let mut heap = BinaryHeap::new();
        for idx in 0..nodes.len().saturating_sub(1) {
            self.push_candidate(&nodes, &mut heap, idx);
        }

        while let Some(candidate) = heap.pop() {
            if candidate.left >= nodes.len() || candidate.right >= nodes.len() {
                continue;
            }
            let left = &nodes[candidate.left];
            let right = &nodes[candidate.right];
            if !left.alive
                || !right.alive
                || left.next != Some(candidate.right)
                || left.version != candidate.left_version
                || right.version != candidate.right_version
            {
                continue;
            }

            let right_next = nodes[candidate.right].next;
            let right_token = nodes[candidate.right].token.clone();
            nodes[candidate.left].token.push_str(right_token.as_str());
            nodes[candidate.left].version = nodes[candidate.left].version.wrapping_add(1);
            nodes[candidate.left].next = right_next;

            if let Some(next) = right_next {
                nodes[next].prev = Some(candidate.left);
                // NOTE: do NOT bump next.version here — its *token* hasn't changed,
                // only its prev pointer.  Bumping it would invalidate still-valid
                // candidates (next, next.next) already in the priority queue.
            }

            nodes[candidate.right].alive = false;
            nodes[candidate.right].version = nodes[candidate.right].version.wrapping_add(1);

            if let Some(prev) = nodes[candidate.left].prev {
                self.push_candidate(&nodes, &mut heap, prev);
            }
            self.push_candidate(&nodes, &mut heap, candidate.left);
        }

        let mut first = 0usize;
        while first < nodes.len() && !nodes[first].alive {
            first += 1;
        }
        if first >= nodes.len() {
            return Vec::new();
        }

        let mut out = Vec::new();
        let mut current = Some(first);
        while let Some(idx) = current {
            if nodes[idx].alive {
                out.push(nodes[idx].token.clone());
            }
            current = nodes[idx].next;
        }
        out
    }
}

impl Tokenizer for BpeTokenizer {
    fn embedding_settings(&self) -> Option<Vec<(String, crate::common::TokenizerPolicyValue)>> {
        use crate::common::{TokenizerPolicyValue as V, report_id, report_tokens};
        let mut settings = vec![
            (
                "max_seq_len".into(),
                V::Unsigned(self.inner.max_seq_len as u64),
            ),
            (
                "vocab_size".into(),
                V::Unsigned(self.inner.id_to_token.len() as u64),
            ),
            ("program".into(), V::String("bpe-single-v3".into())),
            ("ignore_merges".into(), V::Boolean(self.inner.ignore_merges)),
            ("add_bos".into(), V::Boolean(self.inner.add_bos)),
            ("add_eos".into(), V::Boolean(self.inner.add_eos)),
        ];
        for (key, id) in [
            ("pad", Some(self.inner.pad_id)),
            ("unk", self.inner.unk_id),
            ("bos", self.inner.bos_id),
            ("eos", self.inner.eos_id),
        ] {
            report_id(&mut settings, key, id);
        }
        let pretokenizer = match &self.inner.pre_tokenize_mode {
            PreTokenizeMode::Gpt4Regex => "gpt4-regex".to_string(),
            PreTokenizeMode::Qwen35 => format!("regex:{QWEN35_SPLIT_PATTERN}"),
            PreTokenizeMode::Declared(split) => format!("regex:{}", split.pattern()),
        };
        settings.push(("pretokenizer".into(), V::String(pretokenizer)));
        // Reported only when declared, so a tokenizer whose ids did not change keeps its identity.
        if self.inner.nfc {
            settings.push(("normalizer".into(), V::String("nfc".into())));
        }
        report_tokens(&mut settings, "special", &self.inner.special_tokens);
        // Reported only when declared, so a tokenizer whose ids did not change keeps its identity.
        if !self.inner.normalized_tokens.is_empty() {
            let mut normalized = HashMap::new();
            for (spelling, id) in &self.inner.normalized_tokens {
                normalized.entry(spelling.clone()).or_insert(*id);
            }
            report_tokens(&mut settings, "normalized_added", &normalized);
        }
        Some(settings)
    }
    fn tokenize(&self, text: &str) -> TokenizedInput {
        let mut scratch = TokenizeScratch::default();
        let (ids, pre_truncation_len) = self.tokenize_to_ids_into(text, &mut scratch);
        pad_ids(
            ids,
            self.inner.max_seq_len,
            self.inner.pad_id,
            pre_truncation_len,
        )
    }

    fn tokenize_batch(&self, texts: &[&str]) -> Vec<TokenizedInput> {
        if texts.is_empty() {
            return Vec::new();
        }
        let mut scratch = TokenizeScratch::default();
        let mut max_len = 0usize;
        let mut all = Vec::with_capacity(texts.len());
        for text in texts {
            let (ids, pre_truncation_len) = self.tokenize_to_ids_into(text, &mut scratch);
            max_len = max_len.max(ids.len());
            all.push((ids, pre_truncation_len));
        }
        all.into_iter()
            .map(|(ids, pre_truncation_len)| {
                pad_ids(ids, max_len, self.inner.pad_id, pre_truncation_len)
            })
            .collect()
    }

    fn decode(&self, ids: &[u32]) -> Option<String> {
        let byte_decoder = byte_decoder();
        let mut bytes = Vec::new();
        for &id in ids {
            self.append_token_bytes(id, &byte_decoder, &mut bytes);
        }
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len
    }

    fn with_max_seq_len_boxed(&self, max_seq_len: usize) -> Option<Box<dyn Tokenizer>> {
        Some(Box::new(self.with_max_seq_len(max_seq_len)))
    }
}

fn validate_bpe_model_fields(root: &JsonValue) -> Result<(), InferenceError> {
    for field in ["continuing_subword_prefix", "end_of_word_suffix"] {
        match json_path(root, &["model", field]) {
            None | Some(JsonValue::Null) => {}
            Some(JsonValue::String(value)) if value.is_empty() => {}
            _ => {
                return Err(InferenceError::Tokenizer(format!(
                    "unsupported BPE model field {field}: expected an empty string or null"
                )));
            }
        }
    }
    for field in ["fuse_unk", "byte_fallback"] {
        match json_path(root, &["model", field]) {
            None | Some(JsonValue::Null) | Some(JsonValue::Bool(false)) => {}
            _ => {
                return Err(InferenceError::Tokenizer(format!(
                    "unsupported BPE model field {field}: expected false or null"
                )));
            }
        }
    }
    match json_path(root, &["model", "dropout"]) {
        None | Some(JsonValue::Null) => {}
        Some(JsonValue::Number(value)) if *value == 0.0 => {}
        _ => {
            return Err(InferenceError::Tokenizer(
                "unsupported BPE model field dropout: expected zero or null".into(),
            ));
        }
    }
    Ok(())
}

fn parse_merges_txt(text: &str) -> Vec<(String, String)> {
    let mut merges = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(left) = parts.next() else { continue };
        let Some(right) = parts.next() else { continue };
        merges.push((left.to_string(), right.to_string()));
    }
    merges
}

/// Shared with the additive Gemma BPE path (`tokenizer::gemma_bpe`), which
/// parses the same `tokenizer.json` `model.merges` shape but builds its own
/// merge-rank table and pretokenization pipeline; see ADR-082 G17.
pub(crate) fn parse_merges_json(
    value: &JsonValue,
) -> Result<Vec<(String, String)>, InferenceError> {
    let array = value.as_array().ok_or_else(|| {
        InferenceError::Tokenizer("expected tokenizer.json model.merges array".into())
    })?;
    let mut merges = Vec::with_capacity(array.len());
    for item in array {
        match item {
            JsonValue::String(value) => {
                let mut parts = value.split_whitespace();
                let left = parts.next().ok_or_else(|| {
                    InferenceError::Tokenizer(format!("invalid merge entry {value:?}"))
                })?;
                let right = parts.next().ok_or_else(|| {
                    InferenceError::Tokenizer(format!("invalid merge entry {value:?}"))
                })?;
                merges.push((left.to_string(), right.to_string()));
            }
            JsonValue::Array(items) if items.len() == 2 => {
                let left = items[0].as_str().ok_or_else(|| {
                    InferenceError::Tokenizer("invalid merge left operand".into())
                })?;
                let right = items[1].as_str().ok_or_else(|| {
                    InferenceError::Tokenizer("invalid merge right operand".into())
                })?;
                merges.push((left.to_string(), right.to_string()));
            }
            _ => {
                return Err(InferenceError::Tokenizer(
                    "unsupported tokenizer.json merge entry".into(),
                ));
            }
        }
    }
    Ok(merges)
}

#[expect(
    clippy::expect_used,
    reason = "the byte-to-unicode table is built from a fixed list of valid scalar values"
)]
fn bytes_to_unicode() -> Vec<char> {
    let mut bs = Vec::new();
    bs.extend(33u16..=126);
    bs.extend(161u16..=172);
    bs.extend(174u16..=255);

    let mut cs = bs.clone();
    let mut n = 0u16;
    for b in 0u16..=255u16 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut table = vec!['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        table[b as usize] =
            char::from_u32(c as u32).expect("invariant: byte-to-unicode codepoint is valid");
    }
    table
}

/// **Unstable**: byte-decode helper; encoding table and fallback behavior may change.
///
/// Reverse the GPT-2 byte-level encoding of a single BPE token string back to
/// its original raw bytes.
///
/// Unlike [`byte_decode_token`], this returns the exact bytes with no UTF-8
/// re-encoding step, so it is lossless even for a token that represents only
/// part of a multi-byte codepoint (common for byte-level BPE on CJK/emoji
/// text). Used by the `logprobs`/`top_logprobs` response `bytes` field
/// (#585), where callers reconstruct the original output byte-for-byte.
pub fn byte_decode_token_bytes(token_str: &str) -> Vec<u8> {
    let decoder = byte_decoder();
    let mut bytes = Vec::new();
    append_byte_decoded_token_bytes(token_str, &decoder, &mut bytes);
    bytes
}

fn byte_decoder() -> HashMap<char, u8> {
    bytes_to_unicode()
        .into_iter()
        .enumerate()
        .map(|(byte, ch)| (ch, byte as u8))
        .collect()
}

fn append_byte_decoded_token_bytes(
    token_str: &str,
    byte_decoder: &HashMap<char, u8>,
    out: &mut Vec<u8>,
) {
    out.extend(
        token_str
            .chars()
            .filter_map(|ch| byte_decoder.get(&ch).copied()),
    );
}

/// **Unstable**: byte-decode helper; encoding table and fallback behavior may change.
///
/// Decode a byte-encoded BPE token string back to UTF-8.
///
/// Lossy for a token that represents only part of a multi-byte codepoint —
/// see [`byte_decode_token_bytes`] for the byte-exact form.
pub fn byte_decode_token(token_str: &str) -> String {
    String::from_utf8_lossy(&byte_decode_token_bytes(token_str)).to_string()
}

/// The splitter for the regex `Split` a `tokenizer.json` declares, if it
/// declares one (#2911).
///
/// The hand-written splitter runs only the exact pattern it implements; any
/// other pattern runs as declared, and one this tokenizer cannot run is refused
/// rather than split by a different pattern. The `Split` must be `Isolated` and
/// not inverted, and a `Sequence` may hold one regex `Split`.
fn declared_pretokenize_mode(root: &JsonValue) -> Result<Option<PreTokenizeMode>, InferenceError> {
    let Some(pt) = root.get("pre_tokenizer") else {
        return Ok(None);
    };
    let splits: Vec<&JsonValue> = if is_regex_split_node(pt) {
        vec![pt]
    } else if pt.get("type").and_then(JsonValue::as_str) == Some("Sequence") {
        pt.get("pretokenizers")
            .and_then(JsonValue::as_array)
            .map(|children| {
                children
                    .iter()
                    .filter(|child| is_regex_split_node(child))
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let split = match splits.as_slice() {
        [] => return Ok(None),
        [split] => *split,
        _ => {
            return Err(InferenceError::Tokenizer(
                "tokenizer.json declares more than one regex Split pre_tokenizer; \
                 this tokenizer runs one"
                    .into(),
            ));
        }
    };
    let behavior = split.get("behavior").and_then(JsonValue::as_str);
    if behavior != Some("Isolated") {
        return Err(InferenceError::Tokenizer(format!(
            "tokenizer.json declares a regex Split with behavior {behavior:?}; \
             this tokenizer runs only Isolated"
        )));
    }
    match split.get("invert") {
        None | Some(JsonValue::Bool(false)) => {}
        Some(_) => {
            return Err(InferenceError::Tokenizer(
                "tokenizer.json declares an inverted regex Split; this tokenizer \
                 runs only invert: false"
                    .into(),
            ));
        }
    }
    let Some(pattern) = split
        .get("pattern")
        .and_then(|p| p.get("Regex"))
        .and_then(JsonValue::as_str)
    else {
        return Err(InferenceError::Tokenizer(
            "tokenizer.json regex Split pattern must be a string".into(),
        ));
    };
    if pattern == QWEN2_SPLIT_PATTERN {
        return Ok(Some(PreTokenizeMode::Gpt4Regex));
    }
    if pattern == QWEN35_SPLIT_PATTERN {
        return Ok(Some(PreTokenizeMode::Qwen35));
    }
    Ok(Some(PreTokenizeMode::Declared(Arc::new(
        DeclaredSplit::compile(pattern)?,
    ))))
}

/// Whether `tokenizer.json` declares NFC normalization, failing closed on any other
/// `normalizer`.
///
/// Accepted: an absent or null `normalizer`, `NFC`, and a non-empty `Sequence` whose
/// children are all `NFC`. The reference tokenizer normalizes the text between added
/// tokens before pre-tokenization, so a decomposed `e` followed by U+0301 encodes as the
/// composed U+00E9 does. This parser implements no other normalizer, and loading one
/// anyway would encode text the declared normalizer changes into different ids.
fn declares_nfc_normalizer(root: &JsonValue) -> Result<bool, InferenceError> {
    let normalizer = match root.get("normalizer") {
        None | Some(JsonValue::Null) => return Ok(false),
        Some(normalizer) => normalizer,
    };
    if is_nfc_normalizer_node(normalizer) {
        return Ok(true);
    }
    let node_type = normalizer
        .get("type")
        .and_then(JsonValue::as_str)
        .unwrap_or("<untyped>");
    let children = normalizer
        .get("normalizers")
        .and_then(JsonValue::as_array)
        .filter(|_| node_type == "Sequence");
    if let Some(children) = children
        && !children.is_empty()
        && children.iter().all(is_nfc_normalizer_node)
    {
        return Ok(true);
    }
    let described = match children {
        Some(children) => format!(
            "Sequence[{}]",
            children
                .iter()
                .map(|child| child
                    .get("type")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("<untyped>"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        None => node_type.to_string(),
    };
    Err(InferenceError::Tokenizer(format!(
        "tokenizer.json declares an unsupported BPE normalizer ({described}); only NFC is implemented, and encoding without the declared normalizer would produce different token ids"
    )))
}

/// The contents of the `added_tokens` entries marked `normalized: true`. The reference
/// tokenizer matches those in the normalized text between the other added tokens, each in its
/// own normalized spelling, and every other added token in the raw text. It refuses an entry
/// without the flag; here such an entry keeps the raw-text match. A later entry with the same
/// content overrides an earlier one, as in `parse_added_tokens`, and entries that function
/// skips are skipped here.
fn parse_normalized_added_contents(root: &JsonValue) -> Result<HashSet<String>, InferenceError> {
    let mut normalized = HashSet::new();
    let Some(array) = root.get("added_tokens").and_then(JsonValue::as_array) else {
        return Ok(normalized);
    };
    for object in array.iter().filter_map(JsonValue::as_object) {
        let Some(content) = object.get("content").and_then(JsonValue::as_str) else {
            continue;
        };
        if object
            .get("id")
            .and_then(JsonValue::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .is_none()
        {
            continue;
        }
        match object.get("normalized") {
            None | Some(JsonValue::Bool(false)) => {
                normalized.remove(content);
            }
            Some(JsonValue::Bool(true)) => {
                normalized.insert(content.to_owned());
            }
            Some(_) => {
                return Err(InferenceError::Tokenizer(format!(
                    "BPE added token {content:?} has a normalized flag that is not a boolean"
                )));
            }
        }
    }
    Ok(normalized)
}

/// Moves the added tokens whose content is in `normalized` from the raw-text match list to
/// `normalized_tokens`, each spelled as the declared normalizer writes its content. Equal
/// spellings are ordered by id so the match does not depend on hash order.
fn match_after_normalizing(inner: &mut BpeInner, normalized: &HashSet<String>) {
    inner
        .special_tokens_sorted
        .retain(|token| !normalized.contains(token));
    let mut tokens: Vec<(String, u32)> = normalized
        .iter()
        .filter_map(|content| {
            let id = *inner.special_tokens.get(content)?;
            let spelling: String = if inner.nfc {
                content.as_str().nfc().map(|(ch, _)| ch).collect()
            } else {
                content.clone()
            };
            (!spelling.is_empty()).then_some((spelling, id))
        })
        .collect();
    tokens.sort_by(|a, b| {
        b.0.len()
            .cmp(&a.0.len())
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
    inner.normalized_tokens = tokens;
}

fn is_nfc_normalizer_node(node: &JsonValue) -> bool {
    node.get("type").and_then(JsonValue::as_str) == Some("NFC")
}

/// Fail closed on explicit `tokenizer.json` `pre_tokenizer` metadata this
/// parser does not support (#330).
///
/// `from_vocab_and_merges_with_config` defaults to `Gpt4Regex`
/// pre-tokenization, and only a regex `Split` (see
/// `declared_pretokenize_mode` above) changes it. Without this check an
/// explicit-but-unrecognized `pre_tokenizer` would silently fall through to
/// the `Gpt4Regex` default rather than erroring — including
/// `ByteLevel(use_regex=false)`, whose whole point (per HF's
/// `tokenizers::pre_tokenizers::byte_level::ByteLevel`) is to *skip* regex
/// splitting entirely. Splitting anyway produces silently wrong token ids
/// (a merge that should fire across a former word boundary cannot).
///
/// Accept/reject matrix:
/// - `pre_tokenizer` absent -> accept (the #330 raw-vocab default; no
///   metadata to contradict `Gpt4Regex`).
/// - Top-level recognized regex `Split` -> accept.
/// - `Sequence` -> accept only if EVERY child is individually supported,
///   walked left-to-right: a child is supported if it is itself a
///   recognized regex `Split`, OR a `ByteLevel` with `use_regex`
///   absent/`true` in a sequence that declares no regex `Split` (with one,
///   HF would split every piece again by the byte-level regex, which this
///   tokenizer does not run after a declared `Split`), OR a
///   `ByteLevel{use_regex:false}` that is preceded
///   (earlier in the same sequence) by a supported regex `Split` — this is
///   the real Qwen/Qwen3-Embedding shape,
///   `Sequence[Split{pattern.Regex}, ByteLevel{use_regex:false}]`, because
///   the leading `Split` already establishes the correct segmentation and
///   the trailing `ByteLevel(use_regex:false)` is just "don't split again".
///   Any other/unsupported sibling (e.g. `Metaspace`, `Whitespace`) rejects
///   the whole sequence even when another child is a regex `Split` — a
///   `Split` does not override later pre-tokenizer behavior (#330).
/// - Bare top-level `ByteLevel` with `use_regex` absent or `true` -> accept
///   (HF's default `use_regex=true` is exactly what `Gpt4Regex`
///   approximates; this is the common gpt2/roberta Hub shape).
/// - Bare top-level `ByteLevel` with explicit `use_regex:false` -> reject
///   (no preceding `Split` is possible at the top level to establish
///   segmentation). `Gpt4Regex` would silently apply a split the tokenizer
///   author explicitly disabled.
/// - Any other/unknown `pre_tokenizer` type (`Metaspace`, `Whitespace`,
///   `BertPreTokenizer`, ...) on a BPE model -> reject. This parser has no
///   implementation for it; falling through to `Gpt4Regex` would silently
///   mistokenize.
fn validate_bpe_pretokenizer(root: &JsonValue) -> Result<(), InferenceError> {
    let Some(pt) = root.get("pre_tokenizer") else {
        return Ok(());
    };
    if is_supported_bpe_pretokenizer(pt) {
        return Ok(());
    }
    Err(InferenceError::Tokenizer(format!(
        "tokenizer.json declares an unsupported BPE pre_tokenizer \
         configuration ({}); refusing to silently fall back to the GPT-2 \
         regex default, which could split text the declared pre_tokenizer \
         would not",
        describe_pretokenizer(pt)
    )))
}

/// Whether a single `Split`/`ByteLevel` node (never a `Sequence`) is a
/// recognized regex-establishing split on its own, with no notion of
/// "preceded by". Used as the base case for both the top-level check and
/// the `Sequence` child walk below.
fn is_regex_split_node(pt: &JsonValue) -> bool {
    let pt_type = pt.get("type").and_then(JsonValue::as_str).unwrap_or("");
    pt_type == "Split" && pt.get("pattern").and_then(|p| p.get("Regex")).is_some()
}

/// Whether `pt` is one of the `pre_tokenizer` shapes this parser can
/// honestly honor for a BPE model. See `validate_bpe_pretokenizer` for the
/// full accept/reject matrix and rationale.
///
/// Each child of a `Sequence` is judged on its own: a regex `Split` earlier
/// in the sequence does not make an unrelated, unsupported sibling (e.g.
/// `Metaspace`) honest to run (#330).
fn is_supported_bpe_pretokenizer(pt: &JsonValue) -> bool {
    if is_regex_split_node(pt) {
        return true;
    }
    let pt_type = pt.get("type").and_then(JsonValue::as_str).unwrap_or("");
    match pt_type {
        "ByteLevel" => pt
            .get("use_regex")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true),
        "Sequence" => pt
            .get("pretokenizers")
            .and_then(JsonValue::as_array)
            .is_some_and(|arr| {
                let declares_regex_split = arr.iter().any(is_regex_split_node);
                let mut seen_regex_split = false;
                for child in arr {
                    if is_regex_split_node(child) {
                        seen_regex_split = true;
                        continue;
                    }
                    let child_type = child.get("type").and_then(JsonValue::as_str).unwrap_or("");
                    let child_ok = if child_type == "ByteLevel" {
                        let use_regex = child
                            .get("use_regex")
                            .and_then(JsonValue::as_bool)
                            .unwrap_or(true);
                        if use_regex {
                            !declares_regex_split
                        } else {
                            seen_regex_split
                        }
                    } else {
                        false
                    };
                    if !child_ok {
                        return false;
                    }
                }
                true
            }),
        _ => false,
    }
}

fn describe_pretokenizer(pt: &JsonValue) -> String {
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

fn gpt4_regex_pretokenize(text: &str) -> Vec<String> {
    split_words(text, is_regex_letter)
}

fn qwen35_pretokenize(text: &str) -> Vec<String> {
    split_words(text, is_regex_letter_or_mark)
}

/// The pattern [`QWEN2_SPLIT_PATTERN`] and [`QWEN35_SPLIT_PATTERN`] share, with `word`
/// as the class a word repeats: `\p{L}` in the first, `[\p{L}\p{M}]` in the second.
fn split_words(text: &str, word: impl Fn(char) -> bool + Copy) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut pieces = Vec::new();
    let mut pos = 0;

    while pos < chars.len() {
        if let Some(end) = try_contraction(&chars, pos) {
            pieces.push(chars[pos..end].iter().collect());
            pos = end;
        } else if let Some(end) = try_prefix_letters(&chars, pos, word) {
            pieces.push(chars[pos..end].iter().collect());
            pos = end;
        } else if chars[pos].is_numeric() {
            pieces.push(chars[pos].to_string());
            pos += 1;
        } else if let Some(end) = try_punctuation_run(&chars, pos, word) {
            pieces.push(chars[pos..end].iter().collect());
            pos = end;
        } else if let Some(end) = try_newline_run(&chars, pos) {
            pieces.push(chars[pos..end].iter().collect());
            pos = end;
        } else if let Some(end) = try_trailing_ws(&chars, pos) {
            pieces.push(chars[pos..end].iter().collect());
            pos = end;
        } else if chars[pos].is_whitespace() {
            let start = pos;
            while pos < chars.len() && chars[pos].is_whitespace() {
                pos += 1;
            }
            pieces.push(chars[start..pos].iter().collect());
        } else {
            pieces.push(chars[pos].to_string());
            pos += 1;
        }
    }

    pieces
}

fn eq_ci(a: char, lower: char) -> bool {
    a.to_ascii_lowercase() == lower
}

/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
fn try_contraction(chars: &[char], pos: usize) -> Option<usize> {
    if chars.get(pos).copied() != Some('\'') {
        return None;
    }
    let rest = &chars[pos + 1..];
    if rest.len() >= 2 && eq_ci(rest[0], 'l') && eq_ci(rest[1], 'l') {
        return Some(pos + 3);
    }
    if rest.len() >= 2 && eq_ci(rest[0], 'r') && eq_ci(rest[1], 'e') {
        return Some(pos + 3);
    }
    if rest.len() >= 2 && eq_ci(rest[0], 'v') && eq_ci(rest[1], 'e') {
        return Some(pos + 3);
    }
    if !rest.is_empty() {
        let c = rest[0].to_ascii_lowercase();
        if matches!(c, 's' | 't' | 'm' | 'd') {
            return Some(pos + 2);
        }
    }
    None
}

/// `\p{L}` as the regex engines behind `tokenizer.json` read it: General_Category
/// Letter. `char::is_alphabetic` is the wider Alphabetic property, which also
/// admits combining marks (Arabic harakat, Indic vowel signs and viramas), letter
/// numbers (`Nl`, which `\p{N}` claims) and circled letters (`So`); counting
/// those as letters merges pieces the reference splits. Every letter is
/// Alphabetic, so only Alphabetic non-ASCII characters reach the lookup in the
/// Unicode table `regex-syntax` gives the `regex` crate for `\p{L}`.
#[inline]
fn is_regex_letter(c: char) -> bool {
    // ASCII letters are tested first, as in `char::is_alphabetic`: they are
    // the most common characters in the loops that call this.
    if c.is_ascii_alphabetic() {
        return true;
    }
    if c.is_ascii() {
        return false;
    }
    is_regex_letter_non_ascii(c)
}

/// The non-ASCII half of [`is_regex_letter`], out of line so that the ASCII test
/// inlines into the per-character pre-tokenizer loops.
#[inline(never)]
fn is_regex_letter_non_ascii(c: char) -> bool {
    if !c.is_alphabetic() {
        return false;
    }
    static LETTER: OnceLock<Option<UnicodeRanges>> = OnceLock::new();
    match LETTER.get_or_init(|| unicode_class_ranges(r"\p{L}")) {
        Some(ranges) => in_ranges(ranges, c),
        None => !c.is_numeric() && !c.is_mark() && !c.is_symbol_other(),
    }
}

/// Inclusive character ranges of a Unicode class, sorted and non-overlapping.
type UnicodeRanges = Box<[(char, char)]>;

/// The ranges of a Unicode class, from the `regex-syntax` tables the `regex`
/// crate compiles the same class from, so that one lookup answers what a match
/// of the class against one character would.
fn unicode_class_ranges(class: &str) -> Option<UnicodeRanges> {
    let hir = regex_syntax::Parser::new().parse(class).ok()?;
    match hir.kind() {
        regex_syntax::hir::HirKind::Class(regex_syntax::hir::Class::Unicode(set)) => Some(
            set.ranges()
                .iter()
                .map(|range| (range.start(), range.end()))
                .collect(),
        ),
        _ => None,
    }
}

fn in_ranges(ranges: &[(char, char)], c: char) -> bool {
    ranges
        .binary_search_by(|&(start, end)| {
            if end < c {
                Ordering::Less
            } else if start > c {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        })
        .is_ok()
}

/// `[\p{L}\p{M}]`, read from the same Unicode tables as [`is_regex_letter`].
#[inline]
fn is_regex_letter_or_mark(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    is_regex_letter_or_mark_non_ascii(c)
}

#[inline(never)]
fn is_regex_letter_or_mark_non_ascii(c: char) -> bool {
    static LETTER_OR_MARK: OnceLock<Option<UnicodeRanges>> = OnceLock::new();
    match LETTER_OR_MARK.get_or_init(|| unicode_class_ranges(r"[\p{L}\p{M}]")) {
        Some(ranges) => in_ranges(ranges, c),
        None => is_regex_letter_non_ascii(c) || c.is_mark(),
    }
}

/// `[^\r\n\p{L}\p{N}]?` followed by one or more `word` characters.
fn try_prefix_letters(chars: &[char], pos: usize, word: impl Fn(char) -> bool) -> Option<usize> {
    let mut i = pos;
    if i < chars.len()
        && !is_regex_letter(chars[i])
        && !chars[i].is_numeric()
        && chars[i] != '\r'
        && chars[i] != '\n'
    {
        i += 1;
    }
    let start = i;
    while i < chars.len() && word(chars[i]) {
        i += 1;
    }
    if i > start { Some(i) } else { None }
}

/// ` ?`, then one or more characters that are neither whitespace, `word` nor `\p{N}`,
/// then `[\r\n]*`.
fn try_punctuation_run(chars: &[char], pos: usize, word: impl Fn(char) -> bool) -> Option<usize> {
    let mut i = pos;
    if i < chars.len() && chars[i] == ' ' {
        i += 1;
    }
    let start = i;
    while i < chars.len() && !chars[i].is_whitespace() && !word(chars[i]) && !chars[i].is_numeric()
    {
        i += 1;
    }
    if i == start {
        return None;
    }
    while i < chars.len() && (chars[i] == '\r' || chars[i] == '\n') {
        i += 1;
    }
    Some(i)
}

/// `\s*[\r\n]+`
///
/// `\s*` also matches `\r` and `\n` and gives them back one at a time, so the
/// match ends after the last line break in the whitespace run starting at `pos`.
fn try_newline_run(chars: &[char], pos: usize) -> Option<usize> {
    let mut end = None;
    let mut i = pos;
    while i < chars.len() && chars[i].is_whitespace() {
        if chars[i] == '\r' || chars[i] == '\n' {
            end = Some(i + 1);
        }
        i += 1;
    }
    end
}

/// `\s+(?!\S)` — whitespace not followed by non-whitespace.
///
/// Implements greedy-with-backtracking semantics: match as many whitespace chars
/// as possible such that the char immediately after is NOT `\S` (non-whitespace).
/// When a whitespace run precedes a non-whitespace char, the longest valid match
/// is the run minus the last char (whose lookahead sees the following whitespace).
fn try_trailing_ws(chars: &[char], pos: usize) -> Option<usize> {
    if !chars.get(pos).is_some_and(|c| c.is_whitespace()) {
        return None;
    }
    let mut i = pos;
    while i < chars.len() && chars[i].is_whitespace() {
        i += 1;
    }
    if i == chars.len() {
        Some(i)
    } else if i > pos + 1 {
        // Whitespace run of ≥2 before a non-whitespace: backtrack one position.
        // The resulting match ends at i-1, whose lookahead char (at i-1) is whitespace.
        Some(i - 1)
    } else {
        // Single space before non-whitespace: (?!\S) fails even after backtracking.
        None
    }
}

#[cfg(test)]
mod tests;
