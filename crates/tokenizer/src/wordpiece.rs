//! WordPiece tokenizer implementation.
//!
//! The primary fast path is a dependency-free double-array trie compiled once at
//! vocabulary load time. Initial tokens and configured continuation tokens are
//! kept in separate tries for greedy-longest WordPiece segmentation, with
//! whole-word unknown fallback and the configured per-word character limit.

use crate::category;
pub use crate::common::{TokenizedInput, Tokenizer};

use crate::common::{
    JsonValue, TokenCache, invert_vocab, json_object_to_vocab, json_path, pad_ids,
    pad_ids_with_token_types, parse_added_tokens, parse_typed_json,
};
use lattice_inference_core::InferenceError;
use lattice_inference_core::pool::prelude::*;
use lattice_inference_core::warn;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

const DEFAULT_WORDPIECE_CACHE_CAPACITY: usize = 8_192;
const DEFAULT_MAX_SEQ_LEN: usize = 512;
const DEFAULT_MAX_INPUT_CHARS_PER_WORD: usize = 100;

/// **Unstable**: WordPiece tokenizer; double-array trie internals and special-token handling evolving.
///
/// WordPiece tokenizer for BERT-family models.
#[derive(Debug, Clone)]
pub struct WordPieceTokenizer {
    inner: Arc<WordPieceInner>,
}

#[derive(Debug, Clone)]
struct WordPieceInner {
    id_to_token: Vec<String>,
    vocab_size: usize,
    whole_word_trie: Arc<DoubleArrayTrie>,
    continuation_trie: Arc<DoubleArrayTrie>,
    added_tokens: HashMap<String, u32>,
    added_tokens_sorted: Vec<String>,
    cls_id: u32,
    sep_id: u32,
    pad_id: u32,
    unk_id: u32,
    mask_id: u32,
    max_seq_len: usize,
    max_input_chars_per_word: usize,
    continuing_subword_prefix: String,
    cache: TokenCache,
}

/// **Unstable**: double-array trie for O(text-length) WordPiece lookup; DAT construction algorithm may change.
#[derive(Debug, Clone)]
pub struct DoubleArrayTrie {
    /// base`[state]` + label = next_state
    pub base: Vec<i32>,
    /// check`[next_state]` == state validates the transition.
    pub check: Vec<i32>,
    /// Accepting value for a state, or -1 when non-accepting.
    pub value: Vec<i32>,
    char_to_label: HashMap<u32, i32>,
    root: usize,
}

#[derive(Debug, Default)]
struct PlainTrieNode {
    children: BTreeMap<i32, usize>,
    value: i32,
}

#[derive(Debug, Default)]
struct PlainTrieBuilder {
    nodes: Vec<PlainTrieNode>,
    char_to_label: HashMap<u32, i32>,
    next_label: i32,
}

#[derive(Debug)]
struct DatCompiler {
    base: Vec<i32>,
    check: Vec<i32>,
    value: Vec<i32>,
    next_search_pos: i32,
    char_to_label: HashMap<u32, i32>,
}

#[derive(Debug, Default)]
struct TokenizeScratch {
    cleaned: String,
    normalized: String,
    /// Byte ranges of the words in `normalized`.
    words: Vec<Range<usize>>,
    piece_ids: Vec<u32>,
}

impl PlainTrieBuilder {
    fn new() -> Self {
        Self {
            nodes: vec![PlainTrieNode {
                children: BTreeMap::new(),
                value: -1,
            }],
            char_to_label: HashMap::new(),
            next_label: 1,
        }
    }

    fn label_for_char(&mut self, ch: char) -> i32 {
        let key = ch as u32;
        if let Some(&label) = self.char_to_label.get(&key) {
            return label;
        }
        let label = self.next_label;
        self.next_label += 1;
        self.char_to_label.insert(key, label);
        label
    }

    fn insert(&mut self, token: &str, value: i32) {
        let mut node_idx = 0usize;
        for ch in token.chars() {
            let label = self.label_for_char(ch);
            let next_idx = if let Some(&child_idx) = self.nodes[node_idx].children.get(&label) {
                child_idx
            } else {
                let child_idx = self.nodes.len();
                self.nodes.push(PlainTrieNode {
                    children: BTreeMap::new(),
                    value: -1,
                });
                self.nodes[node_idx].children.insert(label, child_idx);
                child_idx
            };
            node_idx = next_idx;
        }
        self.nodes[node_idx].value = value;
    }

    fn build(self) -> DoubleArrayTrie {
        let mut compiler = DatCompiler::new(self.char_to_label);
        compiler.ensure_state(1);
        compiler.check[1] = 0;
        compiler.value[1] = self.nodes[0].value;
        compiler.place_node(1, &self.nodes, 0);
        compiler.finish()
    }
}

impl DatCompiler {
    fn new(char_to_label: HashMap<u32, i32>) -> Self {
        Self {
            base: vec![0, 0],
            check: vec![-1, 0],
            value: vec![-1, -1],
            next_search_pos: 1,
            char_to_label,
        }
    }

    fn ensure_state(&mut self, state: usize) {
        if state >= self.base.len() {
            let new_len = state + 1;
            self.base.resize(new_len, 0);
            self.check.resize(new_len, -1);
            self.value.resize(new_len, -1);
        }
    }

    fn find_base(&mut self, labels: &[i32]) -> i32 {
        if labels.is_empty() {
            return 0;
        }

        let mut base = self.next_search_pos.max(1);
        'search: loop {
            for &label in labels {
                let target = (base + label) as usize;
                self.ensure_state(target);
                if self.check[target] != -1 {
                    base += 1;
                    continue 'search;
                }
            }
            self.next_search_pos = base;
            return base;
        }
    }

    fn place_node(&mut self, state: usize, plain_nodes: &[PlainTrieNode], plain_state: usize) {
        let node = &plain_nodes[plain_state];
        self.value[state] = node.value;
        if node.children.is_empty() {
            return;
        }

        let labels: Vec<i32> = node.children.keys().copied().collect();
        let base = self.find_base(&labels);
        self.base[state] = base;

        for (&label, &child_plain_state) in &node.children {
            let target = (base + label) as usize;
            self.ensure_state(target);
            self.check[target] = state as i32;
            self.value[target] = plain_nodes[child_plain_state].value;
        }

        for (&label, &child_plain_state) in &node.children {
            let target = (base + label) as usize;
            self.place_node(target, plain_nodes, child_plain_state);
        }
    }

    fn finish(self) -> DoubleArrayTrie {
        DoubleArrayTrie {
            base: self.base,
            check: self.check,
            value: self.value,
            char_to_label: self.char_to_label,
            root: 1,
        }
    }
}

impl DoubleArrayTrie {
    fn longest_match_chars(&self, chars: &[char], start: usize) -> Option<(u32, usize)> {
        let mut state = self.root;
        let mut idx = start;
        let mut last_match = if self.value[state] >= 0 {
            Some((self.value[state] as u32, idx))
        } else {
            None
        };

        while idx < chars.len() {
            let Some(&label) = self.char_to_label.get(&(chars[idx] as u32)) else {
                break;
            };

            let next = self.base[state] + label;
            if next < 0 {
                break;
            }
            let next_state = next as usize;
            if next_state >= self.check.len() || self.check[next_state] != state as i32 {
                break;
            }

            state = next_state;
            idx += 1;
            if self.value[state] >= 0 {
                last_match = Some((self.value[state] as u32, idx));
            }
        }

        last_match
    }
}

impl WordPieceTokenizer {
    /// **Unstable**: load from vocab.txt file; file format assumptions may change.
    ///
    /// Load tokenizer from a vocab.txt file.
    pub fn from_file(path: &Path) -> Result<Self, InferenceError> {
        let vocab_text = crate::common::read_text_file(path)?;
        Self::from_str(&vocab_text)
    }

    /// **Unstable**: load from in-memory vocab string.
    ///
    /// Load tokenizer from an in-memory vocab string.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(vocab_text: &str) -> Result<Self, InferenceError> {
        Self::from_str_with_cache_capacity(vocab_text, DEFAULT_WORDPIECE_CACHE_CAPACITY)
    }

    /// **Unstable**: load from HF tokenizer.json file; JSON schema assumptions may change.
    ///
    /// Load tokenizer from a `tokenizer.json` payload.
    pub fn from_tokenizer_json(path: &Path) -> Result<Self, InferenceError> {
        let text = crate::common::read_text_file(path)?;
        Self::from_tokenizer_json_str(&text)
    }

    /// **Unstable**: load from HF tokenizer.json string; JSON schema assumptions may change.
    ///
    /// Load tokenizer from a `tokenizer.json` string.
    pub fn from_tokenizer_json_str(text: &str) -> Result<Self, InferenceError> {
        Self::from_json(&parse_typed_json(text, "WordPiece")?.root)
    }

    pub(super) fn check_settings(root: &JsonValue) -> Result<(), InferenceError> {
        crate::common::check_pretokenizer(root, |pt| {
            pt.has_type("BertPreTokenizer")
                .then_some(())
                .ok_or_else(|| crate::common::describe_pretokenizer(pt))
        })?;
        let normalizer = match root.get("normalizer") {
            None | Some(JsonValue::Null) => return Ok(()),
            Some(step) => step,
        };
        if !normalizer.has_type("BertNormalizer") {
            let name = normalizer
                .get("type")
                .and_then(JsonValue::as_str)
                .unwrap_or("<untyped>");
            return Err(InferenceError::Tokenizer(format!(
                "tokenizer.json declares WordPiece normalizer {name:?}, but this loader only supports BertNormalizer"
            )));
        }
        for (key, behavior) in [
            ("lowercase", "lowercases text"),
            ("strip_accents", "strips accents"),
            ("clean_text", "cleans text"),
            ("handle_chinese_chars", "separates Chinese characters"),
        ] {
            let Some(value) = normalizer.get(key) else {
                continue;
            };
            // A null strip_accents follows lowercase, which we checked first.
            if value.as_bool() == Some(true)
                || (key == "strip_accents" && matches!(value, JsonValue::Null))
            {
                continue;
            }
            return Err(InferenceError::Tokenizer(format!(
                "tokenizer.json declares WordPiece normalizer BertNormalizer with {key}={}, but this loader always {behavior}",
                value.setting_value()
            )));
        }
        Ok(())
    }

    pub(super) fn from_json(root: &JsonValue) -> Result<Self, InferenceError> {
        Self::check_settings(root)?;
        let vocab =
            json_object_to_vocab(json_path(root, &["model", "vocab"]).ok_or_else(|| {
                InferenceError::Tokenizer("tokenizer.json missing model.vocab".into())
            })?)?;
        let added = parse_added_tokens(root);
        let unk_token = match json_path(root, &["model", "unk_token"]) {
            Some(value) => value.as_str().ok_or_else(|| {
                InferenceError::Tokenizer("WordPiece unk_token must be a string".into())
            })?,
            None => "[UNK]",
        };
        let max_input_chars_per_word = match json_path(root, &["model", "max_input_chars_per_word"])
        {
            Some(value) => value
                .as_u64()
                .and_then(|limit| usize::try_from(limit).ok())
                .ok_or_else(|| {
                    InferenceError::Tokenizer(
                        "WordPiece max_input_chars_per_word must be a nonnegative integer".into(),
                    )
                })?,
            None => DEFAULT_MAX_INPUT_CHARS_PER_WORD,
        };
        let continuing_subword_prefix =
            match json_path(root, &["model", "continuing_subword_prefix"]) {
                Some(value) => value.as_str().ok_or_else(|| {
                    InferenceError::Tokenizer(
                        "WordPiece continuing_subword_prefix must be a string".into(),
                    )
                })?,
                None => "##",
            };
        Self::from_vocab_map_with_options(
            vocab,
            added,
            DEFAULT_WORDPIECE_CACHE_CAPACITY,
            DEFAULT_MAX_SEQ_LEN,
            unk_token,
            max_input_chars_per_word,
            continuing_subword_prefix,
        )
    }

    /// **Unstable**: load from file with explicit cache capacity.
    ///
    /// Load tokenizer with an explicit cache capacity.
    pub fn from_file_with_cache_capacity(
        path: &Path,
        cache_capacity: usize,
    ) -> Result<Self, InferenceError> {
        let vocab_text = crate::common::read_text_file(path)?;
        Self::from_str_with_cache_capacity(&vocab_text, cache_capacity)
    }

    /// **Unstable**: load from string with explicit cache capacity.
    ///
    /// Load tokenizer with an explicit cache capacity.
    pub fn from_str_with_cache_capacity(
        vocab_text: &str,
        cache_capacity: usize,
    ) -> Result<Self, InferenceError> {
        let mut vocab = HashMap::new();
        for (idx, line) in vocab_text.lines().enumerate() {
            let token = line.trim_end_matches('\r').to_string();
            vocab.insert(token, idx as u32);
        }
        Self::from_vocab_map(vocab, cache_capacity, DEFAULT_MAX_SEQ_LEN)
    }

    fn from_vocab_map(
        vocab: HashMap<String, u32>,
        cache_capacity: usize,
        max_seq_len: usize,
    ) -> Result<Self, InferenceError> {
        Self::from_vocab_map_with_added(vocab, HashMap::new(), cache_capacity, max_seq_len)
    }

    fn from_vocab_map_with_added(
        vocab: HashMap<String, u32>,
        added_tokens: HashMap<String, u32>,
        cache_capacity: usize,
        max_seq_len: usize,
    ) -> Result<Self, InferenceError> {
        Self::from_vocab_map_with_options(
            vocab,
            added_tokens,
            cache_capacity,
            max_seq_len,
            "[UNK]",
            DEFAULT_MAX_INPUT_CHARS_PER_WORD,
            "##",
        )
    }

    fn from_vocab_map_with_options(
        vocab: HashMap<String, u32>,
        mut added_tokens: HashMap<String, u32>,
        cache_capacity: usize,
        max_seq_len: usize,
        unk_token: &str,
        max_input_chars_per_word: usize,
        continuing_subword_prefix: &str,
    ) -> Result<Self, InferenceError> {
        // A zero-length added token would match at every position
        // (`"".starts_with(_)` is always true), so match_added_token returns the
        // same `pos` and tokenize_to_ids_into never advances — an infinite loop
        // with unbounded output. A malformed tokenizer.json (an added_token whose
        // "content" is empty) must not be able to wedge the engine: drop
        // zero-length added tokens at construction (mirrors the BPE guard).
        added_tokens.retain(|name, _| !name.is_empty());

        let id_to_token = invert_vocab(&vocab)?;
        let added_ids: std::collections::HashSet<u32> = added_tokens.values().copied().collect();
        let max_slots = vocab
            .len()
            .checked_add(added_ids.len())
            .and_then(|count| count.checked_mul(crate::common::ADDED_TOKEN_SPAN_FACTOR))
            .ok_or_else(|| {
                InferenceError::Tokenizer("WordPiece vocabulary span overflow".into())
            })?;
        let mut vocab_size = id_to_token.len();
        for &id in &added_ids {
            let id = usize::try_from(id).map_err(|_| {
                InferenceError::Tokenizer("WordPiece added token ID exceeds usize".into())
            })?;
            if id >= max_slots {
                return Err(InferenceError::Tokenizer(format!(
                    "WordPiece added token ID {id} out of range for vocabulary span {max_slots}"
                )));
            }
            let bound = id.checked_add(1).ok_or_else(|| {
                InferenceError::Tokenizer("WordPiece added token ID bound overflow".into())
            })?;
            vocab_size = vocab_size.max(bound);
        }

        let cls_id = *vocab
            .get("[CLS]")
            .ok_or_else(|| InferenceError::Tokenizer("missing [CLS] token".into()))?;
        let sep_id = *vocab
            .get("[SEP]")
            .ok_or_else(|| InferenceError::Tokenizer("missing [SEP] token".into()))?;
        let pad_id = *vocab
            .get("[PAD]")
            .ok_or_else(|| InferenceError::Tokenizer("missing [PAD] token".into()))?;
        let unk_id = *vocab
            .get(unk_token)
            .ok_or_else(|| InferenceError::Tokenizer(format!("missing {unk_token} token")))?;
        let mask_id = *vocab
            .get("[MASK]")
            .ok_or_else(|| InferenceError::Tokenizer("missing [MASK] token".into()))?;

        let mut whole_builder = PlainTrieBuilder::new();
        let mut continuation_builder = PlainTrieBuilder::new();
        for (token, &id) in &vocab {
            // Custom prefixes can also occur in an initial pre-tokenized word.
            if continuing_subword_prefix != "##" {
                if !token.is_empty() {
                    whole_builder.insert(token, id as i32);
                }
                if let Some(stripped) = token
                    .strip_prefix(continuing_subword_prefix)
                    .filter(|piece| !piece.is_empty())
                {
                    continuation_builder.insert(stripped, id as i32);
                }
                continue;
            }
            if let Some(stripped) = token.strip_prefix("##") {
                // A "##"-only vocab entry strips to "" — see the empty-subword note below.
                if stripped.is_empty() {
                    continue;
                }
                continuation_builder.insert(stripped, id as i32);
            } else {
                // An empty subword sets the trie *root* value, so longest_match_chars
                // returns a zero-length match (idx == start) at every position and
                // wordpiece_tokenize_word_into's `start = end` never advances — a
                // non-advancing-match hang, the same class the added-token retain
                // above guards. A raw "" vocab key here (and a "##"-only key above)
                // both yield an empty subword; an empty subword is never a real token.
                if token.is_empty() {
                    continue;
                }
                whole_builder.insert(token, id as i32);
            }
        }

        let mut added_tokens_sorted: Vec<String> = added_tokens.keys().cloned().collect();
        added_tokens_sorted.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

        let inner = WordPieceInner {
            id_to_token,
            vocab_size,
            whole_word_trie: Arc::new(whole_builder.build()),
            continuation_trie: Arc::new(continuation_builder.build()),
            added_tokens,
            added_tokens_sorted,
            cls_id,
            sep_id,
            pad_id,
            unk_id,
            mask_id,
            max_seq_len,
            max_input_chars_per_word,
            continuing_subword_prefix: continuing_subword_prefix.to_owned(),
            cache: TokenCache::new(cache_capacity),
        };

        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// **Unstable**: override maximum sequence length; cloning inner Arc may change.
    ///
    /// Override the configured maximum sequence length.
    pub fn with_max_seq_len(&self, max_seq_len: usize) -> Self {
        self.clone().into_limited(max_seq_len)
    }

    pub(super) fn into_limited(mut self, max_seq_len: usize) -> Self {
        Arc::make_mut(&mut self.inner).max_seq_len = max_seq_len;
        self
    }

    /// **Unstable**: maximum sequence length accessor.
    ///
    /// Return the configured maximum sequence length.
    pub fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len
    }

    /// **Unstable**: vocabulary size accessor.
    ///
    /// Return the model vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    /// **Unstable**: tokenize single text; output format mirrors `Tokenizer` trait.
    ///
    /// Tokenize a single text into model-ready input padded to `max_seq_len`.
    pub fn tokenize(&self, text: &str) -> TokenizedInput {
        <Self as Tokenizer>::tokenize(self, text)
    }

    /// **Unstable**: batch tokenize; padding strategy may change.
    ///
    /// Tokenize a batch of texts, padding all examples to a batch-local maximum.
    pub fn tokenize_batch(&self, texts: &[&str]) -> Vec<TokenizedInput> {
        <Self as Tokenizer>::tokenize_batch(self, texts)
    }

    /// **Unstable**: BERT-style pair tokenization for cross-encoder reranking.
    ///
    /// Produces `[CLS] query [SEP] doc [SEP]` with `token_type_ids` 0/1.
    pub fn tokenize_pair(&self, query: &str, document: &str) -> TokenizedInput {
        <Self as Tokenizer>::tokenize_pair(self, query, document)
    }

    /// Returns the tokenized IDs and the pre-truncation token count.
    fn tokenize_to_ids(&self, text: &str) -> (Vec<u32>, usize) {
        let mut scratch = TokenizeScratch::default();
        let mut ids = Vec::with_capacity(text.len().saturating_div(2).max(8));
        let pre_truncation_len = self.tokenize_to_ids_into(text, &mut scratch, &mut ids);
        (ids, pre_truncation_len)
    }

    /// Tokenizes into `out`, returning the pre-truncation token count (equal
    /// to `out.len()` after this call unless truncation to `max_seq_len` was
    /// applied, in which case it reports the larger, pre-truncation count).
    fn tokenize_to_ids_into(
        &self,
        text: &str,
        scratch: &mut TokenizeScratch,
        out: &mut Vec<u32>,
    ) -> usize {
        out.clear();
        out.push(self.inner.cls_id);

        if self.inner.added_tokens_sorted.is_empty() {
            self.tokenize_wordpiece_payload_into(text, scratch, out);
        } else {
            let mut pos = 0;
            while pos < text.len() {
                if let Some((end, id)) = self.match_added_token(text, pos) {
                    out.push(id);
                    pos = end;
                } else {
                    let segment_start = pos;
                    while pos < text.len() && self.match_added_token(text, pos).is_none() {
                        #[expect(
                            clippy::unwrap_used,
                            reason = "the surrounding while guard proves pos is inside the text"
                        )]
                        let ch = text[pos..].chars().next().unwrap();
                        pos += ch.len_utf8();
                    }
                    self.tokenize_wordpiece_payload_into(&text[segment_start..pos], scratch, out);
                }
            }
        }

        out.push(self.inner.sep_id);

        let pre_truncation_len = out.len();
        if pre_truncation_len > self.inner.max_seq_len {
            warn!(
                original_len = pre_truncation_len,
                max_seq_len = self.inner.max_seq_len,
                "truncating tokenized input to max_seq_len"
            );
            out.truncate(self.inner.max_seq_len);
            if let Some(last) = out.last_mut() {
                *last = self.inner.sep_id;
            }
        }
        pre_truncation_len
    }

    /// Tokenize `text` payload without special tokens; push word-piece IDs into `out`.
    fn tokenize_wordpiece_payload_into(
        &self,
        text: &str,
        scratch: &mut TokenizeScratch,
        out: &mut Vec<u32>,
    ) {
        pre_tokenize_into(
            text,
            &mut scratch.cleaned,
            &mut scratch.normalized,
            &mut scratch.words,
        );
        for range in &scratch.words {
            let word = &scratch.normalized[range.clone()];
            let limit = self.inner.max_input_chars_per_word;
            if word.len() > limit && word.chars().take(limit.saturating_add(1)).count() > limit {
                out.push(self.inner.unk_id);
                continue;
            }
            if let Some(cached) = self.inner.cache.get_borrowed(word) {
                out.extend(cached.iter().copied());
                continue;
            }
            scratch.piece_ids.clear();
            self.wordpiece_tokenize_word_into(word, &mut scratch.piece_ids);
            self.inner
                .cache
                .insert(word.into(), scratch.piece_ids.clone());
            out.extend(scratch.piece_ids.iter().copied());
        }
    }

    fn match_added_token(&self, text: &str, pos: usize) -> Option<(usize, u32)> {
        let tail = &text[pos..];
        for token in &self.inner.added_tokens_sorted {
            if tail.starts_with(token.as_str())
                && let Some(&id) = self.inner.added_tokens.get(token)
            {
                return Some((pos + token.len(), id));
            }
        }
        None
    }

    fn wordpiece_tokenize_word_into(&self, word: &str, out: &mut Vec<u32>) {
        if word.is_empty() {
            return;
        }

        let chars: Vec<char> = word
            .chars()
            .take(self.inner.max_input_chars_per_word.saturating_add(1))
            .collect();
        if chars.len() > self.inner.max_input_chars_per_word {
            out.push(self.inner.unk_id);
            return;
        }
        let initial_len = out.len();
        let mut start = 0usize;

        while start < chars.len() {
            let trie = if start == 0 {
                &self.inner.whole_word_trie
            } else {
                &self.inner.continuation_trie
            };

            match trie.longest_match_chars(&chars, start) {
                // `end > start` guards against a zero-length match wedging the loop:
                // an empty subword in the trie (dropped at construction, guarded here
                // too) yields a root match at idx == start, and `start = end` would
                // never advance. Treat any non-advancing match as no match.
                Some((id, end)) if end > start => {
                    out.push(id);
                    start = end;
                }
                _ => {
                    out.truncate(initial_len);
                    out.push(self.inner.unk_id);
                    return;
                }
            }
        }
    }

    fn pad_batch(&self, id_batches: Vec<(Vec<u32>, usize)>, pad_to: usize) -> Vec<TokenizedInput> {
        id_batches
            .into_iter()
            .map(|(ids, pre_truncation_len)| {
                pad_ids(ids, pad_to, self.inner.pad_id, pre_truncation_len)
            })
            .collect()
    }

    /// **Unstable**: reverse lookup for debugging; id_to_token table layout may change.
    ///
    /// Reverse lookup for debugging.
    pub fn token_for_id(&self, id: u32) -> Option<&str> {
        self.inner.id_to_token.get(id as usize).map(String::as_str)
    }

    /// **Unstable**: `[MASK]` token id accessor.
    ///
    /// Return the `[MASK]` token id.
    pub fn mask_id(&self) -> u32 {
        self.inner.mask_id
    }
}

impl Tokenizer for WordPieceTokenizer {
    fn embedding_settings(&self) -> Option<Vec<(String, crate::common::TokenizerPolicyValue)>> {
        use crate::common::{TokenizerPolicyValue as V, base_settings, report_id, report_tokens};
        let mut settings = base_settings(
            self.inner.max_seq_len,
            self.inner.id_to_token.len(),
            "wordpiece-single-v4",
        );
        // Preserve the reported order as well as the sorted identity bytes.
        settings.insert(
            1,
            (
                "max_input_chars_per_word".into(),
                V::Unsigned(self.inner.max_input_chars_per_word as u64),
            ),
        );
        if self.inner.continuing_subword_prefix != "##" {
            settings.push((
                "continuing_subword_prefix".into(),
                V::String(self.inner.continuing_subword_prefix.clone()),
            ));
        }
        for (key, id) in [
            ("cls", self.inner.cls_id),
            ("sep", self.inner.sep_id),
            ("pad", self.inner.pad_id),
            ("unk", self.inner.unk_id),
            ("mask", self.inner.mask_id),
        ] {
            report_id(&mut settings, key, Some(id));
        }
        report_tokens(&mut settings, "added", &self.inner.added_tokens);
        Some(settings)
    }
    fn tokenize(&self, text: &str) -> TokenizedInput {
        let (ids, pre_truncation_len) = self.tokenize_to_ids(text);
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

        let threads = lattice_inference_core::pool::current_num_threads();

        let id_batches = match () {
            _ if texts.len() > 16 && threads > 1 => {
                let chunk_count = threads.min(texts.len());
                let chunk_size = texts.len().div_ceil(chunk_count);
                let parts = texts
                    .par_chunks(chunk_size)
                    .map(|chunk| {
                        #[cfg(test)]
                        {
                            if let Some(thread_name) = std::thread::current().name() {
                                batch_chunk_probe::record(thread_name, chunk.len());
                            }
                        }
                        let mut scratch = TokenizeScratch::default();
                        let mut reusable_ids = Vec::new();
                        let mut local_max = 0usize;
                        let mut local = Vec::with_capacity(chunk.len());
                        for text in chunk {
                            let pre_truncation_len =
                                self.tokenize_to_ids_into(text, &mut scratch, &mut reusable_ids);
                            local_max = local_max.max(reusable_ids.len());
                            local.push((reusable_ids.clone(), pre_truncation_len));
                        }
                        (local_max, local)
                    })
                    .collect::<Vec<_>>();

                let mut max_len = 0usize;
                let mut all = Vec::with_capacity(texts.len());
                for (local_max, local) in parts {
                    max_len = max_len.max(local_max);
                    all.extend(local);
                }
                (all, max_len)
            }
            _ => {
                let mut scratch = TokenizeScratch::default();
                let mut reusable_ids = Vec::new();
                let mut max_len = 0usize;
                let mut all = Vec::with_capacity(texts.len());
                for text in texts {
                    let pre_truncation_len =
                        self.tokenize_to_ids_into(text, &mut scratch, &mut reusable_ids);
                    max_len = max_len.max(reusable_ids.len());
                    all.push((reusable_ids.clone(), pre_truncation_len));
                }
                (all, max_len)
            }
        };

        self.pad_batch(id_batches.0, id_batches.1)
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

    fn supports_pair_tokenization(&self) -> bool {
        true
    }

    fn try_tokenize_pair(&self, query: &str, doc: &str) -> Result<TokenizedInput, InferenceError> {
        Ok(self.tokenize_pair(query, doc))
    }

    fn tokenize_pair(&self, query: &str, document: &str) -> TokenizedInput {
        let max_seq_len = self.inner.max_seq_len;
        let mut scratch = TokenizeScratch::default();

        let mut query_ids: Vec<u32> = Vec::new();
        let mut doc_ids: Vec<u32> = Vec::new();

        self.tokenize_wordpiece_payload_into(query, &mut scratch, &mut query_ids);
        self.tokenize_wordpiece_payload_into(document, &mut scratch, &mut doc_ids);

        // 3 special tokens ([CLS] + 2x [SEP]) plus both untruncated payloads,
        // before the budget truncation below runs.
        let pre_truncation_len = 3 + query_ids.len() + doc_ids.len();

        // 3 slots reserved for [CLS], first [SEP], final [SEP].
        let payload_budget = max_seq_len.saturating_sub(3);
        if query_ids.len() > payload_budget {
            query_ids.truncate(payload_budget);
            doc_ids.clear();
        } else {
            let doc_budget = payload_budget - query_ids.len();
            if doc_ids.len() > doc_budget {
                doc_ids.truncate(doc_budget);
            }
        }

        // Layout: [CLS](0) query...(0) [SEP](0) doc...(1) [SEP](1)
        let mut ids: Vec<u32> = Vec::with_capacity(max_seq_len.max(1));
        let mut token_type_ids: Vec<u32> = Vec::with_capacity(max_seq_len.max(1));

        ids.push(self.inner.cls_id);
        token_type_ids.push(0u32);

        for id in query_ids {
            ids.push(id);
            token_type_ids.push(0u32);
        }

        ids.push(self.inner.sep_id);
        token_type_ids.push(0u32);

        for id in doc_ids {
            ids.push(id);
            token_type_ids.push(1u32);
        }

        ids.push(self.inner.sep_id);
        token_type_ids.push(1u32);

        // Edge case: max_seq_len < 3 means some special tokens do not fit.
        ids.truncate(max_seq_len);
        token_type_ids.truncate(max_seq_len);

        pad_ids_with_token_types(
            ids,
            token_type_ids,
            max_seq_len,
            self.inner.pad_id,
            pre_truncation_len,
        )
    }
}

// The extension block starts at U+2B920 as in Hugging Face `tokenizers` (`BertNormalizer`), not at
// U+2B820 as in the original BERT `tokenization.py`; U+2B820..=U+2B91F are deliberately not CJK here.
fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B920..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

fn is_punctuation(ch: char) -> bool {
    // Every ASCII character in a Unicode P* category is also ASCII punctuation, so ASCII
    // input never needs the category tables.
    if ch.is_ascii() {
        return ch.is_ascii_punctuation();
    }
    category::is_punctuation(ch)
}

/// BERT-style basic pre-tokenization.
#[cfg(test)]
fn pre_tokenize(text: &str) -> Vec<String> {
    let mut cleaned = String::new();
    let mut normalized = String::new();
    let mut words = Vec::new();
    pre_tokenize_into(text, &mut cleaned, &mut normalized, &mut words);
    words
        .into_iter()
        .map(|range| normalized[range].to_owned())
        .collect()
}

fn pre_tokenize_into(
    text: &str,
    cleaned: &mut String,
    normalized: &mut String,
    out: &mut Vec<Range<usize>>,
) {
    out.clear();
    cleaned.clear();
    normalized.clear();
    if text.is_empty() {
        return;
    }
    if text.is_ascii() {
        normalize_ascii(text, normalized);
        split_normalized_whitespace_into(normalized, out);
        return;
    }

    cleaned.reserve(text.len());
    for ch in text.chars() {
        if ch.is_ascii() {
            if let Some(ch) = clean_ascii(ch) {
                cleaned.push(ch);
            }
            continue;
        }
        if ch == '\u{fffd}' || category::is_other(ch) {
            continue;
        }
        let ch = if ch.is_whitespace() { ' ' } else { ch };
        if is_cjk(ch) {
            cleaned.push(' ');
            cleaned.push(ch);
            cleaned.push(' ');
        } else {
            cleaned.push(ch);
        }
    }

    normalized.reserve(cleaned.len());
    // Retained ASCII starters bound canonical-order runs only after cleanup.
    let mut unicode_start = 0;
    for (index, ch) in cleaned.char_indices() {
        if ch.is_ascii() {
            if unicode_start < index {
                normalize_unicode_span(&cleaned[unicode_start..index], normalized);
            }
            push_normalized_ascii(ch, normalized);
            unicode_start = index + 1;
        }
    }
    if unicode_start < cleaned.len() {
        normalize_unicode_span(&cleaned[unicode_start..], normalized);
    }
    split_normalized_whitespace_into(normalized, out);
}

/// Whether an ASCII byte is dropped, replaced or set apart instead of copied.
const ASCII_BREAK: [bool; 128] = {
    let mut table = [false; 128];
    let mut byte = 0u8;
    while byte < 128 {
        table[byte as usize] = byte.is_ascii_control() || byte.is_ascii_punctuation();
        byte += 1;
    }
    table
};

/// `clean_ascii` and `push_normalized_ascii` for an all-ASCII text, copying whole runs of
/// letters, digits and spaces at a time.
fn normalize_ascii(text: &str, normalized: &mut String) {
    normalized.reserve(text.len().saturating_mul(2));
    let mut start = 0;
    for (index, byte) in text.bytes().enumerate() {
        if !ASCII_BREAK[usize::from(byte & 0x7f)] {
            continue;
        }
        normalized.push_str(&text[start..index]);
        start = index + 1;
        if let Some(ch) = clean_ascii(byte as char) {
            push_normalized_ascii(ch, normalized);
        }
    }
    normalized.push_str(&text[start..]);
    normalized.make_ascii_lowercase();
}

fn clean_ascii(ch: char) -> Option<char> {
    match ch {
        '\t' | '\n' | '\r' => Some(' '),
        '\0'..='\u{001f}' | '\u{007f}' => None,
        _ => Some(ch),
    }
}

fn normalize_unicode_span(text: &str, normalized: &mut String) {
    let skip = |ch: char| !ch.is_ascii() && category::is_mark_nonspacing(ch);
    crate::normalization::nfd(text, skip, |ch| {
        if ch.is_ascii() {
            push_normalized_ascii(ch, normalized);
        } else {
            for lower in ch.to_lowercase() {
                push_normalized(lower, normalized);
            }
        }
    });
}

fn push_normalized_ascii(ch: char, normalized: &mut String) {
    if ch.is_ascii_punctuation() {
        normalized.push(' ');
        normalized.push(ch);
        normalized.push(' ');
    } else {
        normalized.push(ch.to_ascii_lowercase());
    }
}

fn push_normalized(ch: char, normalized: &mut String) {
    if ch.is_ascii() {
        push_normalized_ascii(ch, normalized);
    } else if ch.is_whitespace() {
        normalized.push(' ');
    } else if is_punctuation(ch) {
        normalized.push(' ');
        normalized.push(ch);
        normalized.push(' ');
    } else {
        normalized.push(ch);
    }
}

fn split_normalized_whitespace_into(text: &str, out: &mut Vec<Range<usize>>) {
    out.clear();
    if text.is_empty() {
        return;
    }

    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i] == b' ' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        match simd_find_next_space(bytes, start) {
            Some(space) => {
                out.push(start..space);
                i = space + 1;
            }
            None => {
                out.push(start..bytes.len());
                break;
            }
        }
    }
}

fn simd_find_next_space(bytes: &[u8], start: usize) -> Option<usize> {
    if start >= bytes.len() {
        return None;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is enabled by the runtime feature check. `start < bytes.len()`
            // is checked above, and the kernel bounds every unaligned load by `bytes.len()`.
            return unsafe { find_next_space_avx2(bytes, start) };
        }
        // SAFETY: SSE2 is guaranteed on x86_64. `start < bytes.len()` is checked
        // above, and the kernel bounds every unaligned load by `bytes.len()`.
        return unsafe { find_next_space_sse2(bytes, start) };
    }

    #[cfg(all(target_arch = "aarch64", not(target_arch = "x86_64")))]
    {
        // SAFETY: NEON is part of AArch64. `start < bytes.len()` is checked
        // above, and the kernel bounds every load by `bytes.len()`.
        return unsafe { find_next_space_neon(bytes, start) };
    }

    #[allow(unreachable_code)]
    scalar_find_next_space(bytes, start)
}

fn scalar_find_next_space(bytes: &[u8], start: usize) -> Option<usize> {
    bytes[start..]
        .iter()
        .position(|&byte| byte == b' ')
        .map(|offset| start + offset)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
/// # Safety
///
/// Caller must ensure SSE2 is available and `start < bytes.len()`. The function
/// only performs unaligned 16-byte loads when `i + 16 <= bytes.len()`.
unsafe fn find_next_space_sse2(bytes: &[u8], start: usize) -> Option<usize> {
    use std::arch::x86_64::*;

    let needle = _mm_set1_epi8(b' ' as i8);
    let mut i = start;
    while i + 16 <= bytes.len() {
        let chunk = _mm_loadu_si128(bytes.as_ptr().add(i) as *const __m128i);
        let cmp = _mm_cmpeq_epi8(chunk, needle);
        let mask = _mm_movemask_epi8(cmp) as u32;
        if mask != 0 {
            let offset = mask.trailing_zeros() as usize;
            return Some(i + offset);
        }
        i += 16;
    }
    scalar_find_next_space(bytes, i)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
///
/// Caller must ensure AVX2 is available and `start < bytes.len()`. The function
/// only performs unaligned 32-byte loads when `i + 32 <= bytes.len()`.
unsafe fn find_next_space_avx2(bytes: &[u8], start: usize) -> Option<usize> {
    use std::arch::x86_64::*;

    let needle = _mm256_set1_epi8(b' ' as i8);
    let mut i = start;
    while i + 32 <= bytes.len() {
        let chunk = _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i);
        let cmp = _mm256_cmpeq_epi8(chunk, needle);
        let mask = _mm256_movemask_epi8(cmp) as u32;
        if mask != 0 {
            let offset = mask.trailing_zeros() as usize;
            return Some(i + offset);
        }
        i += 32;
    }
    find_next_space_sse2(bytes, i)
}

#[cfg(target_arch = "aarch64")]
/// # Safety
///
/// Caller must ensure NEON is available and `start < bytes.len()`. The function
/// only performs 16-byte loads when `i + 16 <= bytes.len()`; fallback byte reads
/// stay within that same checked range.
unsafe fn find_next_space_neon(bytes: &[u8], start: usize) -> Option<usize> {
    use std::arch::aarch64::*;

    let needle = vdupq_n_u8(b' ');
    let mut i = start;
    while i + 16 <= bytes.len() {
        let chunk = vld1q_u8(bytes.as_ptr().add(i));
        let cmp = vceqq_u8(chunk, needle);
        if vmaxvq_u8(cmp) != 0 {
            for j in 0..16 {
                if *bytes.get_unchecked(i + j) == b' ' {
                    return Some(i + j);
                }
            }
        }
        i += 16;
    }
    scalar_find_next_space(bytes, i)
}

#[cfg(test)]
mod batch_chunk_probe;

#[cfg(test)]
mod tests;
