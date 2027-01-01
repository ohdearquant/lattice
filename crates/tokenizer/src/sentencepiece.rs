//! SentencePiece unigram tokenizer.
//!
//! The implementation supports Hugging Face `tokenizer.json` and native
//! `tokenizer.model` protobuf payloads, builds a byte trie over pieces, and
//! performs Viterbi decoding with optional byte fallback.

use crate::common::{
    JsonValue, TokenCache, TokenizedInput, Tokenizer, TokenizerJson, json_path, pad_ids,
    parse_added_tokens, parse_post_processor_flags, parse_typed_json, push_eos_preserving_limit,
};
use lattice_inference_core::InferenceError;
use lattice_inference_core::warn;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

mod encoder;
mod grapheme;
mod precompiled;

#[doc(hidden)]
pub use encoder::EncoderTables;

const DEFAULT_SENTENCEPIECE_CACHE_CAPACITY: usize = 8_192;
const DEFAULT_SENTENCEPIECE_MAX_SEQ_LEN: usize = 4_096;
const UNK_PENALTY: f32 = 10.0;
const META_SPACE: char = '\u{2581}';

/// **Unstable**: SentencePiece piece type; variant set mirrors protobuf enum and may expand.
///
/// SentencePiece piece type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SentencePieceType {
    Unknown,
    Normal,
    Control,
    UserDefined,
    Byte,
    Unused,
}

#[derive(Debug, Clone)]
struct SentencePieceEntry {
    piece: String,
    score: f32,
    kind: SentencePieceType,
}

/// Byte trie over piece bytes in flat arrays. The edges out of node `i` are
/// `child_start[i]..child_start[i + 1]`, sorted by `edge_byte`, each leading to `edge_child`.
/// A hash map per node made large vocabularies cost hundreds of megabytes.
#[derive(Debug)]
struct ByteTrie {
    child_start: Vec<u32>,
    edge_byte: Vec<u8>,
    edge_child: Vec<u32>,
    /// Piece id ending at each node, `NO_PIECE` when none does.
    terminal: Vec<u32>,
}

const NO_PIECE: u32 = u32::MAX;

#[derive(Debug, Clone)]
struct BestPathNode {
    score: f32,
    prev: Option<usize>,
    id: Option<u32>,
}

#[derive(Debug, Clone)]
struct SentencePieceInner {
    normalizer: Option<Arc<precompiled::Pipeline>>,
    pieces: Arc<[SentencePieceEntry]>,
    vocab_size: usize,
    trie: Arc<ByteTrie>,
    min_score: f32,
    unk_id: u32,
    pad_id: u32,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    max_seq_len: usize,
    dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
    byte_fallback_ids: Vec<Option<u32>>,
    added_tokens: HashMap<String, u32>,
    added_tokens_sorted: Vec<String>,
    cache: TokenCache,
}

/// **Unstable**: SentencePiece unigram tokenizer; protobuf parsing and Viterbi internals evolving.
///
/// SentencePiece unigram tokenizer.
#[derive(Debug, Clone)]
pub struct SentencePieceTokenizer {
    inner: Arc<SentencePieceInner>,
}

impl ByteTrie {
    /// Builds the trie from `(piece, id)` pairs. When a piece occurs more than once, the
    /// last pair wins.
    fn build(entries: &[(&str, u32)]) -> Self {
        let mut order: Vec<u32> = (0..entries.len() as u32).collect();
        // Equal pieces keep their input order, so the last one is written last.
        order.sort_unstable_by(|&x, &y| {
            let (a, b) = (entries[x as usize].0, entries[y as usize].0);
            a.as_bytes().cmp(b.as_bytes()).then(x.cmp(&y))
        });
        let common =
            |prev: &[u8], bytes: &[u8]| prev.iter().zip(bytes).take_while(|(x, y)| x == y).count();

        // Count the nodes first. These arrays are most of the tokenizer's memory, and growing
        // them step by step would hold two copies at once.
        let mut nodes = 1;
        let mut prev: &[u8] = &[];
        for &i in &order {
            let bytes = entries[i as usize].0.as_bytes();
            nodes += bytes.len() - common(prev, bytes);
            prev = bytes;
        }

        // Walk the sorted pieces, sharing each piece's common prefix with the previous one.
        // Every new edge makes one node, so edge `e` leads to node `e + 1`. Siblings arrive in
        // byte order.
        let mut terminal = Vec::with_capacity(nodes);
        terminal.push(NO_PIECE);
        let mut edges: (Vec<u32>, Vec<u8>) =
            (Vec::with_capacity(nodes - 1), Vec::with_capacity(nodes - 1));
        let mut path: Vec<u32> = vec![0];
        prev = &[];
        for &i in &order {
            let (piece, id) = entries[i as usize];
            let bytes = piece.as_bytes();
            let common = common(prev, bytes);
            path.truncate(common + 1);
            for &byte in &bytes[common..] {
                edges.0.push(path[path.len() - 1]);
                edges.1.push(byte);
                path.push(terminal.len() as u32);
                terminal.push(NO_PIECE);
            }
            terminal[path[path.len() - 1] as usize] = id;
            prev = bytes;
        }
        drop(order);

        // Group the edges by parent; a stable counting sort keeps each parent's edges in byte
        // order. `child_start[p + 1]` is the next free slot of parent `p` while the slots fill,
        // and ends as the start of `p + 1`.
        let mut child_start = vec![0u32; nodes + 2];
        for &parent in &edges.0 {
            child_start[parent as usize + 2] += 1;
        }
        for i in 0..=nodes {
            child_start[i + 1] += child_start[i];
        }
        let mut edge_byte = vec![0u8; nodes - 1];
        let mut edge_child = vec![0u32; nodes - 1];
        for (edge, (&parent, &byte)) in edges.0.iter().zip(&edges.1).enumerate() {
            let next = &mut child_start[parent as usize + 1];
            edge_byte[*next as usize] = byte;
            edge_child[*next as usize] = edge as u32 + 1;
            *next += 1;
        }
        child_start.truncate(nodes + 1);
        Self {
            child_start,
            edge_byte,
            edge_child,
            terminal,
        }
    }

    fn child(&self, node: usize, byte: u8) -> Option<usize> {
        let lo = self.child_start[node] as usize;
        let hi = self.child_start[node + 1] as usize;
        let at = self.edge_byte[lo..hi].binary_search(&byte).ok()?;
        Some(self.edge_child[lo + at] as usize)
    }

    fn matches(&self, bytes: &[u8], start: usize) -> Vec<(usize, u32)> {
        let mut out = Vec::new();
        let mut node_idx = 0usize;
        let mut pos = start;
        while pos < bytes.len() {
            let Some(child) = self.child(node_idx, bytes[pos]) else {
                break;
            };
            node_idx = child;
            pos += 1;
            let id = self.terminal[node_idx];
            if id != NO_PIECE {
                out.push((pos, id));
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
struct ParsedSentencePieceModel {
    normalizer: Option<Arc<precompiled::Pipeline>>,
    pieces: Vec<SentencePieceEntry>,
    unk_id: Option<u32>,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    pad_id: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
    added_tokens: HashMap<String, u32>,
}

/// `model.vocab` from the tree, for a file whose entries are not all plain pairs.
fn scored_vocab_from_tree(root: &JsonValue) -> Result<Vec<(String, f64)>, InferenceError> {
    let entries = json_path(root, &["model", "vocab"])
        .and_then(JsonValue::as_array)
        .ok_or_else(|| InferenceError::Tokenizer("tokenizer.json missing model.vocab".into()))?;
    let mut vocab = Vec::with_capacity(entries.len());
    for entry in entries {
        let values = entry
            .as_array()
            .ok_or_else(|| InferenceError::Tokenizer("invalid SentencePiece vocab entry".into()))?;
        if values.len() < 2 {
            return Err(InferenceError::Tokenizer(
                "invalid SentencePiece vocab entry length".into(),
            ));
        }
        let piece = values[0].as_str().ok_or_else(|| {
            InferenceError::Tokenizer("invalid SentencePiece piece string".into())
        })?;
        let score = values[1]
            .as_f64()
            .ok_or_else(|| InferenceError::Tokenizer("invalid SentencePiece score".into()))?;
        vocab.push((piece.to_string(), score));
    }
    Ok(vocab)
}

impl Default for ParsedSentencePieceModel {
    fn default() -> Self {
        Self {
            normalizer: None,
            pieces: Vec::new(),
            unk_id: None,
            bos_id: None,
            eos_id: None,
            pad_id: None,
            add_bos: false,
            add_eos: false,
            dummy_prefix: true,
            remove_extra_whitespaces: true,
            escape_whitespaces: true,
            added_tokens: HashMap::new(),
        }
    }
}

fn check_pretokenizer(pt: &JsonValue) -> Result<(), String> {
    let unsupported = || crate::common::describe_pretokenizer(pt);
    let meta = if pt.has_type("Sequence") {
        let Some([first, last]) = pt.get("pretokenizers").and_then(JsonValue::as_array) else {
            return Err(unsupported());
        };
        if !first.has_type("WhitespaceSplit") {
            return Err(unsupported());
        }
        last
    } else {
        pt
    };
    if !meta.has_type("Metaspace") {
        return Err(unsupported());
    }
    for key in ["replacement", "prepend_scheme", "add_prefix_space", "split"] {
        let Some(value) = meta.get(key) else { continue };
        let valid = match key {
            "replacement" => value.as_str() == Some("\u{2581}"),
            "prepend_scheme" => value.as_str() == Some("always"),
            _ => value.as_bool() == Some(true),
        };
        if !valid {
            return Err(format!("Metaspace{{{key}:{}}}", value.setting_value()));
        }
    }
    Ok(())
}

impl SentencePieceTokenizer {
    /// **Unstable**: load from native protobuf; protobuf parsing logic subject to change.
    ///
    /// Load from a native `tokenizer.model` SentencePiece protobuf file.
    pub fn from_model_file(path: &Path) -> Result<Self, InferenceError> {
        let bytes = fs::read(path).map_err(|e| {
            InferenceError::Tokenizer(format!("failed to read {}: {e}", path.display()))
        })?;
        Self::from_model_bytes(&bytes)
    }

    /// Parse the exact native SentencePiece bytes supplied by a loader.
    pub fn from_model_bytes(bytes: &[u8]) -> Result<Self, InferenceError> {
        let model = parse_sentencepiece_model(bytes)?;
        Self::from_parsed_model(
            model,
            DEFAULT_SENTENCEPIECE_CACHE_CAPACITY,
            DEFAULT_SENTENCEPIECE_MAX_SEQ_LEN,
        )
    }

    /// **Unstable**: load from HF tokenizer.json; JSON schema assumptions may change.
    ///
    /// Load from a Hugging Face `tokenizer.json` file.
    pub fn from_tokenizer_json(path: &Path) -> Result<Self, InferenceError> {
        let json = parse_typed_json(&crate::common::read_text_file(path)?, "Unigram")?;
        Self::from_json(json)
    }

    /// **Unstable**: load from HF tokenizer.json string; JSON schema assumptions may change.
    ///
    /// Load from a Hugging Face `tokenizer.json` payload.
    pub fn from_tokenizer_json_str(text: &str) -> Result<Self, InferenceError> {
        Self::from_json(parse_typed_json(text, "Unigram")?)
    }

    pub(super) fn from_json(json: TokenizerJson) -> Result<Self, InferenceError> {
        let root = &json.root;
        crate::common::check_pretokenizer(root, check_pretokenizer)?;
        let vocab = match json.scored_vocab {
            Some(vocab) => vocab,
            None => scored_vocab_from_tree(root)?,
        };

        // SentencePiece serializes a model-level `byte_fallback` flag in
        // tokenizer.json. Shape-inference of `<0xNN>` pieces is the recovery
        // signal when the flag is true or absent (HF byte-fallback models set
        // it true; some recovery paths omit it). Only an explicit `false`
        // suppresses inference — so a model that genuinely declares no byte
        // fallback keeps a literal `<0xNN>` text token as Normal (#255).
        let byte_fallback_enabled = json_path(root, &["model", "byte_fallback"])
            .and_then(JsonValue::as_bool)
            != Some(false);

        let to_entry = |(piece, score): (String, f64)| {
            // tokenizer.json does not carry SentencePiece piece-type tags, so a
            // `<0xNN>` byte-fallback piece would otherwise be loaded as Normal and
            // inserted into the trie as literal text — leaving byte_fallback_ids
            // empty and breaking OOV byte fallback in viterbi_encode. Recover the
            // Byte type from the `<0xNN>` shape, mirroring the .model loader (#255).
            let kind = if byte_fallback_enabled && parse_byte_piece(&piece).is_some() {
                SentencePieceType::Byte
            } else {
                SentencePieceType::Normal
            };
            SentencePieceEntry {
                piece,
                score: score as f32,
                kind,
            }
        };
        let pieces: Vec<_> = vocab.into_iter().map(to_entry).collect();

        // Prefer the first alias, but the last row for a repeated piece, as in the trie.
        let special_id = |names: &[&str]| {
            names.iter().find_map(|&name| {
                pieces
                    .iter()
                    .rposition(|p| p.piece == name)
                    .map(|i| i as u32)
            })
        };
        let unk_id = json_path(root, &["model", "unk_id"])
            .and_then(JsonValue::as_u64)
            .map(|value| checked_special_id(value, "unk_id"))
            .transpose()?
            .or_else(|| special_id(&["<unk>"]));

        let pp = parse_post_processor_flags(root);
        // The template names its own special tokens, which can differ from <s>/</s> in the vocabulary.
        let bos_id = pp.bos_id.or_else(|| special_id(&["<bos>", "<s>"]));
        let eos_id = pp.eos_id.or_else(|| special_id(&["<eos>", "</s>"]));
        let pad_id = special_id(&["<pad>"]);
        let model = ParsedSentencePieceModel {
            normalizer: precompiled::Pipeline::from_json(root)?.map(Arc::new),
            pieces,
            unk_id,
            bos_id,
            eos_id,
            pad_id,
            add_bos: pp.add_bos,
            add_eos: pp.add_eos,
            dummy_prefix: true,
            remove_extra_whitespaces: true,
            escape_whitespaces: true,
            added_tokens: parse_added_tokens(root),
        };

        Self::from_parsed_model(
            model,
            DEFAULT_SENTENCEPIECE_CACHE_CAPACITY,
            DEFAULT_SENTENCEPIECE_MAX_SEQ_LEN,
        )
    }

    fn from_parsed_model(
        mut model: ParsedSentencePieceModel,
        cache_capacity: usize,
        max_seq_len: usize,
    ) -> Result<Self, InferenceError> {
        let unk_id = model.unk_id.ok_or_else(|| {
            InferenceError::Tokenizer("SentencePiece model missing unk_id".into())
        })?;
        let pad_id = model.pad_id.unwrap_or(unk_id);

        // These IDs can be emitted without a trie match. Bound them to the base
        // pieces before a malformed JSON or protobuf ID reaches the embedding table.
        let vocab_len = model.pieces.len() as u32;
        for (name, id) in [
            ("unk_id", Some(unk_id)),
            ("pad_id", Some(pad_id)),
            ("bos_id", model.bos_id),
            ("eos_id", model.eos_id),
        ] {
            if let Some(id) = id
                && id >= vocab_len
            {
                return Err(InferenceError::Tokenizer(format!(
                    "SentencePiece {name} ({id}) out of range for vocab size {vocab_len}"
                )));
            }
        }

        let min_score = model
            .pieces
            .iter()
            .map(|piece| piece.score)
            .fold(f32::INFINITY, f32::min);
        model.added_tokens.retain(|token, _| !token.is_empty());
        let added_ids: std::collections::HashSet<u32> =
            model.added_tokens.values().copied().collect();
        let max_slots = model
            .pieces
            .len()
            .checked_add(added_ids.len())
            .and_then(|count| count.checked_mul(crate::common::ADDED_TOKEN_SPAN_FACTOR))
            .ok_or_else(|| {
                InferenceError::Tokenizer("SentencePiece vocabulary span overflow".into())
            })?;
        let mut vocab_size = model.pieces.len();
        for &id in &added_ids {
            let id = usize::try_from(id).map_err(|_| {
                InferenceError::Tokenizer("SentencePiece added token ID exceeds usize".into())
            })?;
            if id >= max_slots {
                return Err(InferenceError::Tokenizer(format!(
                    "SentencePiece added token ID {id} out of range for vocabulary span {max_slots}"
                )));
            }
            let bound = id.checked_add(1).ok_or_else(|| {
                InferenceError::Tokenizer("SentencePiece added token ID bound overflow".into())
            })?;
            vocab_size = vocab_size.max(bound);
        }
        let mut added_tokens_sorted: Vec<String> = model.added_tokens.keys().cloned().collect();
        added_tokens_sorted.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let pieces: Arc<[SentencePieceEntry]> = model.pieces.into();
        let mut trie_entries = Vec::with_capacity(pieces.len());
        let mut byte_fallback_ids = vec![None; 256];

        for (idx, piece) in pieces.iter().enumerate() {
            let id = idx as u32;
            match piece.kind {
                SentencePieceType::Normal | SentencePieceType::UserDefined => {
                    trie_entries.push((piece.piece.as_str(), id));
                }
                SentencePieceType::Byte => {
                    if let Some(byte) = parse_byte_piece(piece.piece.as_str()) {
                        byte_fallback_ids[byte as usize] = Some(id);
                    }
                }
                SentencePieceType::Unknown
                | SentencePieceType::Control
                | SentencePieceType::Unused => {}
            }
        }

        let trie = ByteTrie::build(&trie_entries);
        drop(trie_entries);

        let inner = SentencePieceInner {
            normalizer: model.normalizer,
            pieces,
            vocab_size,
            trie: Arc::new(trie),
            min_score,
            unk_id,
            pad_id,
            bos_id: model.bos_id,
            eos_id: model.eos_id,
            add_bos: model.add_bos,
            add_eos: model.add_eos,
            max_seq_len,
            dummy_prefix: model.dummy_prefix,
            remove_extra_whitespaces: model.remove_extra_whitespaces,
            escape_whitespaces: model.escape_whitespaces,
            byte_fallback_ids,
            added_tokens: model.added_tokens,
            added_tokens_sorted,
            cache: TokenCache::new(cache_capacity),
        };

        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Test and benchmark helper: build directly from pieces.
    #[cfg(test)]
    fn from_pieces_for_test(
        pieces: Vec<SentencePieceEntry>,
        unk_id: u32,
    ) -> Result<Self, InferenceError> {
        Self::from_parsed_model(
            ParsedSentencePieceModel {
                normalizer: None,
                pieces,
                unk_id: Some(unk_id),
                bos_id: None,
                eos_id: None,
                pad_id: Some(unk_id),
                add_bos: false,
                add_eos: false,
                dummy_prefix: true,
                remove_extra_whitespaces: true,
                escape_whitespaces: true,
                added_tokens: HashMap::new(),
            },
            DEFAULT_SENTENCEPIECE_CACHE_CAPACITY,
            DEFAULT_SENTENCEPIECE_MAX_SEQ_LEN,
        )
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

    /// **Unstable**: vocabulary size accessor; count may shift with special-token handling.
    ///
    /// Access the vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    /// **Unstable**: maximum sequence length accessor.
    ///
    /// Access the maximum sequence length.
    pub fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len
    }

    /// **Unstable**. Returns the piece text for IDs in the base vocabulary.
    pub fn token_for_id(&self, id: u32) -> Option<&str> {
        self.inner.pieces.get(id as usize).map(|p| p.piece.as_str())
    }

    fn normalize(&self, text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }

        let prepared = self
            .inner
            .normalizer
            .as_ref()
            .map(|pipeline| pipeline.normalize(text));
        let text = prepared.as_deref().unwrap_or(text);
        if text.is_empty() {
            return String::new();
        }

        let mut out = String::with_capacity(text.len() + 4);
        let mut prev_was_space = false;
        let has_precompiled_normalizer = self.inner.normalizer.is_some();

        if self.inner.dummy_prefix {
            out.push(META_SPACE);
            prev_was_space = true;
        }

        for ch in text.chars() {
            let is_space = if has_precompiled_normalizer {
                ch == ' '
            } else {
                ch.is_whitespace()
            };
            if is_space {
                if !self.inner.remove_extra_whitespaces || !prev_was_space {
                    if self.inner.escape_whitespaces {
                        out.push(META_SPACE);
                    } else {
                        out.push(' ');
                    }
                }
                prev_was_space = true;
            } else {
                out.push(ch);
                prev_was_space = false;
            }
        }

        // SentencePiece drops trailing whitespace; `tokenizers` keeps a trailing
        // Metaspace piece for the precompiled JSON path, but the models were
        // trained with SentencePiece, so both paths strip it.
        if prev_was_space && self.inner.escape_whitespaces {
            while out.ends_with(META_SPACE) {
                let trim_len = META_SPACE.len_utf8();
                out.truncate(out.len() - trim_len);
            }
        } else if prev_was_space && !self.inner.escape_whitespaces {
            while out.ends_with(' ') {
                out.pop();
            }
        }

        out
    }

    /// Inserts BOS/EOS and truncates to `max_seq_len`, returning the
    /// pre-truncation token count (equal to `ids.len()` after this call
    /// unless truncation was applied, in which case it reports the larger,
    /// pre-truncation count -- including the EOS token when `add_eos` adds one).
    fn add_special_tokens_and_truncate(&self, ids: &mut Vec<u32>) -> usize {
        if self.inner.add_bos
            && let Some(id) = self.inner.bos_id
        {
            ids.insert(0, id);
        }

        let pre_truncation_len = if self.inner.add_eos && self.inner.eos_id.is_some() {
            ids.len() + 1
        } else {
            ids.len()
        };

        if self.inner.add_eos {
            if let Some(id) = self.inner.eos_id {
                if ids.len() >= self.inner.max_seq_len {
                    warn!(
                        original_len = ids.len().saturating_add(1),
                        max_seq_len = self.inner.max_seq_len,
                        "truncating SentencePiece tokenized input to preserve EOS within max_seq_len"
                    );
                }
                push_eos_preserving_limit(ids, id, self.inner.max_seq_len);
            } else if ids.len() > self.inner.max_seq_len {
                warn!(
                    original_len = ids.len(),
                    max_seq_len = self.inner.max_seq_len,
                    "truncating SentencePiece tokenized input to max_seq_len"
                );
                ids.truncate(self.inner.max_seq_len);
            }
        } else if ids.len() > self.inner.max_seq_len {
            warn!(
                original_len = ids.len(),
                max_seq_len = self.inner.max_seq_len,
                "truncating SentencePiece tokenized input to max_seq_len"
            );
            ids.truncate(self.inner.max_seq_len);
        }

        pre_truncation_len
    }

    #[cfg(test)]
    fn tokenize_to_ids(&self, text: &str) -> Vec<u32> {
        self.tokenize_to_ids_with_pre_truncation_len(text).0
    }

    /// Returns the tokenized IDs and the pre-truncation token count.
    fn tokenize_to_ids_with_pre_truncation_len(&self, text: &str) -> (Vec<u32>, usize) {
        let mut ids = Vec::new();
        if self.inner.added_tokens_sorted.is_empty() {
            self.tokenize_regular_segment(text, &mut ids);
        } else {
            let mut pos = 0usize;
            while pos < text.len() {
                if let Some((end, id)) = self.match_added_token(text, pos) {
                    ids.push(id);
                    pos = end;
                } else {
                    let segment_start = pos;
                    while pos < text.len() && self.match_added_token(text, pos).is_none() {
                        #[expect(
                            clippy::expect_used,
                            reason = "the surrounding while guard proves the index is inside the text"
                        )]
                        let ch = text[pos..]
                            .chars()
                            .next()
                            .expect("invariant: pos is inside non-empty UTF-8 text");
                        pos += ch.len_utf8();
                    }
                    self.tokenize_regular_segment(&text[segment_start..pos], &mut ids);
                }
            }
        }
        let pre_truncation_len = self.add_special_tokens_and_truncate(&mut ids);
        (ids, pre_truncation_len)
    }

    fn tokenize_regular_segment(&self, text: &str, ids: &mut Vec<u32>) {
        let normalized = self.normalize(text);
        if normalized.is_empty() {
            return;
        }

        if let Some(cached) = self.inner.cache.get_borrowed(normalized.as_str()) {
            ids.extend(cached.iter().copied());
            return;
        }

        let segment_ids = self.viterbi_encode(&normalized);
        self.inner
            .cache
            .insert(normalized.into(), segment_ids.clone());
        ids.extend(segment_ids);
    }

    fn match_added_token(&self, text: &str, pos: usize) -> Option<(usize, u32)> {
        let tail = &text[pos..];
        for token in &self.inner.added_tokens_sorted {
            if tail.starts_with(token)
                && let Some(&id) = self.inner.added_tokens.get(token)
            {
                return Some((pos + token.len(), id));
            }
        }
        None
    }

    fn viterbi_encode(&self, sentence: &str) -> Vec<u32> {
        let bytes = sentence.as_bytes();
        let size = bytes.len();
        if size == 0 {
            return Vec::new();
        }

        let unk_score = self.inner.min_score - UNK_PENALTY;
        let mut best = vec![
            BestPathNode {
                score: f32::NEG_INFINITY,
                prev: None,
                id: None,
            };
            size + 1
        ];
        best[0].score = 0.0;

        let mut start = 0usize;
        while start < size {
            #[expect(
                clippy::expect_used,
                reason = "the surrounding while guard proves the index is inside the text"
            )]
            let ch = sentence[start..]
                .chars()
                .next()
                .expect("invariant: start is inside non-empty UTF-8 sentence");
            let char_len = ch.len_utf8();
            let base_score = best[start].score;
            if !base_score.is_finite() {
                start += char_len;
                continue;
            }

            let mut has_single_piece = false;
            for (end, id) in self.inner.trie.matches(bytes, start) {
                let piece = &self.inner.pieces[id as usize];
                let candidate = base_score + piece.score;
                if candidate > best[end].score {
                    best[end].score = candidate;
                    best[end].prev = Some(start);
                    best[end].id = Some(id);
                }
                if end == start + char_len {
                    has_single_piece = true;
                }
            }

            if !has_single_piece {
                let end = start + char_len;
                let score = base_score + unk_score;
                if score > best[end].score {
                    best[end].score = score;
                    best[end].prev = Some(start);
                    best[end].id = Some(self.inner.unk_id);
                }
            }

            start += char_len;
        }

        let mut results_rev = Vec::new();
        let mut end = size;
        let mut unknown_end = None;
        while end > 0 {
            let node = &best[end];
            let Some(prev) = node.prev else {
                unknown_end.get_or_insert(end);
                #[expect(
                    clippy::expect_used,
                    reason = "end is greater than zero and lies on a UTF-8 boundary, so the prefix has a last character"
                )]
                let ch = sentence[..end]
                    .chars()
                    .last()
                    .expect("invariant: end is after a UTF-8 character boundary");
                end = end.saturating_sub(ch.len_utf8());
                continue;
            };
            if let Some(id) = node.id.filter(|&id| id != self.inner.unk_id) {
                if let Some(unknown_end) = unknown_end.take() {
                    self.append_unknown_span_reversed(&bytes[end..unknown_end], &mut results_rev);
                }
                results_rev.push(id);
            } else {
                unknown_end.get_or_insert(end);
            }
            end = prev;
        }
        if let Some(unknown_end) = unknown_end {
            self.append_unknown_span_reversed(&bytes[..unknown_end], &mut results_rev);
        }
        results_rev.reverse();
        results_rev
    }

    fn append_unknown_span_reversed(&self, bytes: &[u8], out: &mut Vec<u32>) {
        if let Some((_, id)) = self
            .inner
            .trie
            .matches(bytes, 0)
            .into_iter()
            .find(|(end, _)| *end == bytes.len())
        {
            out.push(id);
        } else if self
            .token_for_id(self.inner.unk_id)
            .is_some_and(|piece| piece.as_bytes() == bytes)
        {
            out.push(self.inner.unk_id);
        } else if bytes
            .iter()
            .all(|&byte| self.inner.byte_fallback_ids[byte as usize].is_some())
        {
            out.extend(
                bytes
                    .iter()
                    .rev()
                    .filter_map(|&byte| self.inner.byte_fallback_ids[byte as usize]),
            );
        } else {
            out.push(self.inner.unk_id);
        }
    }
}

impl Tokenizer for SentencePieceTokenizer {
    fn embedding_settings(&self) -> Option<Vec<(String, crate::common::TokenizerPolicyValue)>> {
        use crate::common::{TokenizerPolicyValue as V, base_settings, report_id, report_tokens};
        let mut settings = base_settings(
            self.inner.max_seq_len,
            self.inner.pieces.len(),
            "sentencepiece-single-v2",
        );
        settings.push(("min_score".into(), V::F32(self.inner.min_score)));
        for (key, value) in [
            ("add_bos", self.inner.add_bos),
            ("add_eos", self.inner.add_eos),
            ("dummy_prefix", self.inner.dummy_prefix),
            (
                "remove_extra_whitespaces",
                self.inner.remove_extra_whitespaces,
            ),
            ("escape_whitespaces", self.inner.escape_whitespaces),
        ] {
            settings.push((key.into(), V::Boolean(value)));
        }
        for (key, id) in [
            ("pad", Some(self.inner.pad_id)),
            ("unk", Some(self.inner.unk_id)),
            ("bos", self.inner.bos_id),
            ("eos", self.inner.eos_id),
        ] {
            report_id(&mut settings, key, id);
        }
        let fallback: Vec<_> = self
            .inner
            .byte_fallback_ids
            .iter()
            .enumerate()
            .filter_map(|(byte, id)| id.map(|id| (byte, id)))
            .collect();
        settings.push((
            "byte_fallback.count".into(),
            V::Unsigned(fallback.len() as u64),
        ));
        for (index, (byte, id)) in fallback.into_iter().enumerate() {
            settings.push((
                format!("byte_fallback.{index}.byte"),
                V::Unsigned(byte as u64),
            ));
            settings.push((
                format!("byte_fallback.{index}.id"),
                V::Unsigned(u64::from(id)),
            ));
        }
        report_tokens(&mut settings, "added", &self.inner.added_tokens);
        if let Some(normalizer) = &self.inner.normalizer {
            settings.extend(
                normalizer
                    .identity_fields()
                    .into_iter()
                    .map(|(key, value)| (key, V::String(value))),
            );
        }
        Some(settings)
    }
    fn tokenize(&self, text: &str) -> TokenizedInput {
        let (ids, pre_truncation_len) = self.tokenize_to_ids_with_pre_truncation_len(text);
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
        let mut max_len = 0usize;
        let mut all = Vec::with_capacity(texts.len());
        for text in texts {
            let (ids, pre_truncation_len) = self.tokenize_to_ids_with_pre_truncation_len(text);
            max_len = max_len.max(ids.len());
            all.push((ids, pre_truncation_len));
        }
        all.into_iter()
            .map(|(ids, pre_truncation_len)| {
                pad_ids(ids, max_len, self.inner.pad_id, pre_truncation_len)
            })
            .collect()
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

fn parse_byte_piece(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

fn checked_special_id(value: u64, name: &str) -> Result<u32, InferenceError> {
    u32::try_from(value).map_err(|_| {
        InferenceError::Tokenizer(format!("SentencePiece {name} ({value}) exceeds u32 range"))
    })
}

fn parse_sentencepiece_model(bytes: &[u8]) -> Result<ParsedSentencePieceModel, InferenceError> {
    let mut model = ParsedSentencePieceModel::default();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let (field, wire_type) = read_key(bytes, &mut pos)?;
        match (field, wire_type) {
            (1, 2) => {
                let data = read_length_delimited(bytes, &mut pos)?;
                model.pieces.push(parse_piece_message(data)?);
            }
            (2, 2) => {
                let data = read_length_delimited(bytes, &mut pos)?;
                parse_trainer_spec(data, &mut model)?;
            }
            (3, 2) => {
                let data = read_length_delimited(bytes, &mut pos)?;
                parse_normalizer_spec(data, &mut model)?;
            }
            _ => skip_field(bytes, &mut pos, wire_type)?,
        }
    }
    if model.unk_id.is_none() {
        model.unk_id = model
            .pieces
            .iter()
            .position(|piece| piece.kind == SentencePieceType::Unknown)
            .map(|idx| idx as u32)
            .or_else(|| {
                model
                    .pieces
                    .iter()
                    .position(|piece| piece.piece == "<unk>")
                    .map(|idx| idx as u32)
            });
    }
    Ok(model)
}

fn parse_piece_message(bytes: &[u8]) -> Result<SentencePieceEntry, InferenceError> {
    let mut pos = 0usize;
    let mut piece = String::new();
    let mut score = 0.0f32;
    let mut kind = SentencePieceType::Normal;
    while pos < bytes.len() {
        let (field, wire_type) = read_key(bytes, &mut pos)?;
        match (field, wire_type) {
            (1, 2) => {
                let data = read_length_delimited(bytes, &mut pos)?;
                piece = std::str::from_utf8(data)
                    .map_err(|e| {
                        InferenceError::Tokenizer(format!("invalid SentencePiece piece UTF-8: {e}"))
                    })?
                    .to_string();
            }
            (2, 5) => {
                score = read_fixed32(bytes, &mut pos)?;
            }
            (3, 0) => {
                let raw = read_varint(bytes, &mut pos)? as u32;
                kind = match raw {
                    2 => SentencePieceType::Unknown,
                    3 => SentencePieceType::Control,
                    4 => SentencePieceType::UserDefined,
                    5 => SentencePieceType::Unused,
                    6 => SentencePieceType::Byte,
                    _ => SentencePieceType::Normal,
                };
            }
            _ => skip_field(bytes, &mut pos, wire_type)?,
        }
    }
    Ok(SentencePieceEntry { piece, score, kind })
}

fn parse_trainer_spec(
    bytes: &[u8],
    model: &mut ParsedSentencePieceModel,
) -> Result<(), InferenceError> {
    let mut pos = 0usize;
    while pos < bytes.len() {
        let (field, wire_type) = read_key(bytes, &mut pos)?;
        match (field, wire_type) {
            (40, 0) => {
                model.unk_id = Some(checked_special_id(read_varint(bytes, &mut pos)?, "unk_id")?)
            }
            (41, 0) => {
                model.bos_id = Some(checked_special_id(read_varint(bytes, &mut pos)?, "bos_id")?)
            }
            (42, 0) => {
                model.eos_id = Some(checked_special_id(read_varint(bytes, &mut pos)?, "eos_id")?)
            }
            (43, 0) => {
                model.pad_id = Some(checked_special_id(read_varint(bytes, &mut pos)?, "pad_id")?)
            }
            _ => skip_field(bytes, &mut pos, wire_type)?,
        }
    }
    Ok(())
}

fn parse_normalizer_spec(
    bytes: &[u8],
    model: &mut ParsedSentencePieceModel,
) -> Result<(), InferenceError> {
    let mut pos = 0usize;
    while pos < bytes.len() {
        let (field, wire_type) = read_key(bytes, &mut pos)?;
        match (field, wire_type) {
            (3, 0) => model.dummy_prefix = read_varint(bytes, &mut pos)? != 0,
            (4, 0) => model.remove_extra_whitespaces = read_varint(bytes, &mut pos)? != 0,
            (5, 0) => model.escape_whitespaces = read_varint(bytes, &mut pos)? != 0,
            _ => skip_field(bytes, &mut pos, wire_type)?,
        }
    }
    Ok(())
}

fn read_key(bytes: &[u8], pos: &mut usize) -> Result<(u32, u8), InferenceError> {
    let key = read_varint(bytes, pos)? as u32;
    Ok((key >> 3, (key & 0x07) as u8))
}

fn read_varint(bytes: &[u8], pos: &mut usize) -> Result<u64, InferenceError> {
    let mut shift = 0u32;
    let mut value = 0u64;
    loop {
        let byte = *bytes
            .get(*pos)
            .ok_or_else(|| InferenceError::Tokenizer("unexpected end of protobuf input".into()))?;
        *pos += 1;
        value |= ((byte & 0x7F) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
        shift += 7;
        if shift >= 64 {
            return Err(InferenceError::Tokenizer(
                "protobuf varint exceeds 64 bits".into(),
            ));
        }
    }
}

fn read_length_delimited<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a [u8], InferenceError> {
    let len = read_varint(bytes, pos)? as usize;
    let end = pos
        .checked_add(len)
        .ok_or_else(|| InferenceError::Tokenizer("protobuf length overflow".into()))?;
    let slice = bytes.get(*pos..end).ok_or_else(|| {
        InferenceError::Tokenizer("truncated protobuf length-delimited field".into())
    })?;
    *pos = end;
    Ok(slice)
}

fn read_fixed32(bytes: &[u8], pos: &mut usize) -> Result<f32, InferenceError> {
    let slice = bytes
        .get(*pos..*pos + 4)
        .ok_or_else(|| InferenceError::Tokenizer("truncated protobuf fixed32 field".into()))?;
    *pos += 4;
    Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn skip_field(bytes: &[u8], pos: &mut usize, wire_type: u8) -> Result<(), InferenceError> {
    match wire_type {
        0 => {
            let _ = read_varint(bytes, pos)?;
        }
        1 => {
            *pos = pos
                .checked_add(8)
                .ok_or_else(|| InferenceError::Tokenizer("protobuf skip overflow".into()))?;
            if *pos > bytes.len() {
                return Err(InferenceError::Tokenizer(
                    "truncated protobuf fixed64 field".into(),
                ));
            }
        }
        2 => {
            let len = read_varint(bytes, pos)? as usize;
            *pos = pos
                .checked_add(len)
                .ok_or_else(|| InferenceError::Tokenizer("protobuf skip overflow".into()))?;
            if *pos > bytes.len() {
                return Err(InferenceError::Tokenizer(
                    "truncated protobuf length-delimited field".into(),
                ));
            }
        }
        5 => {
            *pos = pos
                .checked_add(4)
                .ok_or_else(|| InferenceError::Tokenizer("protobuf skip overflow".into()))?;
            if *pos > bytes.len() {
                return Err(InferenceError::Tokenizer(
                    "truncated protobuf fixed32 field".into(),
                ));
            }
        }
        other => {
            return Err(InferenceError::Tokenizer(format!(
                "unsupported protobuf wire type {other}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
