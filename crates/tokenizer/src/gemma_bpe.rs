//! Gemma 4 BPE tokenizer: literal-space `Split` pre-tokenizer + `▁` (U+2581)
//! metaspace-style normalizer, per the target `tokenizer.json` read for
//! ADR-082 G17.
//!
//! This is an **additive, explicitly-selected** path — `GemmaBpeTokenizer`
//! is never reached through [`crate::common::load_tokenizer`] or
//! [`crate::common::tokenizer_from_json_str`]; callers construct
//! it directly. The existing Qwen-oriented [`crate::BpeTokenizer`]
//! loader's `validate_bpe_pretokenizer` continues to reject Gemma's
//! `tokenizer.json` (a literal-string `Split`, not a regex `Split`/
//! `ByteLevel`), which proves this path is additive rather than a silent
//! widening of the existing loader — see
//! `tests/gemma4_tokenizer_goldens_test.rs`.
//!
//! Pipeline, read directly from the target `tokenizer.json`
//! (`google/gemma-4-E2B-it` @ `4adf15748de9e1a0097b6274cee9c15836c41c37`):
//!
//! - `normalizer`: `Replace(" " -> "▁")` — a literal replace, with no
//!   dummy-prefix insertion and no leading/trailing-whitespace stripping
//!   (unlike this crate's SentencePiece Unigram path).
//! - `pre_tokenizer`: `Split(pattern=" ", behavior=MergedWithPrevious)` — a
//!   literal-string split. Because the normalizer has already consumed every
//!   space, this never fires in practice: the whole normalized string is one
//!   pre-token, matching the empirically observed behavior (`"a  b   c"` ->
//!   `["a", "▁▁", "b", "▁▁▁", "c"]`, i.e. the BPE merge algorithm — not
//!   pre-tokenization — decides where multi-`▁` runs group).
//! - `model`: `BPE` with `byte_fallback: true`, `fuse_unk: true`, no
//!   `continuing_subword_prefix`/`end_of_word_suffix`. Initial symbols are
//!   per-Unicode-scalar: a character present in `vocab` as its own token
//!   starts as that token; otherwise its UTF-8 bytes become individual
//!   `<0xXX>` byte-fallback tokens when all are in the vocabulary (verified:
//!   `\u{10300}` -> four single-byte tokens). Incomplete byte fallback
//!   produces a fused unknown token. No merge rule ever pairs two byte-fallback tokens
//!   in the target vocab, so once introduced they never re-merge.
//! - `decoder`: `Sequence[Replace("▁" -> " "), ByteFallback, Fuse]`.

use crate::bpe::{merge, parse_merges_json};
use crate::common::{
    BpeJson, JsonValue, TokenizedInput, Tokenizer, json_object_to_vocab, json_path, pad_ids,
    parse_added_tokens, parse_bpe_json, parse_json, parse_rendered_added_tokens,
};
use crate::piece_table::PieceTable;
use lattice_inference_core::InferenceError;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

/// U+2581 LOWER ONE EIGHTH BLOCK, used by SentencePiece-descended tokenizers
/// as a metaspace marker for the literal ASCII space.
const METASPACE: char = '\u{2581}';
const DEFAULT_MAX_SEQ_LEN: usize = 4_096;

/// **Unstable**: additive Gemma-family byte-level BPE tokenizer; API evolving.
/// See the module docs for why this is a separate type from
/// [`crate::BpeTokenizer`].
#[derive(Debug, Clone)]
pub struct GemmaBpeTokenizer {
    inner: Arc<GemmaBpeInner>,
}

#[derive(Debug, Clone)]
struct GemmaBpeInner {
    vocab: PieceTable,
    vocab_size: usize,
    merges: merge::Ranks,
    special_tokens: HashMap<String, u32>,
    special_token_trie: SpecialTokenTrie,
    /// Rendered decode text for added tokens with `special=false`. Empty for
    /// the target checkpoint (all 24 added tokens are `special=true`), kept
    /// for shape parity with the general loading contract.
    added_render: HashMap<u32, String>,
    /// Added-token ids with `special=true`: dropped on decode, matching
    /// `skip_special_tokens=True` (HF `tokenizers` default).
    special_skip_ids: HashSet<u32>,
    pad_id: u32,
    unk_id: Option<u32>,
    max_seq_len: usize,
}

#[derive(Debug, Clone)]
struct SpecialTokenTrie {
    nodes: Vec<SpecialTokenTrieNode>,
}

#[derive(Debug, Clone)]
struct SpecialTokenTrieNode {
    children: Vec<(u8, usize)>,
    terminal_id: Option<u32>,
}

impl SpecialTokenTrie {
    fn new() -> Self {
        Self {
            nodes: vec![SpecialTokenTrieNode {
                children: Vec::new(),
                terminal_id: None,
            }],
        }
    }

    fn from_tokens(tokens: &HashMap<String, u32>) -> Self {
        let mut trie = Self::new();
        for (token, &id) in tokens {
            trie.insert(token, id);
        }
        trie
    }

    fn insert(&mut self, token: &str, id: u32) {
        let mut node_index = 0;
        for &byte in token.as_bytes() {
            let child_index = match self.nodes[node_index]
                .children
                .binary_search_by_key(&byte, |&(key, _)| key)
            {
                Ok(child_position) => self.nodes[node_index].children[child_position].1,
                Err(child_position) => {
                    let child_index = self.nodes.len();
                    self.nodes.push(SpecialTokenTrieNode {
                        children: Vec::new(),
                        terminal_id: None,
                    });
                    self.nodes[node_index]
                        .children
                        .insert(child_position, (byte, child_index));
                    child_index
                }
            };
            node_index = child_index;
        }
        self.nodes[node_index].terminal_id = Some(id);
    }

    fn match_at(&self, text: &str, pos: usize) -> Option<(usize, u32)> {
        let mut node_index = 0;
        let mut best = None;
        for (offset, &byte) in text.as_bytes()[pos..].iter().enumerate() {
            let Some(child_position) = self.nodes[node_index]
                .children
                .binary_search_by_key(&byte, |&(key, _)| key)
                .ok()
            else {
                break;
            };
            node_index = self.nodes[node_index].children[child_position].1;
            if let Some(id) = self.nodes[node_index].terminal_id {
                best = Some((pos + offset + 1, id));
            }
        }
        best
    }
}

impl GemmaBpeTokenizer {
    /// **Unstable**: load from a Hugging Face `tokenizer.json` file.
    /// Selected explicitly by the caller — never reached via
    /// [`crate::common::load_tokenizer`]'s model-type sniffing.
    pub fn from_tokenizer_json(path: &Path) -> Result<Self, InferenceError> {
        let text = fs::read_to_string(path).map_err(|e| {
            InferenceError::Tokenizer(format!("failed to read {}: {e}", path.display()))
        })?;
        Self::from_tokenizer_json_str(&text)
    }

    /// **Unstable**: load from a Hugging Face `tokenizer.json` string.
    ///
    /// Fails closed if the declared `model.type`, `normalizer`,
    /// `pre_tokenizer`, `decoder`, or the `model` fields the encode/decode
    /// logic depends on do not match the Gemma shape this path was built
    /// against (see `validate_gemma_bpe_shape` and the module docs) — this
    /// constructor makes an explicit structural claim about its input,
    /// rather than best-effort adapting.
    pub fn from_tokenizer_json_str(text: &str) -> Result<Self, InferenceError> {
        Self::from_gemma_json(parse_bpe_json(text)?)
    }

    fn from_gemma_json(json: BpeJson) -> Result<Self, InferenceError> {
        validate_gemma_bpe_shape(&json.root)?;
        Self::build_from_validated(json, DEFAULT_MAX_SEQ_LEN)
    }

    /// **Unstable**: load an ERNIE-family SentencePiece-BPE
    /// `tokenizer.json` file (PaddleOCR-VL's `LlamaTokenizer`-class fast
    /// serialization). Selected explicitly by the caller, exactly like the
    /// Gemma constructor above. The maximum sequence length comes from a
    /// positive `truncation.max_length` in `tokenizer.json`, or otherwise
    /// from a positive `model_max_length` in the sibling
    /// `tokenizer_config.json`.
    pub fn from_ernie_tokenizer_json(path: &Path) -> Result<Self, InferenceError> {
        let text = fs::read_to_string(path).map_err(|e| {
            InferenceError::Tokenizer(format!("failed to read {}: {e}", path.display()))
        })?;
        let json = parse_bpe_json(&text)?;
        validate_ernie_bpe_shape(&json.root)?;
        let max_seq_len = ernie_max_seq_len(&json.root, path)?;
        Self::build_from_validated(json, max_seq_len)
    }

    /// **Unstable**: load an ERNIE-family SentencePiece-BPE `tokenizer.json`
    /// string.
    ///
    /// `max_seq_len` is supplied explicitly because a string has no sibling
    /// `tokenizer_config.json` from which to derive the limit.
    ///
    /// The ERNIE shape (read from `PaddlePaddle/PaddleOCR-VL-1.6`'s
    /// `tokenizer.json`) differs from Gemma's in exactly two
    /// behavior-identical declarations, so it shares this type's whole
    /// encode/decode engine and only the fail-closed validator differs:
    ///
    /// - `normalizer` is `Sequence([Replace(" " -> "\u{2581}")])` — the same
    ///   single replace, wrapped in a one-element `Sequence`;
    /// - `pre_tokenizer` is `null` — Gemma declares a literal-space `Split`
    ///   that never fires because the normalizer has already consumed every
    ///   space (see the module docs), so "absent" and "dead" are the same
    ///   pipeline.
    ///
    /// Every `model` field the merge/fallback logic depends on
    /// (`type == "BPE"`, `byte_fallback == true`, `fuse_unk == true`,
    /// `ignore_merges == false`, null affixes/dropout) and the exact
    /// `Sequence[Replace, ByteFallback, Fuse]` decoder are validated
    /// identically to the Gemma path.
    pub fn from_ernie_tokenizer_json_str(
        text: &str,
        max_seq_len: usize,
    ) -> Result<Self, InferenceError> {
        if max_seq_len == 0 {
            return Err(InferenceError::Tokenizer(
                "ERNIE tokenizer max_seq_len must be greater than zero".into(),
            ));
        }
        let json = parse_bpe_json(text)?;
        validate_ernie_bpe_shape(&json.root)?;
        Self::build_from_validated(json, max_seq_len)
    }

    /// Shared constructor body for the validated Gemma/ERNIE shapes: both
    /// validators guarantee the identical effective pipeline this engine
    /// implements (metaspace replace -> BPE merges with byte fallback ->
    /// run-based fallback decode), so everything past validation is common.
    fn build_from_validated(json: BpeJson, max_seq_len: usize) -> Result<Self, InferenceError> {
        let root = &json.root;
        let vocab = match json.vocab {
            Some(vocab) => vocab,
            None => {
                let tree = json_path(root, &["model", "vocab"]).ok_or_else(|| {
                    InferenceError::Tokenizer("tokenizer.json missing model.vocab".into())
                })?;
                PieceTable::from_vocab(&json_object_to_vocab(tree)?)?
            }
        };

        let merge_ranks = match json.merges {
            Some(ranks) => ranks,
            None => {
                let tree = json_path(root, &["model", "merges"]).ok_or_else(|| {
                    InferenceError::Tokenizer("tokenizer.json missing model.merges".into())
                })?;
                merge::build_ranks(&parse_merges_json(tree)?)?
            }
        };

        let mut added = parse_added_tokens(root);
        added.retain(|name, _| !name.is_empty());
        let added_ids: HashSet<u32> = added.values().copied().collect();
        let max_slots = vocab
            .len()
            .checked_add(added_ids.len())
            .and_then(|count| count.checked_mul(crate::common::ADDED_TOKEN_SPAN_FACTOR))
            .ok_or_else(|| {
                InferenceError::Tokenizer("Gemma BPE vocabulary span overflow".into())
            })?;
        let mut vocab_size = vocab.slots();
        for &id in &added_ids {
            let id = usize::try_from(id).map_err(|_| {
                InferenceError::Tokenizer("Gemma BPE added token ID exceeds usize".into())
            })?;
            if id >= max_slots {
                return Err(InferenceError::Tokenizer(format!(
                    "Gemma BPE added token ID {id} out of range for vocabulary span {max_slots}"
                )));
            }
            let bound = id.checked_add(1).ok_or_else(|| {
                InferenceError::Tokenizer("Gemma BPE added token ID bound overflow".into())
            })?;
            vocab_size = vocab_size.max(bound);
        }
        let added_render: HashMap<u32, String> = parse_rendered_added_tokens(root);
        let rendered_ids: HashSet<u32> = added_render.keys().copied().collect();
        let special_skip_ids: HashSet<u32> = added
            .values()
            .copied()
            .filter(|id| !rendered_ids.contains(id))
            .collect();

        let mut special_tokens = added;
        for name in ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"] {
            if let Some(id) = vocab.id(name) {
                special_tokens.entry(name.to_string()).or_insert(id);
            }
        }
        let special_token_trie = SpecialTokenTrie::from_tokens(&special_tokens);

        let pad_id = vocab.id("<pad>").unwrap_or(0);
        let unk_id = vocab.id("<unk>");
        if json_path(root, &["model", "unk_token"]).and_then(JsonValue::as_str) == Some("<unk>")
            && unk_id.is_none()
        {
            return Err(InferenceError::Tokenizer(
                "SentencePiece BPE model.unk_token declares \"<unk>\" but model.vocab has no \"<unk>\" entry"
                    .into(),
            ));
        }

        Ok(Self {
            inner: Arc::new(GemmaBpeInner {
                vocab,
                vocab_size,
                merges: merge_ranks,
                special_tokens,
                special_token_trie,
                added_render,
                special_skip_ids,
                pad_id,
                unk_id,
                max_seq_len,
            }),
        })
    }

    /// **Unstable**: override the configured maximum sequence length.
    pub fn with_max_seq_len(mut self, max_seq_len: usize) -> Self {
        Arc::make_mut(&mut self.inner).max_seq_len = max_seq_len;
        self
    }

    /// **Unstable**: returns the vocabulary spelling for `id`; added tokens
    /// return their declared content.
    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.inner
            .special_tokens
            .iter()
            .find_map(|(token, &token_id)| (token_id == id).then_some(token.as_str()))
            .or_else(|| self.inner.vocab.piece(id))
    }

    /// Returns the tokenized IDs and the pre-truncation token count.
    fn tokenize_to_ids(&self, text: &str) -> (Vec<u32>, usize) {
        let mut ids = Vec::new();
        let mut segment_start = 0usize;
        let mut pos = 0usize;
        while pos < text.len() {
            if let Some((special_end, special_id)) = self.match_special(text, pos) {
                if segment_start < pos {
                    self.encode_segment(&text[segment_start..pos], &mut ids);
                }
                ids.push(special_id);
                pos = special_end;
                segment_start = pos;
                continue;
            }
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
        if segment_start < text.len() {
            self.encode_segment(&text[segment_start..], &mut ids);
        }
        let pre_truncation_len = ids.len();
        if ids.len() > self.inner.max_seq_len {
            ids.truncate(self.inner.max_seq_len);
        }
        (ids, pre_truncation_len)
    }

    /// The ids of `text` encoded as ordinary text. No added token is matched, so an added
    /// token's spelling inside `text` becomes the ids of its characters. Nothing is truncated.
    pub(crate) fn encode_text_without_added_tokens(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        self.encode_segment(text, &mut ids);
        ids
    }

    fn match_special(&self, text: &str, pos: usize) -> Option<(usize, u32)> {
        self.inner.special_token_trie.match_at(text, pos)
    }

    /// Normalize (space -> ▁), split into initial BPE symbols (char, or
    /// complete per-byte fallback or a fused unknown), then merge.
    fn encode_segment(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut symbols: Vec<String> = Vec::with_capacity(text.len());
        let mut pending_unknown = false;
        for ch in text.chars() {
            let mapped = if ch == ' ' { METASPACE } else { ch };
            let single = mapped.to_string();
            if self.inner.vocab.id(&single).is_some() {
                if pending_unknown {
                    symbols.push("<unk>".to_string());
                    pending_unknown = false;
                }
                symbols.push(single);
                continue;
            }
            let mut buf = [0u8; 4];
            let mut byte_tokens: [Option<String>; 4] = [None, None, None, None];
            let mut complete = true;
            for (index, &byte) in mapped.encode_utf8(&mut buf).as_bytes().iter().enumerate() {
                let token = byte_fallback_token(byte);
                if self.inner.vocab.id(&token).is_none() {
                    complete = false;
                    break;
                }
                byte_tokens[index] = Some(token);
            }
            if complete {
                symbols.extend(byte_tokens.into_iter().flatten());
            } else if self.inner.unk_id.is_some() {
                pending_unknown = true;
            }
        }
        if pending_unknown {
            symbols.push("<unk>".to_string());
        }

        // A byte fallback such as <0xA9> is one symbol even though it spans several characters.
        for token in merge::apply(&self.inner.merges, symbols) {
            if let Some(id) = self.inner.vocab.id(&token) {
                out.push(id);
            } else if let Some(unk_id) = self.inner.unk_id {
                out.push(unk_id);
            }
        }
    }

    /// Appends the decoded text for one non-fallback token (`id`) to `out`,
    /// first flushing any pending byte-fallback run. Mirrors the pinned HF
    /// `tokenizers` decoder sequence `Replace -> ByteFallback -> Fuse`: the
    /// `Replace("▁" -> " ")` step runs per-token here, and any
    /// `<0xXX>` run is flushed (as its own `ByteFallback` step) before this
    /// token's text is appended, so token order — not raw byte order — is
    /// preserved across a run boundary.
    fn append_token(&self, id: u32, pending_fallback: &mut Vec<u8>, out: &mut String) {
        if self.inner.special_skip_ids.contains(&id) {
            return;
        }
        if let Some(content) = self.inner.added_render.get(&id) {
            flush_byte_fallback_run(pending_fallback, out);
            out.push_str(content);
            return;
        }
        let Some(tok) = self.inner.vocab.piece(id) else {
            return;
        };
        if tok.is_empty() {
            return;
        }
        if let Some(byte) = parse_byte_fallback_token(tok) {
            pending_fallback.push(byte);
            return;
        }
        flush_byte_fallback_run(pending_fallback, out);
        for ch in tok.chars() {
            if ch == METASPACE {
                out.push(' ');
            } else {
                out.push(ch);
            }
        }
    }
}

/// Flushes a run of consecutive byte-fallback bytes accumulated across
/// `<0xXX>` tokens, per the HF `tokenizers` v0.22.2 `ByteFallback` decoder
/// (`decoders/byte_fallback.rs`): a valid UTF-8 run decodes as one string:
/// an invalid run emits exactly one U+FFFD per byte in the run — never
/// `str::from_utf8_lossy`'s maximal-subpart replacement, which can collapse
/// several invalid bytes into a single U+FFFD and under-count HF's output.
fn flush_byte_fallback_run(pending: &mut Vec<u8>, out: &mut String) {
    if pending.is_empty() {
        return;
    }
    match String::from_utf8(std::mem::take(pending)) {
        Ok(valid) => out.push_str(&valid),
        Err(err) => {
            for _ in 0..err.into_bytes().len() {
                out.push('\u{FFFD}');
            }
        }
    }
}

/// Incremental counterpart of Gemma's batch decoder.
///
/// A malformed continuation invalidates the whole run, including any complete
/// scalars before it. Emit a byte run only when another token closes it or at EOF.
pub struct IncrementalByteFallbackDetokenizer<'a> {
    tokenizer: &'a GemmaBpeTokenizer,
    pending: Vec<u8>,
}

impl<'a> IncrementalByteFallbackDetokenizer<'a> {
    /// Start a new stream with no pending bytes.
    pub fn new(tokenizer: &'a GemmaBpeTokenizer) -> Self {
        Self {
            tokenizer,
            pending: Vec::new(),
        }
    }

    /// Return the text that cannot change with the next token.
    pub fn push(&mut self, id: u32) -> String {
        let mut text = String::new();
        self.tokenizer
            .append_token(id, &mut self.pending, &mut text);
        text
    }

    /// Flush the last run on natural completion.
    pub fn finish(&mut self) -> String {
        let mut text = String::new();
        flush_byte_fallback_run(&mut self.pending, &mut text);
        text
    }
}

impl Tokenizer for GemmaBpeTokenizer {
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
        let mut max_len = 0usize;
        let mut all = Vec::with_capacity(texts.len());
        for text in texts {
            let (ids, pre_truncation_len) = self.tokenize_to_ids(text);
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
        let mut out = String::new();
        let mut pending_fallback: Vec<u8> = Vec::new();
        for &id in ids {
            self.append_token(id, &mut pending_fallback, &mut out);
        }
        flush_byte_fallback_run(&mut pending_fallback, &mut out);
        Some(out)
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len
    }
}

fn ernie_max_seq_len(root: &JsonValue, tokenizer_path: &Path) -> Result<usize, InferenceError> {
    if let Some(max_seq_len) = positive_seq_len(json_path(root, &["truncation", "max_length"])) {
        return Ok(max_seq_len);
    }

    let config_path = tokenizer_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join("tokenizer_config.json");
    if let Ok(config_text) = fs::read_to_string(&config_path)
        && let Ok(config) = parse_json(&config_text)
        && let Some(max_seq_len) = positive_seq_len(config.get("model_max_length"))
    {
        return Ok(max_seq_len);
    }

    Err(InferenceError::Tokenizer(format!(
        "ERNIE tokenizer sequence limit missing: expected positive \
         truncation.max_length in {} or model_max_length in {}",
        tokenizer_path.display(),
        config_path.display()
    )))
}

fn positive_seq_len(value: Option<&JsonValue>) -> Option<usize> {
    value
        .and_then(JsonValue::as_u64)
        .filter(|&value| value > 0)
        .and_then(|value| usize::try_from(value).ok())
}

fn byte_fallback_token(byte: u8) -> String {
    format!("<0x{byte:02X}>")
}

/// Parses a `<0xXX>` byte-fallback token back into its raw byte, or `None`
/// if `tok` is not in that exact shape (2 uppercase hex digits).
fn parse_byte_fallback_token(tok: &str) -> Option<u8> {
    let hex = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// Fails closed if `root` does not match the Gemma tokenizer shape this
/// path was built against (ADR-082 G17): `model.type == "BPE"`, a
/// `Replace(" " -> "▁")` normalizer, a literal-string `Split` pre-tokenizer
/// with the exact `pattern.String == " "` / `behavior ==
/// "MergedWithPrevious"` / `invert == false` fields this loader's encode
/// path assumes (not a regex `Split`, which is the shape the existing Qwen
/// loader accepts), the exact `decoder == Sequence[Replace, ByteFallback,
/// Fuse]` order the run-based decode in this module is built against, and
/// the `model.{dropout,continuing_subword_prefix,end_of_word_suffix,
/// fuse_unk,byte_fallback,ignore_merges}` fields the BPE merge/fallback
/// logic depends on. Every field this constructor does *not* check is
/// exactly the set this loader's encode/decode logic never reads.
fn validate_gemma_bpe_shape(root: &JsonValue) -> Result<(), InferenceError> {
    validate_spm_bpe_model_fields(root, "GemmaBpeTokenizer")?;

    let normalizer = root.get("normalizer");
    let is_gemma_normalizer = normalizer.is_some_and(|n| {
        n.get("type").and_then(JsonValue::as_str) == Some("Replace")
            && json_path(n, &["pattern", "String"]).and_then(JsonValue::as_str) == Some(" ")
            && n.get("content").and_then(JsonValue::as_str) == Some("\u{2581}")
    });
    if !is_gemma_normalizer {
        return Err(InferenceError::Tokenizer(
            "GemmaBpeTokenizer expects a Replace(\" \" -> \"\u{2581}\") normalizer; \
             tokenizer.json declares a different shape, refusing to guess"
                .into(),
        ));
    }

    let pre_tokenizer = root.get("pre_tokenizer");
    let is_gemma_pretokenizer = pre_tokenizer.is_some_and(|pt| {
        pt.get("type").and_then(JsonValue::as_str) == Some("Split")
            && json_path(pt, &["pattern", "String"]).and_then(JsonValue::as_str) == Some(" ")
            && pt.get("behavior").and_then(JsonValue::as_str) == Some("MergedWithPrevious")
            && pt.get("invert").and_then(JsonValue::as_bool) == Some(false)
    });
    if !is_gemma_pretokenizer {
        return Err(InferenceError::Tokenizer(
            "GemmaBpeTokenizer expects a literal-string Split pre_tokenizer \
             (pattern.String == \" \", behavior == \"MergedWithPrevious\", \
             invert == false); tokenizer.json declares a different shape, \
             refusing to guess"
                .into(),
        ));
    }

    let decoders = root
        .get("decoder")
        .filter(|d| d.get("type").and_then(JsonValue::as_str) == Some("Sequence"))
        .and_then(|d| d.get("decoders"))
        .and_then(JsonValue::as_array);
    let Some(decoders) = decoders else {
        return Err(InferenceError::Tokenizer(
            "GemmaBpeTokenizer expects decoder == Sequence[Replace(\"\u{2581}\" -> \
             \" \"), ByteFallback, Fuse]; tokenizer.json declares a different \
             shape, refusing to guess"
                .into(),
        ));
    };
    validate_gemma_decoder_sequence(decoders)?;
    validate_spm_bpe_unknown_token(root, "GemmaBpeTokenizer")
}

/// Fails closed unless `root` matches the ERNIE SentencePiece-BPE shape
/// (see [`GemmaBpeTokenizer::from_ernie_tokenizer_json_str`]): the same
/// `model` and `decoder` contract as the Gemma validator, a one-element
/// `Sequence([Replace(" " -> "\u{2581}")])` normalizer, and an absent/null
/// `pre_tokenizer`. A Gemma-shaped file fails this validator (bare `Replace`
/// normalizer, literal-`Split` pre-tokenizer) just as an ERNIE-shaped file
/// fails the Gemma one — each constructor keeps making an explicit
/// structural claim about its input instead of best-effort adapting.
fn validate_ernie_bpe_shape(root: &JsonValue) -> Result<(), InferenceError> {
    validate_spm_bpe_model_fields(root, "ErnieBpe (GemmaBpeTokenizer ERNIE path)")?;

    let normalizer = root.get("normalizer");
    let is_ernie_normalizer = normalizer.is_some_and(|n| {
        n.get("type").and_then(JsonValue::as_str) == Some("Sequence")
            && n.get("normalizers")
                .and_then(JsonValue::as_array)
                .is_some_and(|stages| {
                    stages.len() == 1
                        && stages[0].get("type").and_then(JsonValue::as_str) == Some("Replace")
                        && json_path(&stages[0], &["pattern", "String"]).and_then(JsonValue::as_str)
                            == Some(" ")
                        && stages[0].get("content").and_then(JsonValue::as_str) == Some("\u{2581}")
                })
    });
    if !is_ernie_normalizer {
        return Err(InferenceError::Tokenizer(
            "ERNIE BPE path expects a Sequence normalizer containing exactly \
             one Replace(\" \" -> \"\u{2581}\") stage; tokenizer.json declares \
             a different shape, refusing to guess"
                .into(),
        ));
    }

    if !is_null_or_absent(root.get("pre_tokenizer")) {
        return Err(InferenceError::Tokenizer(
            "ERNIE BPE path expects pre_tokenizer == null (the normalizer has \
             already consumed every space, so any declared pre-tokenizer \
             would be a pipeline this loader does not implement); \
             tokenizer.json declares a different shape, refusing to guess"
                .into(),
        ));
    }

    let decoders = root
        .get("decoder")
        .filter(|d| d.get("type").and_then(JsonValue::as_str) == Some("Sequence"))
        .and_then(|d| d.get("decoders"))
        .and_then(JsonValue::as_array);
    let Some(decoders) = decoders else {
        return Err(InferenceError::Tokenizer(
            "ERNIE BPE path expects decoder == Sequence[Replace(\"\u{2581}\" -> \
             \" \"), ByteFallback, Fuse]; tokenizer.json declares a different \
             shape, refusing to guess"
                .into(),
        ));
    };
    validate_gemma_decoder_sequence(decoders)?;
    validate_spm_bpe_unknown_token(root, "ErnieBpe (GemmaBpeTokenizer ERNIE path)")
}

fn validate_spm_bpe_unknown_token(root: &JsonValue, who: &str) -> Result<(), InferenceError> {
    if json_path(root, &["model", "unk_token"])
        .is_some_and(|token| !matches!(token, JsonValue::Null) && token.as_str() != Some("<unk>"))
    {
        return Err(InferenceError::Tokenizer(format!(
            "{who} expects model.unk_token == \"<unk>\"; alternate unknown-token spellings are unsupported"
        )));
    }
    Ok(())
}

/// The `model`-field contract shared by the Gemma and ERNIE validators:
/// `type == "BPE"`, `byte_fallback == true`, `fuse_unk == true`,
/// `ignore_merges == false`, and null/absent
/// `dropout`/`continuing_subword_prefix`/`end_of_word_suffix` — exactly the
/// fields the BPE merge/fallback logic reads. `who` names the failing path
/// in each error so a rejection is attributable.
fn validate_spm_bpe_model_fields(root: &JsonValue, who: &str) -> Result<(), InferenceError> {
    let model_type = json_path(root, &["model", "type"])
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if model_type != "BPE" {
        return Err(InferenceError::Tokenizer(format!(
            "{who} expects tokenizer.json model.type == \"BPE\", found {model_type:?}"
        )));
    }

    let byte_fallback = json_path(root, &["model", "byte_fallback"])
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    if !byte_fallback {
        return Err(InferenceError::Tokenizer(format!(
            "{who} expects tokenizer.json model.byte_fallback == true"
        )));
    }

    let model = root.get("model").unwrap_or(&JsonValue::Null);
    if !is_null_or_absent(model.get("dropout")) {
        return Err(InferenceError::Tokenizer(format!(
            "{who} expects model.dropout == null (this loader always applies \
             BPE merges); tokenizer.json declares a different shape, refusing \
             to guess"
        )));
    }
    if !is_null_or_absent(model.get("continuing_subword_prefix")) {
        return Err(InferenceError::Tokenizer(format!(
            "{who} expects model.continuing_subword_prefix == null (this \
             loader never affix-wraps a subword); tokenizer.json declares a \
             different shape, refusing to guess"
        )));
    }
    if !is_null_or_absent(model.get("end_of_word_suffix")) {
        return Err(InferenceError::Tokenizer(format!(
            "{who} expects model.end_of_word_suffix == null (this loader \
             never affix-wraps a subword); tokenizer.json declares a \
             different shape, refusing to guess"
        )));
    }
    if model.get("fuse_unk").and_then(JsonValue::as_bool) != Some(true) {
        return Err(InferenceError::Tokenizer(format!(
            "{who} expects model.fuse_unk == true; tokenizer.json declares a \
             different shape, refusing to guess"
        )));
    }
    if model.get("ignore_merges").and_then(JsonValue::as_bool) != Some(false) {
        return Err(InferenceError::Tokenizer(format!(
            "{who} expects model.ignore_merges == false (this loader always \
             applies BPE merges); tokenizer.json declares a different shape, \
             refusing to guess"
        )));
    }

    Ok(())
}

/// `true` if `value` is absent or JSON `null` — used for model fields this
/// loader assumes are unset (`dropout`, `continuing_subword_prefix`,
/// `end_of_word_suffix`) rather than silently ignoring a populated one.
fn is_null_or_absent(value: Option<&JsonValue>) -> bool {
    matches!(value, None | Some(JsonValue::Null))
}

/// Fails closed unless `decoders` is exactly `[Replace("\u{2581}" -> " "),
/// ByteFallback, Fuse]` in that order — the declared decoder sequence this
/// loader's run-based byte-fallback decode (see [`flush_byte_fallback_run`])
/// is built against. Each mismatch names the specific stage/field so a
/// rejection is attributable to the exact declared shape that diverged.
fn validate_gemma_decoder_sequence(decoders: &[JsonValue]) -> Result<(), InferenceError> {
    let [replace, byte_fallback, fuse] = decoders else {
        return Err(InferenceError::Tokenizer(
            "GemmaBpeTokenizer expects exactly three decoder stages \
             [Replace, ByteFallback, Fuse]; tokenizer.json declares a \
             different shape, refusing to guess"
                .into(),
        ));
    };
    if replace.get("type").and_then(JsonValue::as_str) != Some("Replace") {
        return Err(InferenceError::Tokenizer(
            "GemmaBpeTokenizer expects decoder[0].type == \"Replace\"; \
             tokenizer.json declares a different shape, refusing to guess"
                .into(),
        ));
    }
    if json_path(replace, &["pattern", "String"]).and_then(JsonValue::as_str) != Some("\u{2581}") {
        return Err(InferenceError::Tokenizer(
            "GemmaBpeTokenizer expects decoder[0].pattern.String == \
             \"\u{2581}\"; tokenizer.json declares a different shape, \
             refusing to guess"
                .into(),
        ));
    }
    if replace.get("content").and_then(JsonValue::as_str) != Some(" ") {
        return Err(InferenceError::Tokenizer(
            "GemmaBpeTokenizer expects decoder[0].content == \" \"; \
             tokenizer.json declares a different shape, refusing to guess"
                .into(),
        ));
    }
    if byte_fallback.get("type").and_then(JsonValue::as_str) != Some("ByteFallback") {
        return Err(InferenceError::Tokenizer(
            "GemmaBpeTokenizer expects decoder[1].type == \"ByteFallback\"; \
             tokenizer.json declares a different shape, refusing to guess"
                .into(),
        ));
    }
    if fuse.get("type").and_then(JsonValue::as_str) != Some("Fuse") {
        return Err(InferenceError::Tokenizer(
            "GemmaBpeTokenizer expects decoder[2].type == \"Fuse\"; \
             tokenizer.json declares a different shape, refusing to guess"
                .into(),
        ));
    }
    Ok(())
}

/// Vision soft tokens per `<|image|>` placeholder (ADR-082 G11): the
/// `google/gemma-4-E2B-it` processor's default image-token budget, read
/// from the pinned checkpoint's `processor_config.json`
/// (`image_processor.image_seq_length` / `.max_soft_tokens`, both `280`) —
/// see `scripts/gemma4_tokenizer_goldens.py`'s `expansion_goldens.json`
/// output and `tests/fixtures/gemma4/tokenizer/processor_config.json`.
pub const GEMMA4_IMAGE_SOFT_TOKENS_PER_IMAGE: u32 = 280;

/// Milliseconds of audio nominally collapsed into one `<|audio|>` soft
/// token (ADR-082 G15), read from the pinned checkpoint's
/// `processor_config.json` (`audio_ms_per_token`). This is the processor's
/// own documented nominal rate, kept here as a cross-checked provenance
/// constant; the actual per-segment token count is the exact post-
/// subsampling arithmetic in [`audio_marker_expansion_tokens_from_samples`],
/// not a direct division by this constant (see that function's doc comment
/// for why a plain `ceil(duration_ms / 40)` disagrees with HF at valid
/// durations).
pub const GEMMA4_AUDIO_MS_PER_SOFT_TOKEN: u32 = 40;

/// Upper bound on audio soft tokens for a single `<|audio|>` placeholder
/// (ADR-082 G15; ≈ the card's 30 s audio limit), read from the pinned
/// checkpoint's `processor_config.json` (`audio_seq_length`).
pub const GEMMA4_AUDIO_MAX_SOFT_TOKENS: u32 = 750;

/// Sampling rate (Hz) the pinned checkpoint's audio front end assumes, read
/// from `processor_config.json`'s `feature_extractor.sampling_rate`.
pub const GEMMA4_AUDIO_SAMPLING_RATE_HZ: u32 = 16_000;

/// Mel-frame analysis window length in samples, read from
/// `processor_config.json`'s `feature_extractor.frame_length`.
pub const GEMMA4_AUDIO_FRAME_LENGTH_SAMPLES: u32 = 320;

/// Mel-frame hop length in samples, read from `processor_config.json`'s
/// `feature_extractor.hop_length`.
pub const GEMMA4_AUDIO_HOP_LENGTH_SAMPLES: u32 = 160;

/// Stage-1 marker-expansion arithmetic (ADR-082 G11/G15/G17): the number of
/// vision soft tokens `image_marker_count` `<|image|>` placeholders expand
/// to. Each placeholder expands to the fixed
/// [`GEMMA4_IMAGE_SOFT_TOKENS_PER_IMAGE`] budget — this is the processor's
/// default image-token count, not a per-image-resolution computation (that
/// resolution-dependent variant, and the actual in-sequence scatter, are
/// Stage 5/6 scope per ADR-082's stage table).
pub fn image_marker_expansion_tokens(image_marker_count: usize) -> usize {
    image_marker_count * GEMMA4_IMAGE_SOFT_TOKENS_PER_IMAGE as usize
}

/// Stage-1 marker-expansion arithmetic (ADR-082 G11/G15/G17): the exact
/// number of audio soft tokens one `<|audio|>` placeholder expands to for a
/// `num_samples`-sample raw waveform, mirroring HF
/// `Gemma4Processor._compute_audio_num_tokens` bit-for-bit (transformers @
/// `ab1771c9e42891d893189978a8009426d70b4688`,
/// `src/transformers/models/gemma4/processing_gemma4.py:260-298`):
///
/// 1. Mel-frame count from the feature extractor's semicausal framing —
///    `frame_size_for_unfold = frame_length + 1`, `pad_left = frame_length /
///    2`, `num_mel_frames = floor((num_samples + pad_left -
///    frame_size_for_unfold) / hop_length) + 1`, clamped to zero if
///    non-positive.
/// 2. Two stride-2 `Conv2d` subsampling reductions
///    (`Gemma4AudioSubSampleConvProjection`; kernel=3, stride=2, padding=1 —
///    architectural constants transcribed from the pinned source, not
///    exposed via `Gemma4AudioConfig`): `t = floor((t + 2*padding - kernel) /
///    stride) + 1`, applied twice.
/// 3. Capped at [`GEMMA4_AUDIO_MAX_SOFT_TOKENS`].
///
/// A plain `ceil(duration_ms / GEMMA4_AUDIO_MS_PER_SOFT_TOKEN)` disagrees
/// with this at valid durations — e.g. at 16 kHz a 41 ms clip is 656
/// samples -> 4 mel frames -> 2 -> 1 soft token, not `ceil(41/40) = 2`; a
/// 1-10 ms clip is 0 mel frames -> 0 soft tokens, not 1.
pub fn audio_marker_expansion_tokens_from_samples(num_samples: u32) -> u32 {
    let frame_size_for_unfold = i64::from(GEMMA4_AUDIO_FRAME_LENGTH_SAMPLES) + 1;
    let pad_left = i64::from(GEMMA4_AUDIO_FRAME_LENGTH_SAMPLES / 2);
    let hop = i64::from(GEMMA4_AUDIO_HOP_LENGTH_SAMPLES);

    let mel_frame_numerator = i64::from(num_samples) + pad_left - frame_size_for_unfold;
    let num_mel_frames = mel_frame_numerator.div_euclid(hop) + 1;
    if num_mel_frames <= 0 {
        return 0;
    }

    const SSCP_KERNEL: i64 = 3;
    const SSCP_STRIDE: i64 = 2;
    const SSCP_PADDING: i64 = 1;
    const SSCP_LAYERS: u32 = 2;

    let mut t = num_mel_frames;
    for _ in 0..SSCP_LAYERS {
        t = (t + 2 * SSCP_PADDING - SSCP_KERNEL).div_euclid(SSCP_STRIDE) + 1;
    }

    u32::try_from(t)
        .unwrap_or(0)
        .min(GEMMA4_AUDIO_MAX_SOFT_TOKENS)
}

/// Convenience wrapper over [`audio_marker_expansion_tokens_from_samples`]
/// for callers that only have a duration in milliseconds: converts to a
/// sample count at [`GEMMA4_AUDIO_SAMPLING_RATE_HZ`] — mirroring HF's own
/// `_get_num_multimodal_tokens`, which reads `audio_lengths` in samples
/// assuming the default sampling rate — before applying the exact
/// post-subsampling arithmetic.
pub fn audio_marker_expansion_tokens(duration_ms: u32) -> u32 {
    let num_samples = u64::from(duration_ms) * u64::from(GEMMA4_AUDIO_SAMPLING_RATE_HZ) / 1000;
    audio_marker_expansion_tokens_from_samples(u32::try_from(num_samples).unwrap_or(u32::MAX))
}

/// Total audio soft tokens across every `<|audio|>` placeholder's duration
/// (one entry per marker, in encounter order); see
/// [`audio_marker_expansion_tokens`].
pub fn total_audio_marker_expansion_tokens(durations_ms: &[u32]) -> usize {
    durations_ms
        .iter()
        .copied()
        .map(|ms| audio_marker_expansion_tokens(ms) as usize)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::{BpeJson, GemmaBpeTokenizer, SpecialTokenTrie, parse_bpe_json, parse_json};
    use crate::common::Tokenizer;
    use lattice_inference_core::InferenceError;

    fn tokenizer_with_added(id: u32) -> Result<GemmaBpeTokenizer, InferenceError> {
        let json = r#"{
            "normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},
            "pre_tokenizer":{"type":"Split","pattern":{"String":" "},
                "behavior":"MergedWithPrevious","invert":false},
            "decoder":{"type":"Sequence","decoders":[
                {"type":"Replace","pattern":{"String":"▁"},"content":" "},
                {"type":"ByteFallback"},{"type":"Fuse"}
            ]},
            "model":{"type":"BPE","byte_fallback":true,"fuse_unk":true,
                "ignore_merges":false,"vocab":{"<pad>":0,"a":1},"merges":[]},
            "added_tokens":[{"id":$ID,"content":"<extra>","special":false}]
        }"#
        .replace("$ID", &id.to_string());
        GemmaBpeTokenizer::from_tokenizer_json_str(&json)
    }

    #[test]
    fn added_token_id_is_below_concrete_vocab_size() {
        let tokenizer = tokenizer_with_added(2).unwrap();
        let base = tokenizer.tokenize("a");
        assert_eq!(&base.input_ids[..base.real_length], &[1]);
        assert!((base.input_ids[0] as usize) < tokenizer.vocab_size());
        let added = tokenizer.tokenize("<extra>");
        assert_eq!(&added.input_ids[..added.real_length], &[2]);
        assert!((added.input_ids[0] as usize) < tokenizer.vocab_size());
    }

    #[test]
    fn added_token_id_is_below_trait_object_vocab_size() {
        let tokenizer = tokenizer_with_added(2).unwrap();
        let tokenizer: &dyn Tokenizer = &tokenizer;
        let input = tokenizer.tokenize("<extra>");
        assert_eq!(&input.input_ids[..input.real_length], &[2]);
        assert!((input.input_ids[0] as usize) < tokenizer.vocab_size());
    }

    #[test]
    fn added_token_span_accepts_extension_and_rejects_cap() {
        let tokenizer = tokenizer_with_added(3).unwrap();
        assert_eq!(tokenizer.vocab_size(), 4);
        let input = tokenizer.tokenize("<extra>");
        assert_eq!(&input.input_ids[..input.real_length], &[3]);
        assert!(tokenizer_with_added(48).is_err());
    }

    #[test]
    fn added_token_bound_and_decode_survive_resize() {
        let tokenizer = tokenizer_with_added(2).unwrap();
        let settings = tokenizer.embedding_settings();
        let resized = tokenizer.clone().with_max_seq_len(16);
        for candidate in [&tokenizer, &resized] {
            assert_eq!(candidate.vocab_size(), 3);
            assert_eq!(candidate.token_str(2), Some("<extra>"));
            assert_eq!(candidate.decode(&[2]), Some("<extra>".into()));
            assert_eq!(candidate.embedding_settings(), settings);
        }
    }

    /// The tables read past the tree give what the tree gives, and the same refusals.
    #[test]
    fn tables_read_while_parsing_equal_the_ones_built_from_the_tree() {
        let file = |model: &str| {
            unknown_spelling_fixture("", "").replace(r#""vocab":{},"merges":[]"#, model)
        };
        let vocab = r#""vocab":{"<pad>":0,"b":1,"a":2,"\u2581":3,"\u2581ab":4,"ab":5,"<unk>":7}"#;
        let lifted = [
            format!(r#"{vocab},"merges":["a b",["\u2581","ab"],"a b"]"#),
            format!(r#""merges": [ ["a" , "b"] , ] , {vocab}"#),
            format!(r#""vocab":{{"a":0}},"merges":["b a"],{vocab},"merges":["a b"]"#),
        ];
        let from_tree = [
            // Ids that do not rise.
            r#""vocab":{"b":1,"a":0,"ab":2},"merges":["a b"]"#.to_owned(),
            // A repeated piece keeps its last id.
            r#""vocab":{"a":0,"b":1,"a":2},"merges":["a b"]"#.to_owned(),
            r#""vocab":{"a":0,"b":0},"merges":["a b"]"#.to_owned(),
            r#""vocab":{"a":0,"b":1.5},"merges":["a b"]"#.to_owned(),
            r#""vocab":{"a":4294967296},"merges":["a b"]"#.to_owned(),
            r#""vocab":{"a":400},"merges":["a b"]"#.to_owned(),
            r#""vocab":[],"merges":["a b"]"#.to_owned(),
            r#""vocab":{},"merges":["a b"]"#.to_owned(),
            format!(r#"{vocab},"merges":["a"]"#),
            format!(r#"{vocab},"merges":[["a","b","c"]]"#),
            format!(r#"{vocab},"merges":[["a",1]]"#),
            format!(r#"{vocab},"merges":{{}}"#),
            vocab.to_owned(),
            r#""merges":[]"#.to_owned(),
            format!(r#"{vocab},"merges":["a b" "b a"]"#),
            r#""vocab":{"a":0 "b":1},"merges":[]"#.to_owned(),
            r#""vocab":{"a\x":0},"merges":[]"#.to_owned(),
        ];
        // Which of two pieces with one id is named depends on a map's order, so names are left out.
        let message = |error: InferenceError| {
            let text = error.to_string();
            text.split(" for ").next().map(str::to_owned)
        };
        let describe = |tokenizer: Result<GemmaBpeTokenizer, InferenceError>| {
            tokenizer.map_err(message).map(|t| {
                let pieces: Vec<_> = (0..9)
                    .map(|id| t.token_str(id).map(str::to_owned))
                    .collect();
                let ids =
                    [" ab", "abab", "ba c"].map(|text| t.encode_text_without_added_tokens(text));
                (t.vocab_size(), pieces, ids)
            })
        };
        for (models, is_lifted) in [(&lifted[..], true), (&from_tree[..], false)] {
            for model in models {
                let text = file(model);
                let read = parse_bpe_json(&text);
                if let Ok(json) = &read {
                    assert_eq!(
                        json.vocab.is_some() && json.merges.is_some(),
                        is_lifted,
                        "{model}"
                    );
                }
                let tree = parse_json(&text).map(|root| BpeJson {
                    root,
                    vocab: None,
                    merges: None,
                });
                assert_eq!(
                    describe(read.and_then(GemmaBpeTokenizer::from_gemma_json)),
                    describe(tree.and_then(GemmaBpeTokenizer::from_gemma_json)),
                    "{model}"
                );
            }
            if is_lifted {
                let t = GemmaBpeTokenizer::from_tokenizer_json_str(&file(&models[0])).unwrap();
                assert_eq!(t.encode_text_without_added_tokens(" abab"), [4, 5]);
            }
        }
    }

    #[test]
    fn special_token_trie_prefers_the_longest_terminal() {
        let mut trie = SpecialTokenTrie::new();
        trie.insert("ab", 1);
        trie.insert("abc", 2);

        assert_eq!(trie.match_at("abc", 0), Some((3, 2)));
        assert_eq!(trie.match_at("abx", 0), Some((2, 1)));
    }

    #[test]
    fn special_token_trie_rejects_an_unterminated_shared_prefix() {
        let mut trie = SpecialTokenTrie::new();
        trie.insert("abc", 1);

        assert_eq!(trie.match_at("abx", 0), None);
    }

    #[test]
    fn special_token_trie_matches_after_a_multibyte_character() {
        let mut trie = SpecialTokenTrie::new();
        trie.insert("<loc>", 1);
        let text = "é<loc>";

        assert_eq!(trie.match_at(text, "é".len()), Some((text.len(), 1)));
    }

    #[test]
    fn special_token_trie_matches_at_the_end_of_text() {
        let mut trie = SpecialTokenTrie::new();
        trie.insert("<end>", 1);
        let text = "prefix<end>";
        let pos = text.len() - "<end>".len();

        assert_eq!(trie.match_at(text, pos), Some((text.len(), 1)));
    }

    fn unknown_spelling_fixture(unknown_field: &str, vocabulary: &str) -> String {
        format!(
            r#"{{
                "normalizer": {{"type":"Replace","pattern":{{"String":" "}},"content":"▁"}},
                "pre_tokenizer": {{"type":"Split","pattern":{{"String":" "}},"behavior":"MergedWithPrevious","invert":false}},
                "decoder": {{"type":"Sequence","decoders":[
                    {{"type":"Replace","pattern":{{"String":"▁"}},"content":" "}},
                    {{"type":"ByteFallback"}},{{"type":"Fuse"}}
                ]}},
                "added_tokens": [],
                "model": {{
                    "type":"BPE","dropout":null,{unknown_field}
                    "continuing_subword_prefix":null,"end_of_word_suffix":null,
                    "fuse_unk":true,"byte_fallback":true,"ignore_merges":false,
                    "vocab":{{{vocabulary}}},"merges":[]
                }}
            }}"#
        )
    }

    fn assert_unknown_spelling_refused(json: &str) {
        let error = super::GemmaBpeTokenizer::from_tokenizer_json_str(json)
            .expect_err("Gemma loader accepted an explicitly unsupported unknown-token spelling");
        match error {
            super::InferenceError::Tokenizer(message) => assert_eq!(
                message,
                "GemmaBpeTokenizer expects model.unk_token == \"<unk>\"; alternate unknown-token spellings are unsupported"
            ),
            other => panic!("expected unknown-token spelling refusal, got {other:?}"),
        }
    }

    fn unknown_spelling_active_ids(tokenizer: &super::GemmaBpeTokenizer, text: &str) -> Vec<u32> {
        use crate::Tokenizer;

        let input = tokenizer.tokenize(text);
        input.input_ids[..input.real_length].to_vec()
    }

    #[test]
    fn unknown_spelling_rejects_declared_alternative() {
        for unknown_id in [0, 7] {
            let vocabulary = format!(r#""<missing>":{unknown_id},"a":1,"▁":2,"<0xC3>":3"#);
            let json = unknown_spelling_fixture(r#""unk_token":"<missing>","#, &vocabulary);
            assert_unknown_spelling_refused(&json);
        }
    }

    #[test]
    fn unknown_spelling_rejects_alternative_with_canonical_decoy() {
        let json = unknown_spelling_fixture(
            r#""unk_token":"<missing>","#,
            r#""<missing>":7,"<unk>":4,"a":1,"▁":2,"<0xC3>":3"#,
        );
        assert_unknown_spelling_refused(&json);
    }

    #[test]
    fn unknown_spelling_canonical_preserves_incomplete_fallback() {
        let json = unknown_spelling_fixture(
            r#""unk_token":"<unk>","#,
            r#""<pad>":0,"<unk>":7,"a":1,"▁":2,"<0xC3>":3"#,
        );
        let tokenizer = super::GemmaBpeTokenizer::from_tokenizer_json_str(&json).unwrap();
        assert_eq!(tokenizer.token_str(7), Some("<unk>"));
        assert_eq!(unknown_spelling_active_ids(&tokenizer, "é"), vec![7]);
        assert_eq!(unknown_spelling_active_ids(&tokenizer, "éé"), vec![7]);
        assert_eq!(
            unknown_spelling_active_ids(&tokenizer, "éaé"),
            vec![7, 1, 7]
        );
    }

    #[test]
    fn fallback_stream_closes_on_text_and_preserves_skipped_tokens() {
        let json = unknown_spelling_fixture(
            "",
            r#""<pad>":0,"a":1,"▁":2,"<0xC3>":3,"<0xA9>":4,"<0xFF>":5"#,
        );
        let tokenizer = GemmaBpeTokenizer::from_tokenizer_json_str(&json).unwrap();
        let mut stream = super::IncrementalByteFallbackDetokenizer::new(&tokenizer);
        for id in [3, u32::MAX, 4] {
            assert_eq!(stream.push(id), "");
        }
        assert_eq!(stream.push(2), "é ");
        for id in [3, 4, 5] {
            assert_eq!(stream.push(id), "");
        }
        assert_eq!(stream.push(1), "\u{FFFD}\u{FFFD}\u{FFFD}a");
        assert_eq!(stream.finish(), "");
        let ids = [1, 2, 3, 4, 5, u32::MAX];
        for &a in &ids {
            for &b in &ids {
                for &c in &ids {
                    let mut decoder = super::IncrementalByteFallbackDetokenizer::new(&tokenizer);
                    let mut output = decoder.push(a);
                    output.push_str(&decoder.push(b));
                    output.push_str(&decoder.push(c));
                    output.push_str(&decoder.finish());
                    assert_eq!(output, tokenizer.decode(&[a, b, c]).unwrap());
                    assert_eq!(decoder.finish(), "");
                }
            }
        }
    }

    #[test]
    fn unknown_spelling_canonical_preserves_complete_fallback() {
        use crate::Tokenizer;

        let json = unknown_spelling_fixture(
            r#""unk_token":"<unk>","#,
            r#""<pad>":0,"<unk>":7,"a":1,"▁":2,"<0xC3>":3,"<0xA9>":4"#,
        );
        let tokenizer = super::GemmaBpeTokenizer::from_tokenizer_json_str(&json).unwrap();
        assert_eq!(
            unknown_spelling_active_ids(&tokenizer, "éé"),
            vec![3, 4, 3, 4]
        );
        assert_eq!(tokenizer.decode(&[3, 4]), Some("é".to_string()));
    }

    #[test]
    fn unknown_spelling_missing_or_null_keeps_canonical_lookup() {
        for unknown_field in ["", r#""unk_token":null,"#] {
            let json = unknown_spelling_fixture(
                unknown_field,
                r#""<pad>":0,"<unk>":7,"a":1,"▁":2,"<0xC3>":3"#,
            );
            let tokenizer = super::GemmaBpeTokenizer::from_tokenizer_json_str(&json).unwrap();
            assert_eq!(tokenizer.token_str(7), Some("<unk>"));
            assert_eq!(unknown_spelling_active_ids(&tokenizer, "éé"), vec![7]);
        }
    }

    fn assert_unknown_token_type_refused(unknown_field: &str) {
        let json = unknown_spelling_fixture(
            unknown_field,
            r#""<pad>":0,"<unk>":7,"a":1,"▁":2,"<0xC3>":3"#,
        );
        let error = super::GemmaBpeTokenizer::from_tokenizer_json_str(&json)
            .expect_err("Gemma loader accepted a non-string model.unk_token");
        match error {
            super::InferenceError::Tokenizer(message) => assert_eq!(
                message,
                "GemmaBpeTokenizer expects model.unk_token == \"<unk>\"; alternate unknown-token spellings are unsupported"
            ),
            other => panic!("expected unknown-token type refusal, got {other:?}"),
        }
    }

    #[test]
    fn unknown_token_type_rejects_number() {
        assert_unknown_token_type_refused(r#""unk_token":7,"#);
    }

    #[test]
    fn unknown_token_type_rejects_object() {
        assert_unknown_token_type_refused(r#""unk_token":{"content":"<unk>"},"#);
    }

    #[test]
    fn unknown_token_type_rejects_boolean() {
        assert_unknown_token_type_refused(r#""unk_token":true,"#);
    }

    #[test]
    fn unknown_token_type_rejects_array() {
        assert_unknown_token_type_refused(r#""unk_token":["<unk>"],"#);
    }

    #[test]
    fn unknown_token_type_absent_preserves_fallback() {
        let json = unknown_spelling_fixture("", r#""<pad>":0,"<unk>":7,"a":1,"▁":2,"<0xC3>":3"#);
        let tokenizer = super::GemmaBpeTokenizer::from_tokenizer_json_str(&json).unwrap();
        assert_eq!(tokenizer.token_str(7), Some("<unk>"));
        assert_eq!(unknown_spelling_active_ids(&tokenizer, "éé"), vec![7]);
    }

    #[test]
    fn unknown_token_type_null_preserves_fallback() {
        let json = unknown_spelling_fixture(
            r#""unk_token":null,"#,
            r#""<pad>":0,"<unk>":7,"a":1,"▁":2,"<0xC3>":3"#,
        );
        let tokenizer = super::GemmaBpeTokenizer::from_tokenizer_json_str(&json).unwrap();
        assert_eq!(tokenizer.token_str(7), Some("<unk>"));
        assert_eq!(unknown_spelling_active_ids(&tokenizer, "éé"), vec![7]);
    }

    fn ernie_unknown_token_fixture(unknown_field: &str) -> String {
        format!(
            r#"{{
                "normalizer": {{"type":"Sequence","normalizers":[
                    {{"type":"Replace","pattern":{{"String":" "}},"content":"▁"}}
                ]}},
                "pre_tokenizer": null,
                "decoder": {{"type":"Sequence","decoders":[
                    {{"type":"Replace","pattern":{{"String":"▁"}},"content":" "}},
                    {{"type":"ByteFallback"}},{{"type":"Fuse"}}
                ]}},
                "added_tokens": [],
                "model": {{
                    "type":"BPE","dropout":null,{unknown_field}
                    "continuing_subword_prefix":null,"end_of_word_suffix":null,
                    "fuse_unk":true,"byte_fallback":true,"ignore_merges":false,
                    "vocab":{{"<pad>":0,"<unk>":7,"<missing>":5,"a":1,"▁":2,"<0xC3>":3}},
                    "merges":[]
                }}
            }}"#
        )
    }

    fn assert_ernie_unknown_token_refused(unknown_field: &str) {
        let json = ernie_unknown_token_fixture(unknown_field);
        let error = super::GemmaBpeTokenizer::from_ernie_tokenizer_json_str(&json, 16)
            .expect_err("ERNIE loader accepted an unsupported model.unk_token");
        match error {
            super::InferenceError::Tokenizer(message) => assert_eq!(
                message,
                "ErnieBpe (GemmaBpeTokenizer ERNIE path) expects model.unk_token == \"<unk>\"; alternate unknown-token spellings are unsupported"
            ),
            other => panic!("expected ERNIE unknown-token refusal, got {other:?}"),
        }
    }

    #[test]
    fn ernie_unknown_token_rejects_alternative() {
        assert_ernie_unknown_token_refused(r#""unk_token":"<missing>","#);
    }

    #[test]
    fn ernie_unknown_token_rejects_number() {
        assert_ernie_unknown_token_refused(r#""unk_token":7,"#);
    }

    #[test]
    fn ernie_unknown_token_absent_preserves_fallback() {
        let json = ernie_unknown_token_fixture("");
        let tokenizer = super::GemmaBpeTokenizer::from_ernie_tokenizer_json_str(&json, 16).unwrap();
        assert_eq!(tokenizer.token_str(7), Some("<unk>"));
        assert_eq!(unknown_spelling_active_ids(&tokenizer, "éé"), vec![7]);
    }

    #[test]
    fn ernie_unknown_token_null_preserves_fallback() {
        let json = ernie_unknown_token_fixture(r#""unk_token":null,"#);
        let tokenizer = super::GemmaBpeTokenizer::from_ernie_tokenizer_json_str(&json, 16).unwrap();
        assert_eq!(tokenizer.token_str(7), Some("<unk>"));
        assert_eq!(unknown_spelling_active_ids(&tokenizer, "éé"), vec![7]);
    }

    #[test]
    fn ernie_unknown_token_canonical_preserves_fallback() {
        let json = ernie_unknown_token_fixture(r#""unk_token":"<unk>","#);
        let tokenizer = super::GemmaBpeTokenizer::from_ernie_tokenizer_json_str(&json, 16).unwrap();
        assert_eq!(tokenizer.token_str(7), Some("<unk>"));
        assert_eq!(tokenizer.token_str(5), Some("<missing>"));
        assert_eq!(
            unknown_spelling_active_ids(&tokenizer, "éaé"),
            vec![7, 1, 7]
        );
    }

    fn ernie_missing_unknown_vocab_fixture(unknown_field: &str) -> String {
        let json = ernie_unknown_token_fixture(unknown_field);
        let entry = r#""<unk>":7,"#;
        assert_eq!(json.matches(entry).count(), 1);
        json.replacen(entry, "", 1)
    }

    fn assert_missing_unknown_vocab_drops(tokenizer: &super::GemmaBpeTokenizer) {
        assert_eq!(tokenizer.token_str(7), None);
        assert_eq!(tokenizer.token_str(1), Some("a"));
        assert_eq!(
            unknown_spelling_active_ids(tokenizer, "éé"),
            Vec::<u32>::new()
        );
        assert_eq!(
            unknown_spelling_active_ids(tokenizer, "☃"),
            Vec::<u32>::new()
        );
        assert_eq!(unknown_spelling_active_ids(tokenizer, "éa☃"), vec![1]);
    }

    #[test]
    fn unknown_vocab_gemma_rejects_declared_missing_entry() {
        let json = unknown_spelling_fixture(
            r#""unk_token":"<unk>","#,
            r#""<pad>":0,"a":1,"▁":2,"<0xC3>":3"#,
        );
        let error = super::GemmaBpeTokenizer::from_tokenizer_json_str(&json)
            .expect_err("Gemma loader accepted declared <unk> missing from model.vocab");
        match error {
            super::InferenceError::Tokenizer(message) => assert_eq!(
                message,
                "SentencePiece BPE model.unk_token declares \"<unk>\" but model.vocab has no \"<unk>\" entry"
            ),
            other => panic!("expected missing declared unknown-token refusal, got {other:?}"),
        }
    }

    #[test]
    fn unknown_vocab_ernie_rejects_declared_missing_entry() {
        let json = ernie_missing_unknown_vocab_fixture(r#""unk_token":"<unk>","#);
        let error = super::GemmaBpeTokenizer::from_ernie_tokenizer_json_str(&json, 16)
            .expect_err("ERNIE loader accepted declared <unk> missing from model.vocab");
        match error {
            super::InferenceError::Tokenizer(message) => assert_eq!(
                message,
                "SentencePiece BPE model.unk_token declares \"<unk>\" but model.vocab has no \"<unk>\" entry"
            ),
            other => panic!("expected missing declared unknown-token refusal, got {other:?}"),
        }
    }

    #[test]
    fn unknown_vocab_gemma_absent_preserves_dropping() {
        let json = unknown_spelling_fixture("", r#""<pad>":0,"a":1,"▁":2,"<0xC3>":3"#);
        let tokenizer = super::GemmaBpeTokenizer::from_tokenizer_json_str(&json).unwrap();
        assert_missing_unknown_vocab_drops(&tokenizer);
    }

    #[test]
    fn unknown_vocab_gemma_null_preserves_dropping() {
        let json = unknown_spelling_fixture(
            r#""unk_token":null,"#,
            r#""<pad>":0,"a":1,"▁":2,"<0xC3>":3"#,
        );
        let tokenizer = super::GemmaBpeTokenizer::from_tokenizer_json_str(&json).unwrap();
        assert_missing_unknown_vocab_drops(&tokenizer);
    }

    #[test]
    fn unknown_vocab_ernie_absent_preserves_dropping() {
        let json = ernie_missing_unknown_vocab_fixture("");
        let tokenizer = super::GemmaBpeTokenizer::from_ernie_tokenizer_json_str(&json, 16).unwrap();
        assert_missing_unknown_vocab_drops(&tokenizer);
    }

    #[test]
    fn unknown_vocab_ernie_null_preserves_dropping() {
        let json = ernie_missing_unknown_vocab_fixture(r#""unk_token":null,"#);
        let tokenizer = super::GemmaBpeTokenizer::from_ernie_tokenizer_json_str(&json, 16).unwrap();
        assert_missing_unknown_vocab_drops(&tokenizer);
    }
}
