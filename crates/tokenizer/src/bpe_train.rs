//! Deterministic byte-level BPE training for the `lattice-byte-bpe-v1` profile.
//!
//! A fit cuts each document with the Qwen3.5 splitter, counts the pieces, and learns
//! merges in a fixed order: the highest weighted pair count first, ties broken by the
//! smaller left id and then the smaller right id. Neither hash order nor ingestion order
//! changes the result. The fit is written as a `tokenizer.json` text that
//! [`BpeTokenizer::from_tokenizer_json_str`] loads: four control entries at ids 0 to 3,
//! byte `b` at id `4 + b`, and merge `r` at id `260 + r`. Before the text is returned it
//! is checked to be canonical, loaded, and every counted piece is encoded by the loaded
//! tokenizer and compared with the fit's own segmentation.

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

use crate::bpe::{BpeTokenizer, QWEN35_SPLIT_PATTERN, bytes_to_unicode, qwen35_pretokenize};
use crate::common::{JsonValue, parse_json};

/// The number of control entries ahead of the byte entries.
const CONTROL_COUNT: usize = 4;

/// The id the first learned merge receives: four controls, then 256 byte entries.
pub const FIRST_MERGE_ID: u32 = 260;

/// The longest spelling, in bytes, a learned entry may have. A pair whose entries
/// together are longer is never merged.
pub const MAX_SYMBOL_BYTES: usize = 256;

const BYTE_LEVEL: &str =
    r#"{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}"#;

/// **Unstable**: the names of the four control entries, ids 0 to 3 in this order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecialTokens {
    /// Id 0, reserved for padding.
    pub pad: String,
    /// Id 1, reserved for explicit starts.
    pub bos: String,
    /// Id 2, the end of a document and of generation.
    pub eos: String,
    /// Id 3, reserved; the files this module writes never fall back to it.
    pub unk: String,
}

impl SpecialTokens {
    /// The `lattice-byte-bpe-v1` names: `<pad>`, `<bos>`, `<|endoftext|>`, `<unk>`.
    pub fn v1() -> Self {
        Self {
            pad: "<pad>".into(),
            bos: "<bos>".into(),
            eos: "<|endoftext|>".into(),
            unk: "<unk>".into(),
        }
    }

    fn names(&self) -> [&str; CONTROL_COUNT] {
        [&self.pad, &self.bos, &self.eos, &self.unk]
    }
}

/// **Unstable**: why a fit or a file check failed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TrainError {
    /// The requested vocabulary has no room for the controls and the 256 bytes.
    VocabTooSmall {
        /// The requested vocabulary size.
        vocab_size: u32,
    },
    /// A control name is empty, repeated, or the spelling of a single byte.
    BadSpecialTokens(String),
    /// A count or an id does not fit its integer type.
    Overflow(&'static str),
    /// The input holds more of something than this fit can index.
    CapacityExceeded {
        /// What ran out.
        what: &'static str,
        /// How many were seen when it ran out.
        observed: u64,
    },
    /// No pair was left to merge before the vocabulary was full.
    Exhausted {
        /// Merges learned.
        learned: u32,
        /// Merges the vocabulary size asks for.
        wanted: u32,
    },
    /// The written file did not load, or the loaded tokenizer disagrees with the fit.
    Verification(String),
    /// A file is not a canonical `lattice-byte-bpe-v1` file.
    InvalidFile(String),
}

impl fmt::Display for TrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VocabTooSmall { vocab_size } => write!(
                f,
                "vocabulary size {vocab_size} is below {FIRST_MERGE_ID}, the four controls and 256 bytes"
            ),
            Self::BadSpecialTokens(reason) => write!(f, "bad control names: {reason}"),
            Self::Overflow(what) => write!(f, "{what} overflows its integer type"),
            Self::CapacityExceeded { what, observed } => {
                write!(f, "too many {what}: {observed} seen")
            }
            Self::Exhausted { learned, wanted } => write!(
                f,
                "no pair left to merge after {learned} of {wanted} merges"
            ),
            Self::Verification(reason) => write!(f, "the written file failed its check: {reason}"),
            Self::InvalidFile(reason) => write!(f, "not a lattice-byte-bpe-v1 file: {reason}"),
        }
    }
}

impl std::error::Error for TrainError {}

/// **Unstable**: fit a `lattice-byte-bpe-v1` tokenizer to `corpus`, one item per document.
///
/// Returns the `tokenizer.json` text with a final line feed. See [`BpeTrainer`] for a fit
/// that does not hold the corpus.
pub fn train_bpe<'a>(
    corpus: impl Iterator<Item = &'a str>,
    vocab_size: u32,
    special_tokens: SpecialTokens,
) -> Result<String, TrainError> {
    let mut trainer = BpeTrainer::new(vocab_size, special_tokens)?;
    for document in corpus {
        trainer.observe(document)?;
    }
    trainer.finish()
}

/// **Unstable**: a fit fed one document at a time, so a caller can drop each document
/// once it is counted.
#[derive(Debug, Clone)]
pub struct BpeTrainer {
    vocab_size: u32,
    special: SpecialTokens,
    counts: HashMap<String, u64>,
    failed: Option<TrainError>,
}

impl BpeTrainer {
    /// A fit that stops at `vocab_size` entries, controls and bytes included.
    pub fn new(vocab_size: u32, special_tokens: SpecialTokens) -> Result<Self, TrainError> {
        if vocab_size < FIRST_MERGE_ID {
            return Err(TrainError::VocabTooSmall { vocab_size });
        }
        reserved_spellings(&special_tokens, &bytes_to_unicode())?;
        Ok(Self {
            vocab_size,
            special: special_tokens,
            counts: HashMap::new(),
            failed: None,
        })
    }

    /// Count the pieces of one document. Pieces never cross a document boundary.
    ///
    /// An error leaves the document partly counted, so every later call, and
    /// [`Self::finish`], returns the same error.
    pub fn observe(&mut self, document: &str) -> Result<(), TrainError> {
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        let result = self.count(document);
        if let Err(error) = &result {
            self.failed = Some(error.clone());
        }
        result
    }

    fn count(&mut self, document: &str) -> Result<(), TrainError> {
        for piece in qwen35_pretokenize(document) {
            if let Some(count) = self.counts.get_mut(&piece) {
                *count = count
                    .checked_add(1)
                    .ok_or(TrainError::Overflow("piece count"))?;
                continue;
            }
            if self.counts.len() >= u32::MAX as usize {
                return Err(TrainError::CapacityExceeded {
                    what: "distinct pieces",
                    observed: self.counts.len() as u64 + 1,
                });
            }
            self.counts.insert(piece, 1);
        }
        Ok(())
    }

    /// Learn the merges and return the checked `tokenizer.json` text.
    pub fn finish(self) -> Result<String, TrainError> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        let table = bytes_to_unicode();
        let reserved = reserved_spellings(&self.special, &table)?;
        let wanted = self.vocab_size - FIRST_MERGE_ID;

        let mut pieces: Vec<(String, u64)> = self.counts.into_iter().collect();
        pieces.sort_unstable_by(|left, right| left.0.cmp(&right.0));
        let (words, freqs): (Vec<Vec<u32>>, Vec<u64>) = pieces
            .iter()
            .map(|(piece, freq)| (piece.bytes().map(byte_id).collect(), *freq))
            .unzip();
        let mut fitter = Fitter::new(byte_symbols(), reserved, words, freqs)?;
        while fitter.merges.len() < wanted as usize {
            if fitter.step()?.is_none() {
                return Err(TrainError::Exhausted {
                    learned: u32::try_from(fitter.merges.len()).unwrap_or(u32::MAX),
                    wanted,
                });
            }
        }

        let json = write_json(&self.special, &fitter.symbols, &fitter.merges, &table);
        verify(&json, &pieces, &fitter.words, self.vocab_size)?;
        Ok(json)
    }
}

/// **Unstable**: check that `text` is exactly the file this module writes for its own
/// merges, and return its control names.
///
/// Every merge must name two earlier ordinary entries and spell a new entry of at most
/// [`MAX_SYMBOL_BYTES`] bytes that is not a control name. The whole text, policy fields
/// and vocabulary included, must then equal the canonical text for those merges, byte
/// for byte.
pub fn check_byte_bpe_v1(text: &str) -> Result<SpecialTokens, TrainError> {
    let invalid = TrainError::InvalidFile;
    let root = parse_json(text).map_err(|error| invalid(format!("not JSON: {error}")))?;
    let added = root
        .get("added_tokens")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| invalid("added_tokens is not an array".into()))?;
    let mut names = Vec::with_capacity(CONTROL_COUNT);
    for entry in added {
        let name = entry
            .get("content")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| invalid("an added token has no string content".into()))?;
        names.push(name.to_owned());
    }
    let Ok([pad, bos, eos, unk]) = <[String; CONTROL_COUNT]>::try_from(names) else {
        return Err(invalid(format!(
            "added_tokens holds {} entries, not {CONTROL_COUNT}",
            added.len()
        )));
    };
    let special = SpecialTokens { pad, bos, eos, unk };
    let table = bytes_to_unicode();
    let reserved = reserved_spellings(&special, &table)?;

    let merges_json = root
        .get("model")
        .and_then(|model| model.get("merges"))
        .and_then(JsonValue::as_array)
        .ok_or_else(|| invalid("model.merges is not an array".into()))?;
    let mut ids: HashMap<String, u32> = (0..=255u8)
        .map(|byte| (table[usize::from(byte)].to_string(), byte_id(byte)))
        .collect();
    let mut symbols = byte_symbols();
    let mut merges = Vec::with_capacity(merges_json.len());
    for (rank, entry) in merges_json.iter().enumerate() {
        let pair = entry
            .as_array()
            .ok_or_else(|| invalid(format!("merge {rank} is not a two-string array")))?;
        let [left, right] = pair else {
            return Err(invalid(format!("merge {rank} is not a two-string array")));
        };
        let (Some(left), Some(right)) = (left.as_str(), right.as_str()) else {
            return Err(invalid(format!("merge {rank} is not a two-string array")));
        };
        let parent = |spelling: &str| {
            ids.get(spelling).copied().ok_or_else(|| {
                invalid(format!(
                    "merge {rank} names {spelling:?}, which is not an earlier entry"
                ))
            })
        };
        let (a, b) = (parent(left)?, parent(right)?);
        let mut bytes = symbols[a as usize].clone();
        bytes.extend_from_slice(&symbols[b as usize]);
        if bytes.len() > MAX_SYMBOL_BYTES {
            return Err(invalid(format!(
                "merge {rank} spells {} bytes, more than {MAX_SYMBOL_BYTES}",
                bytes.len()
            )));
        }
        if reserved.contains(&bytes) {
            return Err(invalid(format!("merge {rank} spells a control name")));
        }
        let id = u32::try_from(symbols.len()).map_err(|_| TrainError::Overflow("entry id"))?;
        if ids.insert(format!("{left}{right}"), id).is_some() {
            return Err(invalid(format!("merge {rank} spells an existing entry")));
        }
        symbols.push(bytes);
        merges.push((a, b));
    }

    let canonical = write_json(&special, &symbols, &merges, &table);
    if canonical != text {
        let offset = canonical
            .bytes()
            .zip(text.bytes())
            .position(|(want, got)| want != got)
            .unwrap_or(canonical.len().min(text.len()));
        return Err(invalid(format!(
            "the text differs from the canonical text for its merges at byte {offset}"
        )));
    }
    Ok(special)
}

fn byte_id(byte: u8) -> u32 {
    CONTROL_COUNT as u32 + u32::from(byte)
}

/// Empty placeholders for the controls, then the 256 single bytes.
fn byte_symbols() -> Vec<Vec<u8>> {
    let mut symbols = vec![Vec::new(); CONTROL_COUNT];
    symbols.extend((0..=255u8).map(|byte| vec![byte]));
    symbols
}

/// Validate the control names and return the byte strings whose byte-level spelling
/// equals one of them, which no merge may produce.
fn reserved_spellings(
    special: &SpecialTokens,
    table: &[char],
) -> Result<HashSet<Vec<u8>>, TrainError> {
    let decoder: HashMap<char, u8> = (0..=255u8)
        .map(|byte| (table[usize::from(byte)], byte))
        .collect();
    let mut seen = HashSet::new();
    let mut reserved = HashSet::new();
    for name in special.names() {
        if name.is_empty() {
            return Err(TrainError::BadSpecialTokens(
                "a control name is empty".into(),
            ));
        }
        if !seen.insert(name) {
            return Err(TrainError::BadSpecialTokens(format!(
                "control name {name:?} appears twice"
            )));
        }
        let bytes: Option<Vec<u8>> = name.chars().map(|ch| decoder.get(&ch).copied()).collect();
        if let Some(bytes) = bytes {
            if let [byte] = bytes.as_slice() {
                return Err(TrainError::BadSpecialTokens(format!(
                    "control name {name:?} is the spelling of byte {byte}"
                )));
            }
            reserved.insert(bytes);
        }
    }
    Ok(reserved)
}

struct PairStat {
    count: u64,
    /// Words that held the pair when it was counted, possibly stale or repeated.
    words: Vec<u32>,
}

/// The merge loop over counted words.
struct Fitter {
    symbols: Vec<Vec<u8>>,
    known: HashSet<Vec<u8>>,
    reserved: HashSet<Vec<u8>>,
    words: Vec<Vec<u32>>,
    freqs: Vec<u64>,
    pairs: HashMap<(u32, u32), PairStat>,
    order: BTreeSet<(Reverse<u64>, u32, u32)>,
    banned: HashSet<(u32, u32)>,
    merges: Vec<(u32, u32)>,
}

impl Fitter {
    fn new(
        symbols: Vec<Vec<u8>>,
        reserved: HashSet<Vec<u8>>,
        words: Vec<Vec<u32>>,
        freqs: Vec<u64>,
    ) -> Result<Self, TrainError> {
        let mut pairs: HashMap<(u32, u32), PairStat> = HashMap::new();
        for (index, word) in words.iter().enumerate() {
            let w = u32::try_from(index).map_err(|_| TrainError::CapacityExceeded {
                what: "distinct pieces",
                observed: words.len() as u64,
            })?;
            for pair in word.windows(2) {
                let key = (pair[0], pair[1]);
                if !fits(&symbols, key) {
                    continue;
                }
                let stat = pairs.entry(key).or_insert_with(|| PairStat {
                    count: 0,
                    words: Vec::new(),
                });
                stat.count = stat
                    .count
                    .checked_add(freqs[index])
                    .ok_or(TrainError::Overflow("pair count"))?;
                if stat.words.last() != Some(&w) {
                    stat.words.push(w);
                }
            }
        }
        let order = pairs
            .iter()
            .map(|(&(a, b), stat)| (Reverse(stat.count), a, b))
            .collect();
        let known = symbols.iter().filter(|s| !s.is_empty()).cloned().collect();
        Ok(Self {
            symbols,
            known,
            reserved,
            words,
            freqs,
            pairs,
            order,
            banned: HashSet::new(),
            merges: Vec::new(),
        })
    }

    fn tracks(&self, key: (u32, u32)) -> bool {
        !self.banned.contains(&key) && fits(&self.symbols, key)
    }

    /// Learn the next merge and return it with its count, or `None` when no pair is
    /// left.
    fn step(&mut self) -> Result<Option<(u32, u32, u64)>, TrainError> {
        loop {
            let Some(&(Reverse(count), a, b)) = self.order.iter().next() else {
                return Ok(None);
            };
            self.order.remove(&(Reverse(count), a, b));
            let stat = self.pairs.remove(&(a, b)).ok_or_else(|| {
                TrainError::Verification("the pair order holds a pair the table does not".into())
            })?;
            self.banned.insert((a, b));
            let mut merged = self.symbols[a as usize].clone();
            merged.extend_from_slice(&self.symbols[b as usize]);
            if self.known.contains(&merged) || self.reserved.contains(&merged) {
                continue;
            }
            let id =
                u32::try_from(self.symbols.len()).map_err(|_| TrainError::Overflow("entry id"))?;
            self.known.insert(merged.clone());
            self.symbols.push(merged);
            self.merges.push((a, b));
            self.apply(a, b, id, stat.words)?;
            return Ok(Some((a, b, count)));
        }
    }

    /// Replace every non-overlapping `a b`, left to right, with `id` in the words that
    /// may hold it, and move the pair counts by the change.
    fn apply(
        &mut self,
        a: u32,
        b: u32,
        id: u32,
        mut candidates: Vec<u32>,
    ) -> Result<(), TrainError> {
        candidates.sort_unstable();
        candidates.dedup();
        let mut deltas: HashMap<(u32, u32), i128> = HashMap::new();
        let mut gained: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for w in candidates {
            let word = &self.words[w as usize];
            if !word.windows(2).any(|pair| pair[0] == a && pair[1] == b) {
                continue;
            }
            let freq = i128::from(self.freqs[w as usize]);
            let mut next = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                    next.push(id);
                    i += 2;
                } else {
                    next.push(word[i]);
                    i += 1;
                }
            }
            for pair in word.windows(2) {
                let key = (pair[0], pair[1]);
                if self.tracks(key) {
                    *deltas.entry(key).or_insert(0) -= freq;
                }
            }
            for pair in next.windows(2) {
                let key = (pair[0], pair[1]);
                if self.tracks(key) {
                    *deltas.entry(key).or_insert(0) += freq;
                    if key.0 == id || key.1 == id {
                        let list = gained.entry(key).or_default();
                        if list.last() != Some(&w) {
                            list.push(w);
                        }
                    }
                }
            }
            self.words[w as usize] = next;
        }

        for (key, delta) in deltas {
            if delta == 0 {
                continue;
            }
            let old = self.pairs.get(&key).map_or(0, |stat| stat.count);
            if old > 0 {
                self.order.remove(&(Reverse(old), key.0, key.1));
            }
            let new = i128::from(old) + delta;
            if new < 0 {
                return Err(TrainError::Verification(
                    "a pair count fell below zero".into(),
                ));
            }
            if new == 0 {
                self.pairs.remove(&key);
                continue;
            }
            let new = u64::try_from(new).map_err(|_| TrainError::Overflow("pair count"))?;
            self.pairs
                .entry(key)
                .or_insert_with(|| PairStat {
                    count: 0,
                    words: Vec::new(),
                })
                .count = new;
            self.order.insert((Reverse(new), key.0, key.1));
        }
        for (key, words) in gained {
            if let Some(stat) = self.pairs.get_mut(&key) {
                stat.words.extend(words);
            }
        }
        Ok(())
    }
}

fn fits(symbols: &[Vec<u8>], (a, b): (u32, u32)) -> bool {
    symbols[a as usize].len() + symbols[b as usize].len() <= MAX_SYMBOL_BYTES
}

/// Load the written file and require it to encode every counted piece as the fit did.
fn verify(
    json: &str,
    pieces: &[(String, u64)],
    words: &[Vec<u32>],
    vocab_size: u32,
) -> Result<(), TrainError> {
    check_byte_bpe_v1(json).map_err(|error| {
        TrainError::Verification(format!("the written file is not canonical: {error}"))
    })?;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).map_err(|error| {
        TrainError::Verification(format!("the written file does not load: {error}"))
    })?;
    if tokenizer.vocab_size() != vocab_size as usize {
        return Err(TrainError::Verification(format!(
            "the loaded vocabulary holds {} ids, not {vocab_size}",
            tokenizer.vocab_size()
        )));
    }
    for ((piece, _), word) in pieces.iter().zip(words) {
        let ids = tokenizer.encode_piece(piece);
        if ids != *word {
            return Err(TrainError::Verification(format!(
                "the loaded file encodes the piece {piece:?} as {ids:?}, the fit as {word:?}"
            )));
        }
    }
    Ok(())
}

fn write_json(
    special: &SpecialTokens,
    symbols: &[Vec<u8>],
    merges: &[(u32, u32)],
    table: &[char],
) -> String {
    let spell = |id: u32| -> String {
        symbols[id as usize]
            .iter()
            .map(|&byte| table[usize::from(byte)])
            .collect()
    };
    let mut out = String::new();
    out.push_str(r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":["#);
    for (id, name) in special.names().into_iter().enumerate() {
        if id > 0 {
            out.push(',');
        }
        out.push_str(r#"{"id":"#);
        out.push_str(&id.to_string());
        out.push_str(r#","content":"#);
        push_json_string(&mut out, name);
        out.push_str(
            r#","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}"#,
        );
    }
    out.push_str(
        r#"],"normalizer":null,"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"#,
    );
    push_json_string(&mut out, QWEN35_SPLIT_PATTERN);
    out.push_str(r#"},"behavior":"Isolated","invert":false},"#);
    out.push_str(BYTE_LEVEL);
    out.push_str(r#"]},"post_processor":null,"decoder":"#);
    out.push_str(BYTE_LEVEL);
    out.push_str(
        r#","model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"#,
    );
    for (id, name) in special.names().into_iter().enumerate() {
        if id > 0 {
            out.push(',');
        }
        push_json_string(&mut out, name);
        out.push(':');
        out.push_str(&id.to_string());
    }
    for id in CONTROL_COUNT..symbols.len() {
        out.push(',');
        push_json_string(&mut out, &spell(id as u32));
        out.push(':');
        out.push_str(&id.to_string());
    }
    out.push_str(r#"},"merges":["#);
    for (rank, &(a, b)) in merges.iter().enumerate() {
        if rank > 0 {
            out.push(',');
        }
        out.push('[');
        push_json_string(&mut out, &spell(a));
        out.push(',');
        push_json_string(&mut out, &spell(b));
        out.push(']');
    }
    out.push_str("]}}\n");
    out
}

/// Quote `text` as a JSON string: quote and backslash escaped, U+0000 to U+001F as
/// lowercase `\u00xx`, every other scalar literal.
fn push_json_string(out: &mut String, text: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            ch if u32::from(ch) < 0x20 => {
                let code = u32::from(ch) as usize;
                out.push_str("\\u00");
                out.push(char::from(HEX[code >> 4]));
                out.push(char::from(HEX[code & 0xf]));
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests;
