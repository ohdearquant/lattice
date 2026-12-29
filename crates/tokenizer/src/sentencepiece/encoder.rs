use super::SentencePieceTokenizer;
use lattice_inference_core::InferenceError;
use sha2::{Digest, Sha256};

/// Owned tables for exporting this tokenizer into an encoder file.
#[doc(hidden)]
pub struct EncoderTables {
    /// Precompiled normalization trie in double-array form.
    pub units: Vec<u32>,
    /// Zero-terminated UTF-8 replacements.
    pub pool: String,
    /// Sorted inclusive scalar intervals and their boundary classes.
    pub classes: Vec<[u32; 3]>,
    /// Start of each node's edges, followed by a sentinel.
    pub child_start: Vec<u32>,
    /// Sorted byte labels within each node.
    pub edge_byte: Vec<u8>,
    /// Destination node for each edge.
    pub edge_child: Vec<u32>,
    /// Piece id or u32::MAX at each node.
    pub terminal: Vec<u32>,
    /// Original Unigram scores in vocabulary order.
    pub scores: Vec<f32>,
    /// Literal tokens, in id order with bytewise tie-breaking.
    pub added: Vec<(String, u32)>,
    /// Minimum score before the unknown-token penalty.
    pub min_score: f32,
    /// Start token.
    pub bos: u32,
    /// End token.
    pub eos: u32,
    /// Unknown token.
    pub unk: u32,
}

fn invalid(reason: &str) -> InferenceError {
    InferenceError::Tokenizer(format!("encoder export: {reason}"))
}

impl SentencePieceTokenizer {
    /// Export a 512-position SentencePiece tokenizer with E5 normalization.
    #[doc(hidden)]
    pub fn encoder_tables(&self) -> Result<EncoderTables, InferenceError> {
        let m = &self.inner;
        let (units, pool) = m
            .normalizer
            .as_ref()
            .ok_or_else(|| invalid("missing Precompiled normalization"))?
            .encoder_map()?;
        for (ok, reason) in [
            (m.add_bos, "add_bos must be enabled"),
            (m.add_eos, "add_eos must be enabled"),
            (m.dummy_prefix, "dummy_prefix must be enabled"),
            (
                m.remove_extra_whitespaces,
                "remove_extra_whitespaces must be enabled",
            ),
            (m.escape_whitespaces, "escape_whitespaces must be enabled"),
            (m.max_seq_len == 512, "max_seq_len must be 512"),
        ] {
            if !ok {
                return Err(invalid(reason));
            }
        }
        let bos = m.bos_id.ok_or_else(|| invalid("missing bos_id"))?;
        let eos = m.eos_id.ok_or_else(|| invalid("missing eos_id"))?;
        if m.byte_fallback_ids.iter().any(Option::is_some) {
            return Err(invalid("byte fallback is unsupported"));
        }
        if m.pieces.iter().any(|p| p.piece.len() > 255) {
            return Err(invalid("piece exceeds 255 bytes"));
        }
        if m.pieces.iter().any(|p| !p.score.is_finite()) {
            return Err(invalid("non-finite Unigram score"));
        }
        let mut added: Vec<_> = m
            .added_tokens
            .iter()
            .map(|(s, &id)| (s.clone(), id))
            .collect();
        added.sort_unstable_by(|(a, i), (b, j)| i.cmp(j).then_with(|| a.cmp(b)));

        let classes = category_ranges();
        let mut digest = Sha256::new();
        for value in classes.iter().flatten() {
            digest.update(value.to_le_bytes());
        }
        // A dependency update must not silently change bytes for the same two inputs.
        if lattice_inference_core::hex_lower(&digest.finalize())
            != "1f868812e7eba5b5c08aa62bd4c8fa7cd0f24686efa4dcc673f284c96e06ca39"
        {
            return Err(invalid(
                "grapheme table differs from Unicode 17 encoder format",
            ));
        }
        Ok(EncoderTables {
            units: units.to_vec(),
            pool: pool.to_owned(),
            classes,
            child_start: m.trie.child_start.clone(),
            edge_byte: m.trie.edge_byte.clone(),
            edge_child: m.trie.edge_child.clone(),
            terminal: m.trie.terminal.clone(),
            scores: m.pieces.iter().map(|p| p.score).collect(),
            added,
            min_score: m.min_score,
            bos,
            eos,
            unk: m.unk_id,
        })
    }
}

const EXTEND: u8 = 1;
const PREPEND: u8 = 2;
const CONTROL: u8 = 3;
const SPACING: u8 = 4;
const ZWJ: u8 = 5;
const PICTO: u8 = 6;
const CONSONANT: u8 = 7;
const LINKER: u8 = 8;
const ZWNJ: u8 = 9;
const L: u8 = 10;
const V: u8 = 11;
const T: u8 = 12;
const RI: u8 = 15;

// Converter side only. The reader needs only the triples, never the dependency.
fn category_ranges() -> Vec<[u32; 3]> {
    use unicode_segmentation::UnicodeSegmentation;
    let mut scratch = String::with_capacity(16);
    let mut one = |chars: &[char]| {
        scratch.clear();
        scratch.extend(chars);
        scratch.graphemes(true).nth(1).is_none()
    };
    let mut ranges: Vec<[u32; 3]> = Vec::new();
    for c in (128..=0x10ffff).filter_map(char::from_u32) {
        let class = match c {
            '\u{ac00}'..='\u{d7a3}' => continue,
            '\u{200c}' => ZWNJ,
            '\u{200d}' => ZWJ,
            _ if !one(&[c, '\u{301}']) => CONTROL,
            _ if one(&[c, 'a']) => PREPEND,
            _ if one(&['a', c]) => {
                if one(&['क', c, 'क']) {
                    LINKER
                } else if one(&['©', c, '\u{200d}', '©']) {
                    EXTEND
                } else {
                    SPACING
                }
            }
            _ if one(&['क', '\u{94d}', c]) => CONSONANT,
            _ if one(&['©', '\u{200d}', c]) => PICTO,
            _ if one(&['\u{1f1e6}', c]) => RI,
            _ if one(&[c, '\u{1100}']) => L,
            _ if one(&['\u{1100}', c]) => V,
            _ if one(&['\u{11a8}', c]) => T,
            _ => continue,
        };
        let cp = c as u32;
        if let Some(row) = ranges.last_mut()
            && row[2] == u32::from(class)
            && row[1] + 1 == cp
        {
            row[1] = cp;
        } else {
            ranges.push([cp, cp, u32::from(class)]);
        }
    }
    ranges
}
