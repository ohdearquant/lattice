use super::SentencePieceTokenizer;
use lattice_inference_core::InferenceError;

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

        Ok(EncoderTables {
            units: units.to_vec(),
            pool: pool.to_owned(),
            classes: category_ranges(),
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

/// The ranges of scalars that share a class. A reader finds the classes of ASCII and of the
/// Hangul syllables without them.
fn category_ranges() -> Vec<[u32; 3]> {
    let mut ranges: Vec<[u32; 3]> = Vec::new();
    for c in '\u{80}'..=char::MAX {
        let class = super::grapheme::listed(c);
        if class == 0 {
            continue;
        }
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
