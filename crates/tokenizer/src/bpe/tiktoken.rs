//! The base64 byte sequence on each line is the token. Its integer is both id and merge rank.

use super::{
    BpeOptions, BpeTokenizer, DEFAULT_BPE_CACHE_CAPACITY, DEFAULT_BPE_MAX_SEQ_LEN, PreTokenizeMode,
    bytes_to_unicode, loading_inner,
};
use base64::{Engine, engine::general_purpose::STANDARD};
use lattice_inference_core::InferenceError;
use std::collections::{HashMap, HashSet};

#[cfg(test)]
mod tests;

impl BpeTokenizer {
    /// **Unstable**: build a Qwen4 tokenizer from the text of `tiktoken.model` and
    /// caller-supplied (literal spelling, id, skip on decode) records.
    ///
    /// Supply the reserved slots as well as the named tokens. Use [`Self::encode_ordinary`]
    /// for message content and [`Self::special_token_id`] for protocol markers.
    ///
    /// # Errors
    ///
    /// Rejects malformed ranks, gaps, missing bytes and ambiguous added tokens.
    pub fn from_qwen4_tiktoken(
        ranks: &str,
        added: &[(String, u32, bool)],
    ) -> Result<Self, InferenceError> {
        let vocab = parse_ranks(ranks)?;
        let mut added_tokens = HashMap::new();
        let mut rendered_added = HashMap::new();
        let mut ids = HashSet::new();
        for (name, id, special) in added {
            if name.is_empty()
                || (*id as usize) < vocab.len()
                || !ids.insert(*id)
                || added_tokens.insert(name.clone(), *id).is_some()
            {
                return Err(InferenceError::Tokenizer(format!(
                    "invalid or duplicate Qwen4 added token at id {id}"
                )));
            }
            if !special {
                rendered_added.insert(*id, name.clone());
            }
        }
        let mut tokenizer = Self::from_vocab_with_ranks(
            vocab,
            None,
            BpeOptions {
                added_tokens,
                rendered_added,
                declared_added_ids: &[],
                cache_capacity: DEFAULT_BPE_CACHE_CAPACITY,
                max_seq_len: DEFAULT_BPE_MAX_SEQ_LEN,
                // tiktoken checks the entire split before considering adjacent pairs.
                ignore_merges: true,
            },
        )?;
        let inner = loading_inner(&mut tokenizer)?;
        inner.pre_tokenize_mode = PreTokenizeMode::Qwen35;
        inner.pad_id = inner
            .special_tokens
            .get("<|endoftext|>")
            .copied()
            .unwrap_or(0);
        inner.eos_id = inner.special_tokens.get("<|im_end|>").copied();
        inner.bos_id = None;
        inner.unk_id = None;
        Ok(tokenizer)
    }
}

fn parse_ranks(text: &str) -> Result<HashMap<String, u32>, InferenceError> {
    let count = text.lines().count();
    // Even the shortest line needs four base64 characters, a space and a digit.
    if count < 256 || count > text.len() / 6 || u32::try_from(count).is_err() {
        return Err(InferenceError::Tokenizer(
            "invalid tiktoken vocabulary size".into(),
        ));
    }
    let alphabet = bytes_to_unicode();
    let mut vocab = HashMap::new();
    vocab
        .try_reserve(count)
        .map_err(|e| InferenceError::Tokenizer(format!("tiktoken vocabulary: {e}")))?;
    let mut bytes = Vec::new();
    let mut singles = 0;
    for (i, line) in text.lines().enumerate() {
        let invalid = || InferenceError::Tokenizer(format!("invalid tiktoken row {}", i + 1));
        let (token, rank) = line.split_once(' ').ok_or_else(invalid)?;
        let id = rank.parse::<u32>().map_err(|_| invalid())?;
        // invert_vocab checks duplicate ids, so this bound also excludes every gap.
        if id as usize >= count || !rank.bytes().all(|b| b.is_ascii_digit()) || token.is_empty() {
            return Err(invalid());
        }
        bytes.clear();
        STANDARD
            .decode_vec(token, &mut bytes)
            .map_err(|_| invalid())?;
        let spelling: String = bytes.iter().map(|&b| alphabet[b as usize]).collect();
        if vocab.insert(spelling, id).is_some() {
            return Err(InferenceError::Tokenizer(format!(
                "duplicate tiktoken bytes on row {}",
                i + 1
            )));
        }
        if bytes.len() == 1 {
            singles += 1;
        }
    }
    if singles != 256 {
        return Err(InferenceError::Tokenizer(
            "tiktoken vocabulary lacks single bytes".into(),
        ));
    }
    Ok(vocab)
}
