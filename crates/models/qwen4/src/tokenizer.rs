//! The tokenizer of a published checkpoint.

use std::collections::BTreeMap;

use lattice_inference_core::InferenceError;
use lattice_tokenizer::common::TokenizerPolicyValue;
use lattice_tokenizer::{BpeTokenizer, Tokenizer};
use serde::Deserialize;

#[derive(Deserialize)]
struct TokenizerConfig {
    pretokenize_regex: String,
    added_tokens_decoder: BTreeMap<u32, AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    content: String,
    special: bool,
    lstrip: bool,
    rstrip: bool,
    single_word: bool,
    normalized: bool,
}

/// The tokenizer that the text of a checkpoint's `tiktoken.model` and `tokenizer_config.json`
/// describe, with an entry for every id below `vocab_size`.
///
/// An id after the base tokens that `tokenizer_config.json` does not name is reserved. It is
/// spelled `<|reserved_token_ID|>` and decodes to nothing.
///
/// # Errors
///
/// Returns [`InferenceError::Tokenizer`] when either text is malformed, when the two disagree
/// with each other or with `vocab_size`, or when they ask for a split of the text or a matching of
/// added tokens that this crate does not implement.
pub fn tokenizer(
    ranks: &str,
    config: &str,
    vocab_size: usize,
) -> Result<BpeTokenizer, InferenceError> {
    let refused = |reason: String| InferenceError::Tokenizer(reason);
    let config: TokenizerConfig = serde_json::from_str(config)
        .map_err(|error| refused(format!("tokenizer_config.json: {error}")))?;
    let mut named = config.added_tokens_decoder;
    if let Some(token) = named
        .values()
        .find(|token| token.lstrip || token.rstrip || token.single_word || token.normalized)
    {
        return Err(refused(format!(
            "{} is not matched by its exact spelling alone",
            token.content
        )));
    }

    let base = ranks.lines().count();
    if base > vocab_size {
        return Err(refused(format!(
            "tiktoken.model has {base} tokens and the model has {vocab_size}"
        )));
    }
    let mut added = Vec::with_capacity(vocab_size - base);
    for id in base..vocab_size {
        let id = u32::try_from(id).map_err(|_| refused(format!("{id} is not a token id")))?;
        added.push(match named.remove(&id) {
            Some(token) => (token.content, id, token.special),
            None => (format!("<|reserved_token_{id}|>"), id, true),
        });
    }
    if let Some((id, token)) = named.first_key_value() {
        return Err(refused(format!(
            "{} has id {id}, outside {base}..{vocab_size}",
            token.content
        )));
    }

    let tokenizer = BpeTokenizer::from_qwen4_tiktoken(ranks, &added)?;
    let split = TokenizerPolicyValue::String(format!("regex:{}", config.pretokenize_regex));
    let implemented = tokenizer
        .embedding_settings()
        .is_some_and(|settings| settings.contains(&("pretokenizer".to_owned(), split)));
    if !implemented {
        return Err(refused(format!(
            "pretokenize_regex {:?} is not implemented",
            config.pretokenize_regex
        )));
    }
    Ok(tokenizer)
}
