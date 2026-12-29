//! Prompts as lists of pieces, for the conversation formats of model families.
//!
//! Only a format itself writes a [`Piece::Control`]. Everything a message or a tool carries is a
//! [`Piece::Text`], so the spelling of a control token inside a message is encoded as the
//! characters it is made of.

pub mod json;

use lattice_inference_core::InferenceError;

use crate::bpe::BpeTokenizer;

/// One piece of a rendered conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    /// A token of the format, as the vocabulary spells it.
    Control(&'static str),
    /// Text that is encoded alone and matches no control token.
    Text(String),
}

/// The token ids of `pieces`.
///
/// # Errors
///
/// Returns an error when `tokenizer` has no id for a control token, or when it does not reproduce
/// a text piece byte for byte.
pub fn encode(pieces: &[Piece], tokenizer: &BpeTokenizer) -> Result<Vec<u32>, InferenceError> {
    let mut ids = Vec::new();
    for piece in pieces {
        match piece {
            Piece::Control(spelling) => {
                ids.push(tokenizer.special_token_id(spelling).ok_or_else(|| {
                    InferenceError::Tokenizer(format!("the vocabulary has no token {spelling}"))
                })?);
            }
            Piece::Text(text) => ids.extend(tokenizer.encode_ordinary(text)?),
        }
    }
    Ok(ids)
}

/// Whether Python's `str.strip()` removes `c`.
pub fn is_python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}
