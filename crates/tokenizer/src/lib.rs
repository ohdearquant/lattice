//! Tokenizer implementations and shared tokenizer types.
//!
//! The crate provides WordPiece, SentencePiece, Qwen-style byte-level BPE, and
//! Gemma BPE tokenizers behind the [`Tokenizer`] trait, together with model
//! directory auto-detection. [`prompt`] holds what the conversation formats of
//! model families share.
//!
//! The default `parallel` feature uses Rayon for sufficiently large WordPiece
//! batches. Disable default features to use serial batches without this crate's
//! normal Rayon dependency. Other consumers can enable the feature again.
//!
//! A `tokenizer.json` can declare its own regular expression, in the `Split` of
//! a BPE tokenizer or in the `Replace` of a SentencePiece normalizer. The crate
//! implements the ones that Qwen, GPT-style and E5 files use. A file with any
//! other expression there is refused at load unless the `declared-patterns`
//! feature is on, which adds the `regex` crate.
//!
//! WordPiece accepts `BertPreTokenizer`. Unigram accepts `Metaspace` alone or
//! after `WhitespaceSplit`. The supported Metaspace settings are `▁` (U+2581),
//! `prepend_scheme = "always"`, `add_prefix_space = true` and `split = true`.
//! Omitted settings use these defaults. Both loaders accept a missing or null
//! `pre_tokenizer`. They reject other steps, including `Split`, and incompatible
//! settings even with `declared-patterns` enabled.

mod base64;
pub mod bpe;
pub mod bpe_train;
mod category;
pub mod common;
mod detokenize;
pub mod gemma_bpe;
mod normalization;
mod piece_table;
pub mod prompt;
pub mod sentencepiece;
pub mod wordpiece;

pub use self::bpe::BpeTokenizer;
pub use self::bpe_train::{BpeTrainer, SpecialTokens, TrainError, check_byte_bpe_v1, train_bpe};
pub use self::common::{EmbeddingTokenCounts, load_tokenizer, tokenizer_from_json_str};
pub use self::gemma_bpe::{
    GEMMA4_AUDIO_FRAME_LENGTH_SAMPLES, GEMMA4_AUDIO_HOP_LENGTH_SAMPLES,
    GEMMA4_AUDIO_MAX_SOFT_TOKENS, GEMMA4_AUDIO_MS_PER_SOFT_TOKEN, GEMMA4_AUDIO_SAMPLING_RATE_HZ,
    GEMMA4_IMAGE_SOFT_TOKENS_PER_IMAGE, GemmaBpeTokenizer, audio_marker_expansion_tokens,
    audio_marker_expansion_tokens_from_samples, image_marker_expansion_tokens,
    total_audio_marker_expansion_tokens,
};
pub use self::sentencepiece::SentencePieceTokenizer;
pub use self::wordpiece::{DoubleArrayTrie, TokenizedInput, Tokenizer, WordPieceTokenizer};

/// Engine glue used by the `lattice-inference` facade.
///
/// Not part of the supported tokenizer API. The facade calls these free
/// functions by their full path; they are not re-exported by that facade.
#[doc(hidden)]
pub mod __internal {
    use std::sync::Arc;

    use crate::bpe::BpeTokenizer;
    pub use crate::detokenize::{IncrementalDetokenizer, bytes_to_unicode};
    use crate::gemma_bpe::GemmaBpeTokenizer;

    pub const DEFAULT_BPE_MAX_SEQ_LEN: usize = crate::bpe::DEFAULT_BPE_MAX_SEQ_LEN;

    #[inline]
    pub fn tokenize_fragments_with_inserted_ids(
        tokenizer: &BpeTokenizer,
        before: &str,
        inserted_ids: &[u32],
        after: &str,
    ) -> Vec<u32> {
        tokenizer.tokenize_fragments_with_inserted_ids(before, inserted_ids, after)
    }

    #[inline]
    pub fn encode_text_without_added_tokens(tokenizer: &BpeTokenizer, text: &str) -> Vec<u32> {
        tokenizer.encode_text_without_added_tokens(text)
    }

    #[inline]
    pub fn non_special_added_tokens(
        tokenizer: &BpeTokenizer,
        excluded: &[&str],
    ) -> Vec<(String, u32)> {
        tokenizer.non_special_added_tokens(excluded)
    }

    #[inline]
    pub fn encode_text_with_added_tokens(
        tokenizer: &BpeTokenizer,
        text: &str,
        tokens: &[(String, u32)],
    ) -> Vec<u32> {
        tokenizer.encode_text_with_added_tokens(text, tokens)
    }

    #[inline]
    pub fn encode_gemma_text_without_added_tokens(
        tokenizer: &GemmaBpeTokenizer,
        text: &str,
    ) -> Vec<u32> {
        tokenizer.encode_text_without_added_tokens(text)
    }

    #[inline]
    pub fn token_ids_for_content(tokenizer: &BpeTokenizer, content: &str) -> Vec<u32> {
        tokenizer.token_ids_for_content(content)
    }

    #[inline]
    pub fn newline_boundary_table(tokenizer: &BpeTokenizer) -> Arc<[bool]> {
        tokenizer.newline_boundary_table()
    }

    #[inline]
    pub fn max_token_byte_span(tokenizer: &BpeTokenizer) -> usize {
        tokenizer.max_token_byte_span()
    }

    /// Decode token IDs back to text using the BPE tokenizer's reverse lookup.
    #[inline]
    pub fn decode_tokens(tokenizer: &BpeTokenizer, ids: &[u32]) -> String {
        crate::detokenize::decode_tokens(tokenizer, ids)
    }

    #[inline]
    pub fn incremental_detokenizer_new() -> IncrementalDetokenizer {
        IncrementalDetokenizer::new()
    }

    #[inline]
    pub fn incremental_detokenizer_push(
        detokenizer: &mut IncrementalDetokenizer,
        tokenizer: &BpeTokenizer,
        id: u32,
    ) -> String {
        detokenizer.push(tokenizer, id)
    }

    #[inline]
    pub fn incremental_detokenizer_push_into(
        detokenizer: &mut IncrementalDetokenizer,
        tokenizer: &BpeTokenizer,
        id: u32,
        out: &mut String,
    ) {
        detokenizer.push_into(tokenizer, id, out);
    }

    #[inline]
    pub fn incremental_detokenizer_finish(detokenizer: &mut IncrementalDetokenizer) -> String {
        detokenizer.finish()
    }
}
