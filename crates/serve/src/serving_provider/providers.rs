//! Registered serving providers.

pub mod bert;
pub(crate) mod embeddinggemma2;
pub(crate) mod framed_prompt;
pub mod gemma;
pub mod inkling2;
pub mod qwen;

use super::RegisteredProvider;

pub(super) static QWEN_PROVIDER: qwen::QwenProvider = qwen::QwenProvider;
pub(super) static GEMMA_PROVIDER: gemma::GemmaProvider = gemma::GemmaProvider;
pub(super) static INKLING2_PROVIDER: inkling2::Inkling2Provider = inkling2::Inkling2Provider;
pub(super) static BERT_PROVIDER: bert::BertProvider = bert::BertProvider;

pub(super) static EMBEDDINGGEMMA2_PROVIDER: embeddinggemma2::EmbeddingGemma2Provider =
    embeddinggemma2::EmbeddingGemma2Provider;

pub(super) static PROVIDERS: [&dyn RegisteredProvider; 5] = [
    &QWEN_PROVIDER,
    &GEMMA_PROVIDER,
    &INKLING2_PROVIDER,
    &BERT_PROVIDER,
    &EMBEDDINGGEMMA2_PROVIDER,
];
