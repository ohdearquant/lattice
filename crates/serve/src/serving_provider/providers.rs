//! Registered serving providers.

pub mod bert;
#[cfg(test)]
mod embeddinggemma2;
pub(crate) mod framed_prompt;
pub mod gemma;
pub mod inkling2;
pub mod qwen;

use super::ServingProvider;

pub(super) static QWEN_PROVIDER: qwen::QwenProvider = qwen::QwenProvider;
pub(super) static GEMMA_PROVIDER: gemma::GemmaProvider = gemma::GemmaProvider;
pub(super) static INKLING2_PROVIDER: inkling2::Inkling2Provider = inkling2::Inkling2Provider;

pub(super) static PROVIDERS: [&dyn ServingProvider; 3] =
    [&QWEN_PROVIDER, &GEMMA_PROVIDER, &INKLING2_PROVIDER];
