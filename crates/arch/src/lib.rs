//! The model interface for Lattice inference (ADR-103 Amendment 21): the generation types every
//! decoder path shares ([`generation::GenerateConfig`], [`generation::GenerateOutput`],
//! [`generation::TokenLogprob`], [`generation::TopLogprob`], [`stop_reason::StopReason`]) and
//! [`sampling`]; and the decoder session contract with its shared generation driver
//! ([`decoder`], ADR-090), which a model family implements and runs; and the text encoder contract
//! ([`encoder`]), which a loaded embedding model implements and a consumer shares across threads;
//! and the family contract ([`family`]): static descriptors that name a family's loaders and a
//! consumer-owned registry that resolves them.
//!
//! Until each model family moves to its own crate, this crate also holds the model configurations:
//! the parsed and validated `config.json` of the Qwen3.5 hybrid models, Gemma 4, EmbeddingGemma 2
//! and BitNet b1.58, with the validation bounds those parsers enforce, the Qwen3 embedding model
//! configuration, and the Qwen3.5 checkpoint tensor names a configuration implies.
//!
//! `lattice-inference` re-exports the supported items at their original paths: the generation types
//! at `lattice_inference::{generation, sampling, stop_reason}` and its crate root, the
//! configurations at
//! `lattice_inference::model::{qwen35_config, gemma4_config, embeddinggemma2_config, bitnet_config}`,
//! `QwenConfig` at `lattice_inference::model::qwen::QwenConfig`, and the tensor-name functions
//! at `lattice_inference::model::qwen35`.

mod error {
    pub use lattice_inference_core::InferenceError;
}

pub mod bert_config;
pub mod bitnet_config;
mod decode_budget;
pub mod decoder;
/// Experimental DeepSeek V4 checkpoint metadata inspection; not inference support.
#[doc(hidden)]
pub mod deepseek_v4_inspection;
pub mod embedding_space;
pub mod embeddinggemma2_config;
pub mod encoder;
mod encoder_support;
pub mod family;
pub mod gemma4_config;
pub mod generation;
/// Inkling 2 looped-model configuration; no Inkling 2 inference path exists yet.
#[doc(hidden)]
pub mod inkling2_config;
pub mod multimodal;
pub mod qwen35_config;
pub mod qwen35_tensors;
pub mod qwen_config;
pub mod sampling;
pub mod stop_reason;
mod stop_strings;

/// Configuration and generation glue used by model families and the inference facade.
///
/// Not part of the supported API. The facade reaches these items by their full path and never
/// re-exports them publicly.
#[doc(hidden)]
pub mod __internal {
    use lattice_inference_core::InferenceError;

    /// Numeric validation shared by encoder adapters.
    pub mod encoder {
        pub use crate::encoder_support::{output_dimension, pair, usage};
    }

    pub use crate::decode_budget::decode_cap;
    pub use crate::generation::{
        DecodePolicy, StepOutcome, StopCheckOutcome, truncate_token_logprobs_to_retained_text,
    };
    pub use crate::sampling::{
        argmax_f32_first_wins, compute_step_logprobs, penalized_logit, sample_full_logits,
        temperature_degenerate, uniform_f32_from_u64, xorshift64_next,
    };
    pub use crate::stop_strings::{StopStringMatcher, earliest_stop_match};

    /// Apply both configured logit filters through the canonical generation engine.
    pub fn sample_configured_logits(
        logits: &[f32],
        cfg: &crate::generation::GenerateConfig,
        history: &[u32],
        rng_state: &mut u64,
    ) -> u32 {
        sample_full_logits(logits, cfg, history, rng_state, cfg.min_p, cfg.top_n_sigma)
    }

    /// Compact top-k candidates cannot recover the vocabulary's population variance.
    pub fn sigma_needs_full_logits(cfg: &crate::generation::GenerateConfig) -> bool {
        crate::sampling::top_n_sigma_active(cfg.top_n_sigma)
            && cfg.top_k != 1
            && !temperature_degenerate(cfg.temperature)
    }

    /// Shared generation seed mapping, including the nonzero clock fallback.
    pub fn initial_rng_state(seed: Option<u64>) -> u64 {
        match seed {
            Some(s) => {
                if s == 0 {
                    1
                } else {
                    s
                }
            }
            None => {
                use std::time::SystemTime;
                let t = SystemTime::now()
                    .duration_since(SystemTime::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0x12345678_9abcdef0);
                if t == 0 { 1 } else { t }
            }
        }
    }

    /// Shared prompt admission used before allocating per-request state.
    ///
    /// # Errors
    /// Returns `InferenceError::Inference` with the existing empty-prompt diagnostic.
    pub fn check_prompt_not_empty(prompt_len: usize) -> Result<(), InferenceError> {
        if prompt_len == 0 {
            return Err(InferenceError::Inference("empty prompt".into()));
        }
        Ok(())
    }

    /// Shared masked-logit admission with the existing strict comparison semantics.
    pub fn has_finite_logit(logits: &[f32]) -> bool {
        logits.iter().any(|&l| l > f32::NEG_INFINITY)
    }

    /// The speculative extension of the decoder session contract and its driver (ADR-090 D2,
    /// D6), which the facade's Qwen Metal routes implement and run.
    pub mod decoder {
        pub use crate::decoder::speculative::{
            SpeculativeResult, SpeculativeSession, SpeculativeTrace, VerifiedRound, run_speculative,
        };
    }

    /// Checked doubling of a config-derived dimension, with the Qwen config error on overflow.
    pub fn checked_double(value: usize, what: &str) -> Result<usize, InferenceError> {
        crate::qwen35_config::checked_double(value, what)
    }
}

#[cfg(test)]
mod generation_helpers_tests;
