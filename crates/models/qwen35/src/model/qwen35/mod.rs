//! Qwen3.5-2B text generation model.
//!
//! Hybrid architecture: 18 GatedDeltaNet (linear attention) + 6 standard GQA layers.
//! Pattern: [linear, linear, linear, full] x 6 = 24 layers.
//!
//! Key features:
//! - Autoregressive text generation with temperature/top-k/top-p sampling
//! - Tied embeddings (lm_head = embed_tokens^T)
//! - Partial RoPE (25% of head_dim) on full-attention layers
//! - GatedDeltaNet recurrent state for linear layers, KV cache for full layers

mod cache;
mod debug;
mod embed;
mod eval;
pub(crate) mod f16_loading;
mod forward;
mod generation;
mod generation_setup;
mod loading;
mod model;
pub(crate) mod moe;
mod norm;
pub(crate) mod q8_conversion;
mod rerank;
mod sampling;
/// The shared stop-string matcher, moved to `lattice-arch` (ADR-103 Amendment 21); its
/// crate-local path stays for this crate's CPU and Metal decode loops.
pub(crate) mod stop_strings {
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub(crate) use lattice_arch::__internal::StopStringMatcher;
    pub(crate) use lattice_arch::__internal::earliest_stop_match;
}
mod weights;

pub use embed::HiddenPooling;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) use eval::{OPTION_PROMPT_LABEL, SCORING_PREFIX_LABEL, check_scoring_prompt};
pub use eval::{
    PACKED_SCORING_MAX_BYTES, PerplexityConfig, PerplexityReport, PrefillInput, ScoringPrefix,
    shared_scoring_prefix_len,
};
/// Re-exported for the Metal Q4 perplexity harness in
/// [`crate::forward::metal_qwen35`]; the CPU forward path consumes them
/// directly inside [`eval`].
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) use eval::{log_softmax_nll, run_strided_perplexity};

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) mod first_model_fixture;

/// Test-only tiny zero-weight model construction (ADR-080 C2), gated behind
/// the `test-utils` Cargo feature (for `crates/serve/src/bin/lattice/main.rs`'s
/// separate compilation unit) OR `cfg(test)` (for this crate's own library
/// tests, e.g. `generation.rs`'s `StopReason` tests) so it never ships in a
/// normal build.
#[cfg(any(test, feature = "test-utils"))]
pub mod test_support;

pub use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) use loading::WeightReader;
pub use loading::{WeightLoadReport, bf16_store_holds_as_bits};
#[doc(hidden)]
pub use model::Qwen35Checkpoint;
#[cfg(test)]
pub(crate) use model::cpu_rope_table;
pub use model::{Qwen35LoadOptions, Qwen35Model};
pub use weights::ModelWeights;

pub(crate) use cache::{ForwardScratch, KvCache, resize};
pub(crate) use lattice_tokenizer::__internal::decode_tokens;
// Re-exported so that quantized CPU generate helpers (cpu_q8, cpu_f16,
// neon_forward) can share the same typed grammar-not-set guard without
// duplicating the predicate or the error message (#397/#398).
pub(crate) use generation::check_grammar_not_set;
// Sibling guard for `logprobs` on the same unwired paths (#585).
pub(crate) use generation::check_logprobs_not_set;
// Sibling guards for `stop_strings` / `reasoning_budget` on the same unwired
// paths (ADR-080 C3, #783).
pub(crate) use generation::{check_reasoning_budget_not_set, check_stop_strings_not_set};
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) use generation_setup::prepare_generation_ids;
pub(crate) use generation_setup::{
    GenerationEntryContract, GenerationPlan, GenerationPreparation, prepare_generation,
};
// Shared empty-prompt preflight (#856): every CPU forward path (cpu_q8,
// cpu_f16, neon_forward) and every Metal generation entry point
// (forward::metal_qwen35) calls this instead of its own inline
// `if prompt_len == 0` copy, unifying the CPU/Metal empty-prompt contract.
pub(crate) use generation::check_prompt_not_empty;
// Raw-token Metal generation entry points and `family::Qwen35CpuDecoder::session`
// cannot rely on a tokenizer/model pairing to keep prompt ids inside the
// embedding table.
pub(crate) use generation::check_prompt_ids_in_vocab;
// Shared total-context admission bound (#922): every Metal generation entry
// point (forward::metal_qwen35) calls this after check_prompt_not_empty to
// mirror the CPU `generate`/`generate_streaming` total bound
// (prompt_len + decode budget <= max_context), instead of only bounding the
// prompt alone, and `family::Qwen35CpuDecoder` admits and opens sessions with
// it. The standalone CPU paths (cpu_f16, cpu_q8, neon_forward) enforce the
// same bound through `prepare_generation`; generation with a total cap uses
// `check_context_budget_with_total`.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) use generation::check_context_budget;
pub(crate) use generation::check_context_budget_with_total;

// The reasoning close token a reasoning budget needs: resolved per request by
// the Metal generation entry points and by `family::Qwen35CpuDecoder`.
pub(crate) use generation::resolve_reasoning_close_token;

// The close marker's text, read only by the Metal entry points and the Metal
// prefix cache, which look up its token ids themselves.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) use generation::REASONING_CLOSE_MARKER;

pub(crate) use norm::qwen35_rms_norm;
pub(crate) use sampling::sample_token;
pub(crate) use weights::{
    AttentionView, CommonLayerWeights, DenseFfnWeights, FeedForwardWeights,
    FullAttentionLayerWeights, MoeLayerWeights,
};

#[cfg(any(
    test,
    feature = "test-utils",
    all(target_os = "macos", feature = "metal-gpu")
))]
pub(crate) use weights::AttentionWeights;
#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
pub(crate) use weights::ModelMatrix;
#[cfg(test)]
pub(crate) use weights::{MoeRouter, RoutedExperts, SharedExpert};

#[cfg(test)]
pub use lattice_tokenizer::__internal::bytes_to_unicode;
// Needed by all generate paths (cpu_q8, cpu_f16, neon_forward)
// and by tests. `pub(crate)` keeps it out of the public API surface.
pub(crate) use generation::should_stop_token;
// Re-exported for `crate::decoder::qwen_cpu::QwenCpuSession` (ADR-090 row B), which
// reuses `generate()`'s exact three-branch prefill choreography and RNG-seed
// transform rather than re-deriving either — see that module's `prefill` and
// session-construction code for the call sites.
pub(crate) use generation::{force_serial_prefill, initial_rng_state, prefill_tokens};
// Same row: `QwenCpuSession`'s own escape-hatch test toggles this process-global flag,
// mirroring `generation.rs`'s own delegation-parity tests, and must serialize on the same
// lock those tests use.
#[cfg(test)]
pub(crate) use generation::{FORCE_SERIAL_PREFILL, SERIAL_PREFILL_TEST_LOCK};
// Public raw generation-lifecycle observer event, consumed by
// `--emit-phase-events` in `qwen35_generate.rs` via
// `Qwen35Model::generate_streaming_with_observer`.
pub use generation::RawGenEvent;

/// Exposed for consumers that need to drive a per-layer coverage check
/// over a Qwen3.5 checkpoint without going through the model loader —
/// e.g., the QuaRot offline converter (ADR-044 step 3c) iterating
/// rotation rules against an actual safetensors file. Originally
/// `#[cfg(test)]`-only; promoted in step 3b.
#[doc(inline)]
pub use lattice_arch::qwen35_tensors::{qwen_layer_tensor_prefix, qwen_required_tensor_names};
