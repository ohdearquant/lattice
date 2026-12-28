//! Qwen3.5 family compatibility exports.
//!
//! **Compatibility re-exports.** The items this module re-exports from `lattice-model-qwen35` keep
//! code written against the pre-split `lattice-inference` compiling. Those low-level re-exports are
//! not a stable API and will be removed at 1.0; import them from the owning crate directly.

#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::ChatRole;

#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::ChatMessage;

#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::ChatImage;

#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::format_chat_template;

#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::mtp_missing_weights_warning;

#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::MtpHiddenTap;

#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::MtpRoundOutcome;

#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::mtp_greedy_round;

#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::GdnStateTrafficScope;

#[cfg(feature = "gdn-state-counters")]
#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::GdnStateCopyKind;

#[cfg(feature = "gdn-state-counters")]
#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::GdnStateTrafficShape;

#[cfg(feature = "gdn-state-counters")]
#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::GdnStateTrafficBucket;

#[cfg(feature = "gdn-state-counters")]
#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::GdnStateTrafficReport;

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::{
    ChatCompletionOutput, HiddenReadbackPathProofSnapshot, LayerImportanceScore, LayerPruningPlan,
    LogitReadbackPathProofSnapshot, LoraLayerData, MetalQwen35State, MoeRoutingTraceRecord,
    PathProofSnapshot, arm_moe_routing_trace, blend_lora_layer_data, dump_moe_routing_trace_jsonl,
    take_moe_routing_trace,
};

#[cfg(all(
    target_os = "macos",
    feature = "metal-gpu",
    feature = "bench-internals"
))]
#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::bench_support;

#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::LoraLayerData;

#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::blend_lora_layer_data;

#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
#[doc(inline)]
pub use lattice_model_qwen35::forward::metal_qwen35::MetalQwen35State;

/// Bind the command's tokenizer to the same window used to allocate its Metal state.
/// Both `chat_metal` and `lattice serve` pass the returned limit to the loader.
#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
#[doc(hidden)]
pub fn metal_chat_tokenizer(
    tokenizer: crate::tokenizer::bpe::BpeTokenizer,
    config: &crate::model::qwen35_config::Qwen35Config,
    requested: Option<usize>,
    default_window: usize,
) -> crate::tokenizer::bpe::BpeTokenizer {
    let window = requested
        .unwrap_or(default_window)
        .min(config.max_position_embeddings);
    if window == tokenizer.max_seq_len() {
        tokenizer
    } else {
        tokenizer.with_max_seq_len(window)
    }
}

/// lattice#1630 (widening lattice#1584): no production Metal dispatch anywhere under
/// `crates/inference/src` may create a command buffer outside an autorelease pool.
///
/// `metal-rs`'s `new_command_buffer` returns a borrowed reference to an autoreleased,
/// unretained object, so a command buffer created with no enclosing pool survives until
/// the thread's outermost pool drains, which on the long-lived serving worker never
/// happens during a session. The measured cost on the Qwen3.5 decode funnel was 1.3-1.5
/// KB per step (lattice#1584).
///
/// lattice#1584's guard scanned this file's population alone, so the GEMM dispatch in
/// `metal_gemm.rs` and the Qwen3-Embedding forward in `metal.rs` were never swept: same
/// unpooled `new_command_buffer` call, different file. Rather than hand-listing those two
/// files as a second known-sites population (the exact gap that let them go unswept the
/// first time), this guard walks `crates/inference/src` itself and scans every file it
/// finds, so a future production module that dispatches Metal work is discovered
/// automatically. Every function in a discovered file's production region that creates a
/// command buffer must be a `*_dispatch` body reached through a pooling wrapper of the
/// same base name, or appear in `EXEMPT` with its reason.
#[cfg(test)]
mod metal_command_buffer_pool_tests;
#[cfg(test)]
mod public_scheduling_entry_point_tests;

#[cfg(all(
    target_os = "macos",
    feature = "metal-gpu",
    feature = "serving-support"
))]
pub(crate) use lattice_model_qwen35::forward::metal_qwen35::CachedGenerateOutput;

#[cfg(test)]
mod chat_window_tests {
    use super::metal_chat_tokenizer;
    use crate::model::qwen35_config::Qwen35Config;
    use crate::tokenizer::{bpe::BpeTokenizer, common::Tokenizer};

    fn tokenizer() -> BpeTokenizer {
        BpeTokenizer::from_vocab_and_merges(
            [("a".to_owned(), 0), ("b".to_owned(), 1)].into(),
            Vec::new(),
        )
        .unwrap()
    }

    #[test]
    fn metal_chat_omission_is_bounded_for_every_size() {
        for mut cfg in [
            Qwen35Config::qwen35_0_8b(),
            Qwen35Config::qwen35_2b(),
            Qwen35Config::qwen36_27b(),
        ] {
            let window = |cfg: &Qwen35Config, requested| {
                metal_chat_tokenizer(tokenizer(), cfg, requested, 4096).max_seq_len()
            };
            assert_eq!(window(&cfg, None), 4096);
            assert_eq!(window(&cfg, Some(1024)), 1024);
            assert_eq!(window(&cfg, Some(16_384)), 16_384);
            cfg.max_position_embeddings = 3072;
            assert_eq!(window(&cfg, None), 3072);
            assert_eq!(window(&cfg, Some(usize::MAX)), 3072);
        }
    }

    #[test]
    fn metal_chat_explicit_window_preserves_the_ten_thousandth_id() {
        let cfg = Qwen35Config::qwen35_0_8b();
        let text = "a".repeat(9999) + "b";
        let base = tokenizer();
        let limited = metal_chat_tokenizer(base.clone(), &cfg, None, 4096).tokenize(&text);
        assert_eq!(
            (limited.real_length, limited.pre_truncation_len),
            (4096, 10_000)
        );
        let wide = metal_chat_tokenizer(base, &cfg, Some(16_384), 4096).tokenize(&text);
        assert_eq!(
            (wide.real_length, wide.pre_truncation_len),
            (10_000, 10_000)
        );
        assert_eq!(wide.input_ids[9999], 1);
    }
}
