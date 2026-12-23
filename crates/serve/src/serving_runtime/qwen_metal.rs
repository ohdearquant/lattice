//! Qwen Metal state and adapter residency confined to one serving worker.

use super::ServingRuntime;
use super::qwen_cpu::continues;
use crate::serve::lora::{
    AdapterControlError, AdapterControlResult, AdapterIndex, ResidencyLimits,
};
use crate::serve::lora_registry::ResidencyRegistry;
use crate::serve::metal_worker::{check_prompt_fits_window, render_text_prompt_within_window};
use crate::serve::route::{DriverEvidence, ServedRoute};
use crate::serving_provider::providers::qwen::vision::{
    JobRoute, VisionRequestBuild, VisionRuntime, build_vision_request, classify_job,
};
use crate::serving_runtime_contract::RuntimeInput;
use crate::serving_runtime_contract::{WorkerFailure, WorkerMetadata, cancelled_output};
use crate::serving_worker::{AdapterCommand, ScoreOutcome, ScoreRow};
use lattice_inference::InferenceError;
use lattice_inference::forward::metal_qwen35::MetalQwen35State;
use lattice_inference::generation::{GenerateConfig, GenerateOutput};
use lattice_inference::kv_cache::CrossTurnSlotId;
use lattice_inference::model::qwen35::shared_scoring_prefix_len;
use lattice_inference::tokenizer::bpe::BpeTokenizer;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, RwLock};

pub(crate) struct QwenMetalRuntime {
    state: MetalQwen35State,
    tokenizer: Arc<BpeTokenizer>,
    vision: VisionRuntime,
    registry: ResidencyRegistry,
    #[cfg(feature = "systemone-evidence")]
    pub(crate) recording: Option<crate::serve::systemone::evidence::Recording>,
    metadata: WorkerMetadata,
    /// Whether a text request with reasoning off renders an earlier assistant
    /// turn without reasoning with the empty block its generation prompt held.
    restore_empty_reasoning: bool,
}

fn vision_request_marker(stream: bool) -> String {
    ServedRoute::QWEN35_METAL.request_marker(stream, DriverEvidence::default())
}

fn text_request_marker(
    stream: bool,
    trace: lattice_inference::serving_support::TraceObservation,
) -> String {
    ServedRoute::QWEN35_METAL.request_marker(stream, DriverEvidence::from_trace(trace))
}

impl QwenMetalRuntime {
    pub(crate) fn new(
        state: MetalQwen35State,
        tokenizer: Arc<BpeTokenizer>,
        vision: VisionRuntime,
        metadata: WorkerMetadata,
        index: Arc<RwLock<AdapterIndex>>,
        limits: ResidencyLimits,
        restore_empty_reasoning: bool,
    ) -> Self {
        Self {
            state,
            tokenizer,
            vision,
            registry: ResidencyRegistry::new(index, limits),
            #[cfg(feature = "systemone-evidence")]
            recording: None,
            metadata,
            restore_empty_reasoning,
        }
    }
}

impl ServingRuntime for QwenMetalRuntime {
    fn execute(
        &mut self,
        input: RuntimeInput<'_>,
        cfg: &GenerateConfig,
        http_stream: bool,
        on_token: &mut dyn FnMut(&str, u32) -> bool,
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<GenerateOutput, WorkerFailure> {
        let RuntimeInput::ChatMessages {
            messages,
            lora,
            explicitly_thinking,
        } = input
        else {
            return Err(WorkerFailure::Failed(
                "prepared text is not supported by the Metal runtime".to_owned(),
            ));
        };
        let state = &mut self.state;
        let tokenizer = self.tokenizer.as_ref();
        let vision_runtime = &mut self.vision;
        let registry = &mut self.registry;
        let meta = &self.metadata;
        if let JobRoute::Vision {
            message_index: image_message_index,
        } = classify_job(messages)?
        {
            if should_cancel() {
                return Ok(cancelled_output());
            }
            let config = lattice_inference::serving_support::metal_engine_config(state);
            let (request, metal_dispatches, gemm_calls) = match build_vision_request(
                vision_runtime,
                &config,
                tokenizer,
                messages,
                image_message_index,
                cfg.enable_thinking,
                explicitly_thinking,
                should_cancel,
                |prompt_len| {
                    check_prompt_fits_window(
                        meta.context_window_policy,
                        meta.model_max_context,
                        prompt_len,
                        cfg,
                    )
                },
            )? {
                VisionRequestBuild::Ready {
                    request,
                    metal_dispatches,
                    gemm_calls,
                } => (request, metal_dispatches, gemm_calls),
                VisionRequestBuild::Cancelled => return Ok(cancelled_output()),
            };
            if should_cancel() {
                return Ok(cancelled_output());
            }
            eprintln!(
                "[metal-worker] route=vision dispatch=multimodal \
                 metal_gemm_dispatches={metal_dispatches} \
                 metal_gemm_calls={gemm_calls}"
            );
            registry
                .apply(lora, state)
                .map_err(WorkerFailure::Rejected)?;
            let output = state
                .generate_multimodal_vision_with_cancel(&request, tokenizer, cfg, should_cancel)
                .map_err(WorkerFailure::from)?;
            eprintln!("{}", vision_request_marker(http_stream));
            if !output.text.is_empty() {
                let _ = on_token(&output.text, 0);
            }
            return Ok(output);
        }

        // Render the ChatML prompt exactly once (#828/#832: the prior
        // `lattice_serve.rs` path rendered it a second time inside its own
        // window preflight); reused for both the window check and generation.
        let (_, prompt_ids) = render_text_prompt_within_window(
            tokenizer,
            messages,
            meta.context_window_policy,
            meta.model_max_context,
            cfg,
            explicitly_thinking,
            self.restore_empty_reasoning,
        )
        .map_err(WorkerFailure::Rejected)?;

        // Cache-aware + cancellation-aware call (#462/#744):
        // reuses the previous turn's shared token prefix
        // instead of a full re-prefill on every request, and
        // observes client disconnect before prefill,
        // immediately after prefill, and at the top of every
        // decode iteration. This worker thread owns one
        // `MetalQwen35State` for the whole process lifetime, so
        // `CrossTurnSlotId::DEFAULT` is the only slot that
        // exists; the planner re-verifies the retained prefix
        // against this request's prompt on every call and
        // falls back to `PrefixReuseMode::FullRefill` whenever
        // they diverge, so correctness never depends on
        // distinguishing clients.
        //
        // DEPLOYMENT ASSUMPTION, stated because it is currently
        // true only by the accident that no multi-tenant consumer
        // exists: this path assumes a single tenant, or clients
        // that mutually trust one another. Reuse-versus-refill is
        // externally visible as latency, so while no request can
        // read another's content, a client CAN observe that some
        // other request recently shared a prefix with its own.
        // A shared inference endpoint serving mutually distrusting
        // clients must key the slot per tenant via
        // `CrossTurnSlotId::new`, not inherit `DEFAULT`.
        if should_cancel() {
            return Ok(cancelled_output());
        }
        registry
            .apply(lora, state)
            .map_err(WorkerFailure::Rejected)?;
        let (cached, trace) =
            lattice_inference::serving_support::metal_generate_streaming_with_prefix_cache_ids_traced(
                state,
                CrossTurnSlotId::DEFAULT,
                prompt_ids,
                tokenizer,
                cfg,
                on_token,
                should_cancel,
            )
            .map_err(WorkerFailure::from)?;
        eprintln!(
            "[metal-worker] cross-turn cache: mode={:?} reused={} \
             prefetched={} prompt={}",
            cached.cache.mode,
            cached.cache.reused_tokens,
            cached.cache.prefetched_tokens,
            cached.cache.prompt_tokens,
        );
        eprintln!("{}", text_request_marker(http_stream, trace));
        Ok(cached.output)
    }

    fn control(
        &mut self,
        command: AdapterCommand,
    ) -> Result<AdapterControlResult, AdapterControlError> {
        match command {
            AdapterCommand::Load {
                name,
                path,
                layers,
                descriptor,
            } => {
                let id = self.registry.load(name, path, layers, *descriptor)?;
                self.registry.metadata(id).map(AdapterControlResult::Loaded)
            }
            AdapterCommand::Unload { id } => self
                .registry
                .unload(id, &mut self.state)
                .map(AdapterControlResult::Unloaded),
        }
    }

    fn vision_supported(&self) -> Arc<AtomicBool> {
        self.vision.shared_capability()
    }

    fn begin_option_rows(
        &mut self,
        rows: &[ScoreRow],
        hung_up: &mut dyn FnMut() -> bool,
    ) -> Option<Result<(), String>> {
        // A generation leaves its request's adapter mixture applied to the
        // shared state; the read-out is defined on the base model.
        if let Err(error) = self.registry.apply(&[], &mut self.state) {
            return Some(Err(format!("could not restore the base model: {error:?}")));
        }
        let pairs: Vec<(&[u32], &[u32])> = rows
            .iter()
            .map(|row| (row.ids.as_slice(), row.labels.as_slice()))
            .collect();
        let row_lens: Vec<usize> = rows.iter().map(|row| row.ids.len()).collect();
        let shared = kept_scoring_prefix_len(
            shared_scoring_prefix_len(&pairs),
            self.state.scoring_prefix_alignment(),
            &row_lens,
        );
        let Some(first) = rows.first().filter(|_| rows.len() > 1 && shared > 0) else {
            // No prefix of an earlier request outlives this one.
            self.state.clear_cross_turn_prefix_cache();
            return Some(Ok(()));
        };
        match self
            .state
            .prefill_scoring_prefix_with_cancel(&first.ids[..shared], hung_up)
        {
            Ok(true) => Some(Ok(())),
            Ok(false) => None,
            // A model the batched prefill does not run scores each row alone,
            // and no prefix of an earlier request outlives this one.
            Err(InferenceError::UnsupportedModel(_)) => {
                self.state.clear_cross_turn_prefix_cache();
                Some(Ok(()))
            }
            Err(error) => Some(Err(error.to_string())),
        }
    }

    fn score_option_rows(
        &mut self,
        rows: &[ScoreRow],
        hung_up: &mut dyn FnMut() -> bool,
    ) -> Option<ScoreOutcome> {
        if let Err(error) = self.registry.apply(&[], &mut self.state) {
            return Some(Err(format!("could not restore the base model: {error:?}")));
        }
        // A row that continues the prefix `begin_option_rows` kept is scored
        // after it; any other row resets the state and is prefilled whole.
        // Both the prefix prefill and that reset drop any retained cross-turn
        // prefix, so the next generation refills in full instead of reusing KV
        // rows that now hold a scoring prompt.
        let mut scored = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            let scores = if self
                .state
                .scoring_prefix_ids()
                .is_some_and(|prefix| continues(prefix, &row.ids))
            {
                self.state
                    .score_option_letters_after_scoring_prefix_with_cancel(
                        &row.ids,
                        &row.labels,
                        hung_up,
                    )
            } else {
                self.state
                    .score_option_letters_with_cancel(&row.ids, &row.labels, hung_up)
            };
            match scores {
                Ok(Some(scores)) => {
                    #[cfg(feature = "systemone-evidence")]
                    if let Some(recording) = &mut self.recording {
                        recording.row(index, &scores.logits);
                    }
                    scored.push(scores.logits);
                }
                Ok(None) => return None,
                Err(error) => return Some(Err(format!("row {index}: {error}"))),
            }
        }
        Some(Ok(scored))
    }
}

/// The length of the prefix kept for rows that share their first `shared` tokens: the
/// longest that is a multiple of `alignment` and that no row continues by exactly one
/// token. After such a prefix the state scores every row bit for bit as it scores the
/// whole row. On the batched prefill a prefix ending off the model's chunk grid, or a
/// one-token continuation, can change the scores by rounding; a model that steps every
/// token, one with MoE layers and an active adapter, scores the same either way.
///
/// The prefix is kept only when it spares the rows after the first at least
/// `MIN_SCORING_PREFIX_SAVING` prefill tokens in total; below that, the separate
/// prefix prefill and the state snapshot and restore it needs cost more than the
/// tokens it saves, and every row is prefilled whole.
fn kept_scoring_prefix_len(shared: usize, alignment: usize, row_lens: &[usize]) -> usize {
    let mut kept = shared - shared % alignment;
    while kept > 0 && row_lens.contains(&(kept + 1)) {
        kept -= alignment;
    }
    let saved = kept.saturating_mul(row_lens.len().saturating_sub(1));
    if saved < MIN_SCORING_PREFIX_SAVING {
        return 0;
    }
    kept
}

/// Measured on an Apple M4 with a 0.8B decider: a 32-token prefix shared by two
/// rows (32 tokens saved) made the request 2.8% slower than prefilling both rows
/// whole, while 64 or more saved tokens made it faster at every row count and
/// prefix length measured.
const MIN_SCORING_PREFIX_SAVING: usize = 64;

#[cfg(test)]
mod tests {
    use super::{kept_scoring_prefix_len, text_request_marker, vision_request_marker};

    #[test]
    fn the_kept_scoring_prefix_ends_on_the_grid_and_leaves_no_one_token_row() {
        assert_eq!(kept_scoring_prefix_len(70, 32, &[100, 90]), 64);
        assert_eq!(kept_scoring_prefix_len(64, 32, &[64, 80]), 64);
        assert_eq!(kept_scoring_prefix_len(70, 32, &[65, 90, 80]), 32);
        assert_eq!(kept_scoring_prefix_len(33, 32, &[33, 40, 50]), 0);
        assert_eq!(kept_scoring_prefix_len(31, 32, &[40, 50]), 0);
        assert_eq!(kept_scoring_prefix_len(0, 32, &[1, 2]), 0);
    }

    #[test]
    fn a_kept_prefix_that_saves_fewer_than_64_tokens_is_dropped() {
        assert_eq!(kept_scoring_prefix_len(40, 32, &[45, 50]), 0);
        assert_eq!(kept_scoring_prefix_len(70, 32, &[65, 90]), 0);
        assert_eq!(kept_scoring_prefix_len(40, 32, &[45, 50, 60]), 32);
        assert_eq!(kept_scoring_prefix_len(64, 32, &[70, 80]), 64);
        assert_eq!(kept_scoring_prefix_len(251, 32, &[260, 270]), 224);
        assert_eq!(kept_scoring_prefix_len(64, 32, &[70]), 0);
    }

    #[test]
    fn an_aligned_prefix_steps_back_for_a_one_token_middle_row() {
        let ids = [0; 90];
        let labels: &[u32] = &[1, 2];
        let lengths = [90, 65, 80];
        let rows = lengths.map(|n| (&ids[..n], labels));
        let shared = super::shared_scoring_prefix_len(&rows);
        assert_eq!(shared, 64);
        assert_eq!(kept_scoring_prefix_len(shared, 32, &lengths), 32);
    }

    #[test]
    fn text_requests_report_the_prefix_cache_driver_trace() {
        let trace = lattice_inference::serving_support::TraceObservation {
            opened: 3,
            consumed: 2,
        };
        assert_eq!(
            text_request_marker(true, trace),
            "[route] served family=qwen35 backend=metal mode=stream driver=shared opened=3 consumed=2"
        );
    }

    #[test]
    fn vision_requests_report_a_bypassed_route() {
        assert_eq!(
            vision_request_marker(true),
            "[route] served family=qwen35 backend=metal mode=stream driver=bypassed opened=0 consumed=0"
        );
        assert_eq!(
            vision_request_marker(false),
            "[route] served family=qwen35 backend=metal mode=nonstream driver=bypassed opened=0 consumed=0"
        );
        let source = include_str!("qwen_metal.rs");
        let vision_branch = source
            .split_once("if let JobRoute::Vision")
            .and_then(|(_, rest)| rest.split_once("// Render").map(|(branch, _)| branch))
            .expect("the runtime has a vision branch before text generation");
        assert!(
            vision_branch.contains("generate_multimodal_vision_with_cancel")
                && vision_branch.contains("vision_request_marker(http_stream)"),
            "the vision branch reports its own bypass marker"
        );
    }
}
