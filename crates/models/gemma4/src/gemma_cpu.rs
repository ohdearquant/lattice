//! `GemmaCpuSession`: the Gemma 4 E2B text CPU concrete [`lattice_arch::decoder::DecoderSession`]
//! (ADR-090 row R04), the Gemma sibling of `QwenCpuSession`.
//!
//! Wraps `Gemma4Model`'s bounded prompt prefill and per-token `forward_step`
//! behind the object-safe session boundary D1 introduces. Short or invalid-ID
//! prompts retain sequential prefill; eligible prompts commit complete chunks.
//!
//! **Owned state**: a fresh [`Gemma4KvCache`] and [`Gemma4Scratch`] per request
//! (mirroring what [`Gemma4Model::generate_greedy_with_probe`] itself allocates
//! per call), plus `prompt_ids` and an explicit `position` counter. Gemma's
//! cache has no crate-visible aggregate position: `Gemma4KvCache`'s per-layer
//! `seq_len` is donor/slot-resolved and a sliding layer's slot evicts at
//! `sliding_window` capacity, so it cannot serve as the RoPE/`forward_step`
//! position the way Qwen's flat `KvCache::seq_len` does. This session tracks
//! `position` itself, exactly as `Gemma4Model::generate_greedy`/
//! `generate_greedy_with_probe` already do in their own local loops.
//!
//! **Prediction ledger**: one per session, same rationale as `QwenCpuSession`.
//!
//! **RNG / sampling**: reuses [`lattice_arch::__internal::sample_configured_logits`] with the
//! configured min-p and top-n-sigma filtering, plus
//! [`lattice_arch::__internal::initial_rng_state`] -- neither reads anything Qwen-specific: both
//! take `&GenerateConfig`, raw logit/id slices, or a bare RNG state.
//!
//! **Capabilities**: all four `false`. This row implements full
//! sampling-policy selection (temperature/top-k/top-p/min-p/top-n-sigma/seed) but no
//! grammar masking, no per-token logprobs, no `stop_strings`, and no
//! reasoning-budget forcing. `metadata` below is a real, working
//! implementation (reused from `QwenCpuSession::metadata`'s exact approach)
//! rather than a stub, but is unreachable through `decoder::driver::run` today
//! because that driver's `check_capabilities` refuses any `gen_cfg.logprobs`
//! request before `select`/`metadata` are ever called on a session declaring
//! `logprobs: false`. A later row can flip these to `true` once each control
//! is actually wired and tested end to end.

use crate::gemma4_cache::Gemma4KvCache;
use crate::gemma4_model::{Gemma4Model, Gemma4Scratch};
use lattice_arch::__internal::compute_step_logprobs;
use lattice_arch::__internal::has_finite_logit;
use lattice_arch::__internal::{initial_rng_state, sample_configured_logits};
use lattice_arch::decoder::{
    AcceptedToken, Cancellation, DecoderSession, ExecutionCapabilities, FinishDisposition,
    MetadataRequest, PredictionError, PredictionId, PredictionLedger, SelectOutcome,
    SelectionCandidate, SelectionRequest, StepStamp, TokenMetadata,
};
use lattice_inference_core::InferenceError;

/// `ExecutionCapabilities` for the Gemma 4 E2B text CPU session (ADR-090 row
/// R04): all `false`. Grammar masking, per-token logprobs, `stop_strings`, and
/// reasoning-budget forcing are not implemented against this session; a
/// `gen_cfg` requesting any of them is refused by `decoder::driver::run`'s
/// `check_capabilities` before this session's `prefill` is ever called
/// (proven end to end in `model::gemma4_model`'s test module, one test per
/// capability, through the crate's public `Gemma4Model::generate` entry
/// point).
const CAPABILITIES: ExecutionCapabilities = ExecutionCapabilities::none();

/// Gemma 4 E2B text CPU concrete [`DecoderSession`]. See the module doc
/// comment for what it owns and why.
pub(crate) struct GemmaCpuSession<'model> {
    model: &'model Gemma4Model,
    cache: Gemma4KvCache,
    scratch: Gemma4Scratch,
    prompt_ids: Vec<u32>,
    position: usize,
    rng_state: u64,
    temperature: f32,
    ledger: PredictionLedger,
}

impl<'model> GemmaCpuSession<'model> {
    /// Allocates a fresh [`Gemma4KvCache`] sized to `max_seq_len` (the
    /// caller's own prompt-plus-decode-budget bound -- see
    /// `Gemma4Model::generate_via_driver`'s admission check) and a fresh
    /// [`Gemma4Scratch`], mirroring what
    /// `Gemma4Model::generate_greedy_with_probe` allocates per call.
    /// `temperature` and `seed` are captured for the same reason
    /// `QwenCpuSession::new` captures them (see that constructor's own doc
    /// comment): neither `select`'s reused sampling call nor `metadata`'s
    /// reused scoring call can read them from a later
    /// `SelectionRequest`/`MetadataRequest`.
    ///
    /// # Errors
    /// Propagates [`Gemma4KvCache::new`]'s structural admission errors
    /// (zero-sized dimension, a shared layer with no same-type donor, or a
    /// capacity/kv_dim product overflow).
    pub(crate) fn new(
        model: &'model Gemma4Model,
        prompt_ids: Vec<u32>,
        temperature: f32,
        seed: Option<u64>,
        max_seq_len: usize,
    ) -> Result<Self, InferenceError> {
        let cache = model.new_cache(max_seq_len)?;
        let scratch = Gemma4Scratch::new(&model.config);
        Ok(Self {
            model,
            cache,
            scratch,
            prompt_ids,
            position: 0,
            rng_state: initial_rng_state(seed),
            temperature,
            ledger: PredictionLedger::new()?,
        })
    }
}

impl<'model> DecoderSession for GemmaCpuSession<'model> {
    fn capabilities(&self) -> &ExecutionCapabilities {
        &CAPABILITIES
    }

    /// Prefill over `self.prompt_ids` through `Gemma4Model::prefill_prompt`:
    /// a prompt of at least its chunk size whose ids are all in the vocabulary
    /// runs in bounded chunks, any other prompt one token at a time through
    /// `Gemma4Model::forward_step_impl`. Either way the vocabulary projection
    /// runs only for the last prompt token, so `self.scratch.logits` is
    /// untouched until then, and `self.position` advances only past complete
    /// tokens or chunks. Does not sample: the last position's logits are left
    /// in `self.scratch.logits` for the first `select` to read, exactly like
    /// `Gemma4Model::generate_greedy`'s own prefill. `prediction: None` in the
    /// returned `StepStamp` reflects that nothing has been opened in the
    /// ledger yet.
    fn prefill(&mut self, cancel: &dyn Cancellation) -> Result<StepStamp, InferenceError> {
        self.model.prefill_prompt(
            &self.prompt_ids,
            &mut self.position,
            &mut self.cache,
            &mut self.scratch,
            cancel,
        )?;

        Ok(StepStamp::new(self.position, None))
    }

    fn prefill_interruptible(
        &mut self,
        cancel: &dyn Cancellation,
    ) -> Result<Option<StepStamp>, InferenceError> {
        let interrupted = std::cell::Cell::new(false);
        let observe_cancel = || {
            let cancelled = cancel.is_cancelled();
            interrupted.set(interrupted.get() || cancelled);
            cancelled
        };
        match self.prefill(&observe_cancel) {
            Ok(stamp) => Ok(Some(stamp)),
            Err(_) if interrupted.get() => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Consumes `accepted.prediction` (rejecting a stale/foreign/already-consumed
    /// id through `PredictionLedger::consume`), then runs one `forward_step` at
    /// `self.position`, advancing it by one and leaving the new position's
    /// logits in `self.scratch.logits` for the next `select`. Consumption
    /// happens before the forward pass so a stale id never advances session
    /// state.
    fn decode(
        &mut self,
        accepted: &AcceptedToken,
        cancel: &dyn Cancellation,
    ) -> Result<StepStamp, InferenceError> {
        if cancel.is_cancelled() {
            return Err(InferenceError::Inference("cancelled before decode".into()));
        }
        self.ledger.consume(accepted.prediction)?;

        self.model.forward_step(
            accepted.final_id,
            self.position,
            &mut self.cache,
            &mut self.scratch,
            &[],
        )?;
        self.position += 1;

        Ok(StepStamp::new(self.position, None))
    }

    /// Masks the logits `prefill`/`decode` most recently left in
    /// `self.scratch` through `request.grammar_mask` (always `None` in
    /// practice: `CAPABILITIES.grammar` is `false`, so
    /// `decoder::driver::run` refuses any request with `gen_cfg.grammar` set
    /// before this method is ever called -- kept as a real, working branch
    /// rather than an `unreachable!()` so a future row that flips the
    /// capability does not have to rewrite this method), then samples via
    /// [`sample_configured_logits`] (the crate's existing sampling path:
    /// temperature/top-k/top-p/min-p/top-n-sigma/repetition-penalty/seed, all read from
    /// `request.config`/`self.rng_state`), and opens a new ledger prediction
    /// for the sampled candidate. Mirrors `QwenCpuSession::select` exactly.
    fn select(&mut self, request: &SelectionRequest<'_>) -> Result<SelectOutcome, InferenceError> {
        let vocab_size = self.model.config.vocab_size;

        if let Some(mask) = request.grammar_mask {
            mask(&mut self.scratch.logits[..vocab_size])?;
            if !has_finite_logit(&self.scratch.logits[..vocab_size]) {
                return Ok(SelectOutcome::GrammarExhausted);
            }
        }

        let candidate_id = sample_configured_logits(
            &self.scratch.logits[..vocab_size],
            request.config,
            request.history,
            &mut self.rng_state,
        );
        let prediction = self.ledger.open()?;

        Ok(SelectOutcome::Candidate(SelectionCandidate::new(
            candidate_id,
            prediction,
        )))
    }

    /// Scores `final_token` against the prediction's logits via
    /// `lattice_arch::__internal::compute_step_logprobs`, exactly as
    /// `QwenCpuSession::metadata` does. Real and working (see this module's
    /// doc comment on why it is not a stub), though unreachable through the
    /// driver today since `CAPABILITIES.logprobs` is `false`.
    fn metadata(
        &mut self,
        prediction: PredictionId,
        final_token: u32,
        request: &MetadataRequest,
    ) -> Result<TokenMetadata, InferenceError> {
        let Some(top_n) = request.top_logprobs else {
            return Err(InferenceError::InvalidInput(
                "metadata capture is disabled in this request".into(),
            ));
        };
        if !self.ledger.is_live(prediction) {
            return Err(PredictionError::Stale.into());
        }

        let vocab_size = self.model.config.vocab_size;
        let (final_logprob, top) = compute_step_logprobs(
            &self.scratch.logits[..vocab_size],
            final_token,
            self.temperature,
            top_n,
        );

        Ok(TokenMetadata::new(
            prediction,
            final_token,
            final_logprob,
            top,
        ))
    }

    fn finish(&mut self, _disposition: FinishDisposition) -> Result<(), InferenceError> {
        self.ledger.invalidate();
        Ok(())
    }
}

#[cfg(all(test, feature = "f16"))]
#[path = "gemma_cpu_bench.rs"]
mod prefill_bench;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemma4_model::{tiny_nonzero_model, tiny_zero_model};
    use lattice_arch::generation::GenerateConfig;

    fn cancel_false() -> impl Fn() -> bool {
        || false
    }

    fn cancel_true() -> impl Fn() -> bool {
        || true
    }

    #[test]
    fn top_n_sigma_reaches_session_selection() {
        let model = tiny_zero_model();
        let prompt = [2, 3];
        let mut config = GenerateConfig::default();
        config.seed = Some(0x1234_5678_9abc_def0);
        config.temperature = 1.0;
        config.top_k = 2;
        config.top_p = 1.0;
        for (sigma, expected) in [(0.0, 1), (0.1, 0)] {
            config.top_n_sigma = sigma;
            let mut session =
                GemmaCpuSession::new(&model, prompt.to_vec(), config.temperature, config.seed, 16)
                    .unwrap();
            session.prefill(&cancel_false()).unwrap();
            session.scratch.logits[..2].copy_from_slice(&[2., 1.]);
            let outcome = session
                .select(&SelectionRequest::new(&config, &prompt))
                .unwrap();
            let SelectOutcome::Candidate(choice) = outcome else {
                panic!("expected a candidate")
            };
            assert_eq!(choice.candidate_id, expected);
        }
    }

    #[test]
    fn finish_invalidates_the_prediction_for_every_disposition() {
        let model = tiny_zero_model();
        let prompt_ids = vec![2, 3];
        let config = {
            let mut config = GenerateConfig::default();
            config.temperature = 0.0;
            config.max_new_tokens = 2;
            config
        };
        for disposition in [FinishDisposition::Reusable, FinishDisposition::Poisoned] {
            let mut session = GemmaCpuSession::new(&model, prompt_ids.clone(), 0.0, Some(7), 16)
                .expect("session");
            session.prefill(&cancel_false()).expect("prefill");
            let outcome = session
                .select(&SelectionRequest::new(&config, &prompt_ids))
                .expect("selection");
            let SelectOutcome::Candidate(candidate) = outcome else {
                panic!("unconstrained selection must yield a candidate")
            };
            assert!(session.ledger.is_live(candidate.prediction));
            session.finish(disposition).expect("finish");
            assert!(
                !session.ledger.is_live(candidate.prediction),
                "{disposition:?}"
            );
        }
    }

    // -----------------------------------------------------------------
    // Declared capabilities are honestly all false (this row implements
    // full sampling-policy selection but no grammar/logprobs/stop_strings/
    // reasoning_budget). The refusal mechanism itself is
    // `decoder::driver::run`'s generic `check_capabilities`, proven once for
    // any session in `driver`'s own test module; `model::gemma4_model`'s test
    // module exercises the refusal end to end for this session specifically,
    // through the public `Gemma4Model::generate` entry point.
    //
    // A whole-struct `assert_eq!` against an explicit expected literal, not
    // four `assert!(!CAPABILITIES.field)` calls: `CAPABILITIES` is a `const`,
    // so each individual field read is constant-folded at compile time and
    // clippy's `assertions_on_constants` flags `assert!(!CONST.field)` as
    // asserting a value already known at compile time ("this assertion has a
    // constant value"). `ExecutionCapabilities` derives `PartialEq` + `Debug`
    // (`decoder.rs`), so an `assert_eq!` on the whole struct is available and
    // is not a boolean-literal condition to that lint -- and it keeps this
    // test's original intent (all four fields pinned to `false` explicitly,
    // independent of whatever `ExecutionCapabilities::default()` happens to
    // mean) rather than weakening it to a `Default` comparison.
    // -----------------------------------------------------------------
    #[test]
    fn declared_capabilities_are_honestly_all_false() {
        assert_eq!(CAPABILITIES, ExecutionCapabilities::none());
    }

    // -----------------------------------------------------------------
    // Acceptance: one full step, prefill -> select -> metadata -> decode,
    // over a tiny zero-weight synthetic Gemma 4 model (1 layer, non-shared
    // global attention -- see `tiny_zero_model`'s doc comment). All-zero
    // weights make every logit exactly zero (a deterministic uniform
    // distribution), the same trick `QwenCpuSession`'s own tiny-model test
    // relies on.
    // -----------------------------------------------------------------
    #[test]
    fn full_step_lifecycle_over_tiny_zero_model() {
        let model = tiny_zero_model();
        let prompt_ids = vec![2u32, 3u32];
        let vocab_size = model.config.vocab_size;

        let mut session = GemmaCpuSession::new(&model, prompt_ids.clone(), 0.0, Some(7), 16)
            .expect("session construction over the tiny model must succeed");

        let cancel = cancel_false();
        let stamp = session
            .prefill(&cancel)
            .expect("prefill over the tiny zero-weight model must succeed");
        assert_eq!(stamp.evaluated_len, prompt_ids.len());
        assert_eq!(
            stamp.prediction, None,
            "prefill must not open a prediction; select does"
        );

        let history = prompt_ids.clone();
        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.temperature = 0.0;
            config.repetition_penalty = 1.0;
            config
        };
        let request = SelectionRequest::new(&gen_cfg, &history);
        let candidate = match session
            .select(&request)
            .expect("select over freshly prefilled logits must succeed")
        {
            SelectOutcome::Candidate(c) => c,
            SelectOutcome::GrammarExhausted => panic!("no grammar set on this session"),
            _ => unreachable!("a select outcome this test does not model"),
        };
        // All-zero weights -> every logit is exactly 0.0 -> greedy sampling
        // (temperature 0.0) picks the first (lowest-id) token deterministically.
        assert_eq!(candidate.candidate_id, 0);
        assert!(session.ledger.is_live(candidate.prediction));

        // A disabled request is refused and leaves the prediction live.
        let disabled = session.metadata(
            candidate.prediction,
            candidate.candidate_id,
            &MetadataRequest::disabled(),
        );
        assert!(
            matches!(&disabled, Err(InferenceError::InvalidInput(message)) if message.contains("disabled")),
            "{disabled:?}"
        );
        assert!(session.ledger.is_live(candidate.prediction));

        let meta_request = MetadataRequest::with_top_logprobs(2);
        let metadata = session
            .metadata(candidate.prediction, candidate.candidate_id, &meta_request)
            .expect("metadata over a live prediction must succeed");
        assert_eq!(metadata.final_token_id, candidate.candidate_id);
        assert_eq!(metadata.prediction, candidate.prediction);
        // All-zero logits -> uniform distribution over `vocab_size` -> every
        // token's reporting log-probability is exactly -ln(vocab_size).
        let expected_logprob = -(vocab_size as f32).ln();
        assert!(
            (metadata.final_logprob - expected_logprob).abs() < 1e-4,
            "final_logprob={} expected={}",
            metadata.final_logprob,
            expected_logprob
        );
        // metadata does not consume: still live after scoring.
        assert!(session.ledger.is_live(candidate.prediction));

        let accepted = AcceptedToken::new(metadata.final_token_id, candidate.prediction);
        let stamp2 = session
            .decode(&accepted, &cancel)
            .expect("decode of the freshly opened prediction must succeed");
        assert_eq!(stamp2.evaluated_len, prompt_ids.len() + 1);
        assert_eq!(stamp2.prediction, None);
        assert!(!session.ledger.is_live(candidate.prediction));

        session
            .finish(FinishDisposition::Reusable)
            .expect("finish(Reusable) must always succeed");
    }

    // -----------------------------------------------------------------
    // Cancellation before prefill: no forward pass runs, `self.position`
    // stays at its constructed value (0).
    // -----------------------------------------------------------------
    #[test]
    fn cancelled_before_prefill_returns_error_and_advances_nothing() {
        let model = tiny_zero_model();
        let mut session = GemmaCpuSession::new(&model, vec![2, 3], 0.0, Some(7), 16)
            .expect("session construction must succeed");

        let result = session.prefill(&cancel_true());
        assert!(result.is_err(), "a cancelled prefill must not succeed");
        assert_eq!(
            session.position, 0,
            "a cancelled prefill must not advance position or run forward_step"
        );
    }

    #[test]
    fn prefill_checks_cancellation_before_each_gemma_forward() {
        let model = tiny_zero_model();
        let prompt_ids = vec![2, 3, 4, 5, 6];
        for completed in 0..prompt_ids.len() {
            let mut session =
                GemmaCpuSession::new(&model, prompt_ids.clone(), 0.0, Some(7), 16).unwrap();
            session.scratch.logits.fill(1234.0);
            let polls = std::cell::Cell::new(0);
            let cancel = || {
                let poll = polls.get();
                polls.set(poll + 1);
                poll > completed
            };

            let error = session.prefill(&cancel).unwrap_err();
            assert!(error.to_string().contains("cancelled during prefill"));
            assert_eq!(session.position, completed);
            assert_eq!(session.cache.seq_len(0).unwrap(), completed);
            assert_eq!(polls.get(), completed + 2);
            assert!(session.scratch.logits.iter().all(|&value| value == 1234.0));
        }
    }

    #[test]
    fn mid_prefill_cancellation_does_not_evaluate_an_invalid_tail() {
        let model = tiny_zero_model();
        let mut session = GemmaCpuSession::new(
            &model,
            vec![2, 3, model.config.vocab_size as u32],
            0.0,
            Some(7),
            16,
        )
        .unwrap();
        let polls = std::cell::Cell::new(0);
        let cancel = || {
            let poll = polls.get();
            polls.set(poll + 1);
            poll > 2
        };

        let error = session.prefill(&cancel).unwrap_err();
        assert!(error.to_string().contains("cancelled during prefill"));
        assert_eq!(session.position, 2);
        assert_eq!(session.cache.seq_len(0).unwrap(), 2);
    }

    #[test]
    fn uncancelled_prefill_matches_raw_gemma_steps() {
        let model = tiny_nonzero_model();
        for prompt_ids in [vec![2], vec![2, 3, 4], vec![2, 3, 4, 5, 6, 7, 8, 9]] {
            let mut session =
                GemmaCpuSession::new(&model, prompt_ids.clone(), 0.0, Some(7), 16).unwrap();
            let stamp = session.prefill(&cancel_false()).unwrap();
            let mut cache = model.new_cache(16).unwrap();
            let mut scratch = Gemma4Scratch::new(&model.config);
            for (position, &token_id) in prompt_ids.iter().enumerate() {
                model
                    .forward_step(token_id, position, &mut cache, &mut scratch, &[])
                    .unwrap();
            }

            assert_eq!(stamp.evaluated_len, prompt_ids.len());
            assert_eq!(stamp.prediction, None);
            assert_eq!(session.position, prompt_ids.len());
            assert_eq!(session.cache.seq_len(0).unwrap(), cache.seq_len(0).unwrap());
            assert_eq!(session.cache.k_view(0).unwrap(), cache.k_view(0).unwrap());
            assert_eq!(session.cache.v_view(0).unwrap(), cache.v_view(0).unwrap());
            assert!(session.scratch.logits.iter().all(|value| value.is_finite()));
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert!(scratch.logits.iter().any(|&value| value != 0.0));
            assert_eq!(bits(&session.scratch.logits), bits(&scratch.logits));
        }
    }

    #[test]
    fn prefill_preserves_invalid_token_position_without_projecting_prefix() {
        let model = tiny_nonzero_model();
        for invalid_at in 0..3 {
            let mut prompt = vec![2, 3, 4];
            prompt[invalid_at] = model.config.vocab_size as u32;
            let mut session = GemmaCpuSession::new(&model, prompt, 0.0, Some(7), 16).unwrap();
            session.scratch.logits.fill(1234.0);
            let error = session.prefill(&cancel_false()).unwrap_err();
            assert!(matches!(error, InferenceError::InvalidInput(_)));
            assert_eq!(session.position, invalid_at);
            assert_eq!(session.cache.seq_len(0).unwrap(), invalid_at);
            assert!(session.scratch.logits.iter().all(|&value| value == 1234.0));
        }
    }

    #[test]
    fn interruptible_prefill_preserves_forward_errors() {
        let model = tiny_zero_model();
        let prompt_ids = vec![model.config.vocab_size as u32];
        let mut raw = GemmaCpuSession::new(&model, prompt_ids.clone(), 0.0, Some(7), 16).unwrap();
        let mut wrapped = GemmaCpuSession::new(&model, prompt_ids, 0.0, Some(7), 16).unwrap();
        let expected = raw.prefill(&cancel_false()).unwrap_err();
        let actual = wrapped.prefill_interruptible(&cancel_false()).unwrap_err();
        assert_eq!(actual.to_string(), expected.to_string());
        assert_eq!(wrapped.position, 0);
        assert_eq!(wrapped.cache.seq_len(0).unwrap(), 0);
    }

    // -----------------------------------------------------------------
    // Ledger lifecycle mutation target, mid-decode cancellation: a cancelled
    // decode must consume nothing, and finish(Poisoned) must invalidate a
    // still-live prediction. Mirrors `QwenCpuSession`'s equivalent test with
    // the same before/after control.
    // -----------------------------------------------------------------
    #[test]
    fn cancelled_decode_consumes_nothing_and_finish_poisoned_invalidates() {
        let model = tiny_zero_model();
        let prompt_ids = vec![2u32, 3u32];
        let mut session = GemmaCpuSession::new(&model, prompt_ids.clone(), 0.0, Some(7), 16)
            .expect("session construction must succeed");
        session
            .prefill(&cancel_false())
            .expect("prefill must succeed");

        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.temperature = 0.0;
            config.repetition_penalty = 1.0;
            config
        };
        let request = SelectionRequest::new(&gen_cfg, &prompt_ids);
        let candidate = match session.select(&request).expect("select must succeed") {
            SelectOutcome::Candidate(c) => c,
            SelectOutcome::GrammarExhausted => panic!("no grammar set on this session"),
            _ => unreachable!("a select outcome this test does not model"),
        };
        assert!(session.ledger.is_live(candidate.prediction)); // control: live before

        let accepted = AcceptedToken::new(candidate.candidate_id, candidate.prediction);
        let cancelled = session.decode(&accepted, &cancel_true());
        assert!(cancelled.is_err(), "a cancelled decode must not succeed");
        assert!(
            session.ledger.is_live(candidate.prediction),
            "a cancelled decode must not consume the live prediction"
        );

        session
            .finish(FinishDisposition::Poisoned)
            .expect("finish must always return Ok");
        assert!(
            !session.ledger.is_live(candidate.prediction),
            "finish(Poisoned) must invalidate whatever prediction was live"
        );
    }

    mod batch_prefill_controls {
        use super::*;
        use std::cell::Cell;

        fn prompt(len: usize) -> Vec<u32> {
            (0..len).map(|i| 2 + (i % 13) as u32).collect()
        }

        fn close(actual: &[f32], expected: &[f32]) {
            assert_eq!(actual.len(), expected.len());
            for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                assert!(a.is_finite() && b.is_finite(), "nonfinite at {index}");
                assert!(
                    (a - b).abs() <= 5e-5 + 5e-5 * a.abs().max(b.abs()),
                    "value {index}: {a} != {b}"
                );
            }
        }

        #[test]
        fn long_session_matches_scalar_prefill_and_two_selections() {
            let model = tiny_nonzero_model();
            let config = {
                let mut config = GenerateConfig::default();
                config.temperature = 0.0;
                config.repetition_penalty = 1.0;
                config
            };
            for len in [63, 64, 65, 127, 128, 129] {
                let ids = prompt(len);
                let mut actual =
                    GemmaCpuSession::new(&model, ids.clone(), 0.0, Some(7), len + 2).unwrap();
                let mut expected =
                    GemmaCpuSession::new(&model, ids.clone(), 0.0, Some(7), len + 2).unwrap();
                for (position, &token) in ids.iter().enumerate() {
                    model
                        .forward_step(
                            token,
                            position,
                            &mut expected.cache,
                            &mut expected.scratch,
                            &[],
                        )
                        .unwrap();
                    expected.position += 1;
                }
                actual.scratch.logits.fill(f32::NAN);
                let stamp = actual.prefill(&|| false).unwrap();
                assert_eq!(stamp.evaluated_len, len);
                assert_eq!(stamp.prediction, None);
                let mut history = ids;
                for step in 0..=2 {
                    assert_eq!(actual.position, len + step);
                    assert_eq!(actual.position, expected.position);
                    close(&actual.scratch.logits, &expected.scratch.logits);
                    close(
                        actual.cache.k_view(0).unwrap(),
                        expected.cache.k_view(0).unwrap(),
                    );
                    close(
                        actual.cache.v_view(0).unwrap(),
                        expected.cache.v_view(0).unwrap(),
                    );
                    if step == 2 {
                        break;
                    }
                    let request = SelectionRequest::new(&config, &history);
                    let SelectOutcome::Candidate(a) = actual.select(&request).unwrap() else {
                        panic!("unconstrained selection");
                    };
                    let SelectOutcome::Candidate(b) = expected.select(&request).unwrap() else {
                        panic!("unconstrained selection");
                    };
                    assert_eq!(a.candidate_id, b.candidate_id);
                    actual
                        .decode(&AcceptedToken::new(a.candidate_id, a.prediction), &|| false)
                        .unwrap();
                    expected
                        .decode(&AcceptedToken::new(b.candidate_id, b.prediction), &|| false)
                        .unwrap();
                    history.push(a.candidate_id);
                }
            }
        }

        #[test]
        fn long_session_enters_batch_before_advancing_position() {
            let model = tiny_nonzero_model();
            let mut session = GemmaCpuSession::new(&model, prompt(65), 0.0, Some(7), 67).unwrap();
            session.scratch.logits.fill(1234.0);
            let polls = Cell::new(0);
            let cancel = || {
                let poll = polls.get();
                polls.set(poll + 1);
                poll == 2
            };
            assert!(session.prefill_interruptible(&cancel).unwrap().is_none());
            assert_eq!(polls.get(), 3);
            assert_eq!(session.position, 0);
            assert_eq!(session.cache.seq_len(0).unwrap(), 0);
            assert!(session.scratch.logits.iter().all(|&value| value == 1234.0));
        }

        #[test]
        fn long_invalid_tail_keeps_scalar_prefix_and_cancellation_precedence() {
            let model = tiny_nonzero_model();
            let mut ids = prompt(129);
            ids[65] = model.config.vocab_size as u32;
            for cancel_after in [Some(0), Some(3), Some(65), None] {
                let mut session =
                    GemmaCpuSession::new(&model, ids.clone(), 0.0, Some(7), 131).unwrap();
                session.scratch.logits.fill(1234.0);
                let polls = Cell::new(0);
                let cancel = || {
                    let poll = polls.get();
                    polls.set(poll + 1);
                    cancel_after.is_some_and(|completed| poll > completed)
                };
                let error = session.prefill(&cancel).unwrap_err();
                let completed = cancel_after.unwrap_or(65);
                if cancel_after.is_some() {
                    assert!(error.to_string().contains("cancelled during prefill"));
                } else {
                    assert!(matches!(error, InferenceError::InvalidInput(_)));
                }
                assert_eq!(session.position, completed);
                assert_eq!(session.cache.seq_len(0).unwrap(), completed);
                assert_eq!(polls.get(), completed + 2);
                assert!(session.scratch.logits.iter().all(|&value| value == 1234.0));
                let mut cache = model.new_cache(131).unwrap();
                let mut scratch = Gemma4Scratch::new(&model.config);
                for (position, &token) in ids[..completed].iter().enumerate() {
                    model
                        .forward_step(token, position, &mut cache, &mut scratch, &[])
                        .unwrap();
                }
                assert_eq!(session.cache.k_view(0).unwrap(), cache.k_view(0).unwrap());
                assert_eq!(session.cache.v_view(0).unwrap(), cache.v_view(0).unwrap());
            }
        }

        #[test]
        fn public_greedy_uses_batch_and_preserves_probe_continuation() {
            let model = tiny_nonzero_model();
            let ids = prompt(129);
            let actual = model.generate_greedy(&ids, 2, 131).unwrap();
            let (expected, _, _) = model
                .generate_greedy_with_probe(&ids, 2, 131, &[0])
                .unwrap();
            assert_eq!(actual, expected);
            assert_eq!(actual.len(), 2);
        }
    }

    mod driver_lifecycle_regressions {
        use super::*;
        use lattice_arch::decoder::driver;
        use lattice_arch::stop_reason::StopReason;
        use std::cell::Cell;

        struct RecordingGemmaSession<'model> {
            inner: GemmaCpuSession<'model>,
            finishes: Vec<FinishDisposition>,
            plain_prefill_calls: usize,
            interruptible_prefill_calls: usize,
            select_calls: usize,
            decode_calls: usize,
            metadata_calls: usize,
            fail_cleanup: bool,
        }

        impl<'model> RecordingGemmaSession<'model> {
            fn new(model: &'model Gemma4Model, prompt_ids: Vec<u32>, fail_cleanup: bool) -> Self {
                Self {
                    inner: GemmaCpuSession::new(model, prompt_ids, 0.0, Some(7), 16).unwrap(),
                    finishes: Vec::new(),
                    plain_prefill_calls: 0,
                    interruptible_prefill_calls: 0,
                    select_calls: 0,
                    decode_calls: 0,
                    metadata_calls: 0,
                    fail_cleanup,
                }
            }

            fn assert_interrupted_prefill_only(&self, evaluated_len: usize) {
                assert_eq!(self.inner.position, evaluated_len);
                assert_eq!(self.inner.cache.seq_len(0).unwrap(), evaluated_len);
                assert_eq!(self.interruptible_prefill_calls, 1);
                assert_eq!(self.plain_prefill_calls, 0);
                assert_eq!(self.select_calls, 0);
                assert_eq!(self.decode_calls, 0);
                assert_eq!(self.metadata_calls, 0);
                assert_eq!(self.finishes, vec![FinishDisposition::Poisoned]);
            }
        }

        impl DecoderSession for RecordingGemmaSession<'_> {
            fn capabilities(&self) -> &ExecutionCapabilities {
                self.inner.capabilities()
            }

            fn prefill(&mut self, cancel: &dyn Cancellation) -> Result<StepStamp, InferenceError> {
                self.plain_prefill_calls += 1;
                self.inner.prefill(cancel)
            }

            fn prefill_interruptible(
                &mut self,
                cancel: &dyn Cancellation,
            ) -> Result<Option<StepStamp>, InferenceError> {
                self.interruptible_prefill_calls += 1;
                self.inner.prefill_interruptible(cancel)
            }

            fn decode(
                &mut self,
                accepted: &AcceptedToken,
                cancel: &dyn Cancellation,
            ) -> Result<StepStamp, InferenceError> {
                self.decode_calls += 1;
                self.inner.decode(accepted, cancel)
            }

            fn select(
                &mut self,
                request: &SelectionRequest<'_>,
            ) -> Result<SelectOutcome, InferenceError> {
                self.select_calls += 1;
                self.inner.select(request)
            }

            fn metadata(
                &mut self,
                prediction: PredictionId,
                final_token: u32,
                request: &MetadataRequest,
            ) -> Result<TokenMetadata, InferenceError> {
                self.metadata_calls += 1;
                self.inner.metadata(prediction, final_token, request)
            }

            fn finish(&mut self, disposition: FinishDisposition) -> Result<(), InferenceError> {
                self.finishes.push(disposition);
                self.inner.finish(disposition)?;
                if self.fail_cleanup {
                    Err(InferenceError::Inference(
                        "synthetic cleanup failure".into(),
                    ))
                } else {
                    Ok(())
                }
            }
        }

        fn run_prefill_only(
            session: &mut RecordingGemmaSession<'_>,
            prompt_ids: &[u32],
            cancel: &dyn Cancellation,
            text: &mut String,
            offsets: &mut Vec<usize>,
        ) -> Result<driver::DriverResult, InferenceError> {
            driver::run(
                session,
                &lattice_arch::decoder::SessionRequest::new(
                    prompt_ids.to_vec(),
                    GenerateConfig::default(),
                    999,
                ),
                false,
                cancel,
                |_| panic!("incomplete prefill must not publish a token"),
                |_| panic!("incomplete prefill must not detokenize"),
                text,
                offsets,
                |_, _| panic!("incomplete prefill must not emit"),
                || panic!("incomplete prefill must not report completion"),
                || panic!("incomplete prefill must not flush a tail"),
            )
        }

        mod batch_prefill_controls {
            use super::*;

            #[test]
            fn every_batch_cancel_boundary_poisoned_once_without_output() {
                let model = tiny_nonzero_model();
                let ids: Vec<u32> = (0..65).map(|i| 2 + (i % 13) as u32).collect();
                let mut probe =
                    GemmaCpuSession::new(&model, ids.clone(), 0.0, Some(7), 67).unwrap();
                let total = Cell::new(0);
                probe
                    .prefill(&|| {
                        total.set(total.get() + 1);
                        false
                    })
                    .unwrap();
                // Session polls: initial; each chunk entry; kernel/layer/query; publication.
                // Driver adds its own initial poll before the interruptible adapter.
                let mut partial_chunk = false;
                let mut completed_chunk = false;
                for fail_cleanup in [false, true] {
                    for cancelled_poll in 1..=total.get() {
                        let mut session = RecordingGemmaSession::new(&model, vec![2], fail_cleanup);
                        session.inner =
                            GemmaCpuSession::new(&model, ids.clone(), 0.0, Some(7), 67).unwrap();
                        session.inner.scratch.logits.fill(1234.0);
                        let polls = Cell::new(0);
                        let cancel = || {
                            let poll = polls.get();
                            polls.set(poll + 1);
                            poll == cancelled_poll
                        };
                        let mut text = String::new();
                        let mut offsets = Vec::new();
                        let result =
                            run_prefill_only(&mut session, &ids, &cancel, &mut text, &mut offsets);
                        if fail_cleanup {
                            let Err(error) = result else {
                                panic!("failed cleanup must preserve its error");
                            };
                            assert!(error.to_string().contains("synthetic cleanup failure"));
                        } else {
                            let result = result.unwrap();
                            assert_eq!(result.stop_reason, StopReason::Interrupt);
                            assert!(result.generated_ids.is_empty());
                            assert!(result.token_logprobs.is_empty());
                        }
                        assert!(text.is_empty() && offsets.is_empty());
                        assert_eq!(polls.get(), cancelled_poll + 1);
                        assert_eq!(session.finishes, vec![FinishDisposition::Poisoned]);
                        assert_eq!(session.interruptible_prefill_calls, 1);
                        assert_eq!(session.plain_prefill_calls, 0);
                        assert_eq!(session.select_calls, 0);
                        assert_eq!(session.decode_calls, 0);
                        assert_eq!(session.metadata_calls, 0);
                        assert!(session.inner.scratch.logits.iter().all(|&v| v == 1234.0));
                        assert!(matches!(session.inner.position, 0 | 64));
                        let cached = session.inner.cache.seq_len(0).unwrap();
                        partial_chunk |= cached > session.inner.position;
                        completed_chunk |= session.inner.position == 64;
                    }
                }
                assert!(partial_chunk, "must cancel after an actual donor append");
                assert!(completed_chunk, "must cancel after one completed chunk");
            }
        }

        #[test]
        fn real_partial_prefill_cancel_finishes_poisoned_once() {
            let model = tiny_zero_model();
            let prompt_ids = vec![2, 3, 4, model.config.vocab_size as u32];
            for completed in [1, 2, 3] {
                let mut session = RecordingGemmaSession::new(&model, prompt_ids.clone(), false);
                let polls = Cell::new(0);
                let cancel = || {
                    let poll = polls.get();
                    polls.set(poll + 1);
                    poll > completed + 1
                };
                let mut text = String::new();
                let mut offsets = Vec::new();
                let result =
                    run_prefill_only(&mut session, &prompt_ids, &cancel, &mut text, &mut offsets)
                        .unwrap();

                assert_eq!(result.stop_reason, StopReason::Interrupt);
                assert!(result.generated_ids.is_empty());
                assert!(result.token_logprobs.is_empty());
                assert!(text.is_empty());
                assert!(offsets.is_empty());
                assert_eq!(polls.get(), completed + 3);
                session.assert_interrupted_prefill_only(completed);
            }
        }

        #[test]
        fn real_prefill_error_survives_optional_cleanup_failure() {
            let model = tiny_zero_model();
            let prompt_ids = vec![2, model.config.vocab_size as u32];
            let mut raw =
                GemmaCpuSession::new(&model, prompt_ids.clone(), 0.0, Some(7), 16).unwrap();
            let expected = raw.prefill_interruptible(&|| false).unwrap_err();
            assert!(matches!(&expected, InferenceError::InvalidInput(_)));
            let expected_message = expected.to_string();

            for fail_cleanup in [false, true] {
                let mut session =
                    RecordingGemmaSession::new(&model, prompt_ids.clone(), fail_cleanup);
                let mut text = String::new();
                let mut offsets = Vec::new();
                let result = run_prefill_only(
                    &mut session,
                    &prompt_ids,
                    &|| false,
                    &mut text,
                    &mut offsets,
                )
                .map(|output| {
                    format!(
                        "DriverResult {{ generated_ids: {:?}, token_logprobs: {:?}, stopped: {}, stop_reason: {:?}, confirmed_stop_string_match: {}, trace: {:?} }}",
                        output.generated_ids,
                        output.token_logprobs,
                        output.stopped,
                        output.stop_reason,
                        output.confirmed_stop_string_match,
                        output.trace,
                    )
                });
                let Err(actual) = result else {
                    panic!(
                        "invalid prompt token must preserve its forward error; returned {result:?}"
                    );
                };

                assert!(matches!(&actual, InferenceError::InvalidInput(_)));
                assert_eq!(actual.to_string(), expected_message);
                assert!(text.is_empty());
                assert!(offsets.is_empty());
                session.assert_interrupted_prefill_only(1);
            }
        }
    }
}
