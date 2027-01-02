//! One generation request over any decoder that returns a score for every vocabulary id: the prompt
//! evaluated in chunks, then a sampled token and one evaluation per accepted token.

use super::{
    AcceptedToken, Cancellation, DecoderSession, ExecutionCapabilities, FinishDisposition,
    MetadataRequest, PredictionError, PredictionId, PredictionLedger, SelectOutcome,
    SelectionCandidate, SelectionRequest, SessionRequest, StepStamp, TokenMetadata,
};
use crate::__internal::{
    check_prompt_not_empty, compute_step_logprobs, initial_rng_state, sample_full_logits,
};
use crate::error::InferenceError;

/// A decoder's state for one sequence of tokens: what a model supplies to generate through
/// [`ScoresSession`].
pub trait TokenScores {
    /// Evaluates `tokens`, which is never empty, after every token evaluated so far, and returns
    /// the scores (logits) of the token that follows the last one, one per vocabulary id.
    ///
    /// # Errors
    ///
    /// Whatever the model reports. The sequence may then hold part of `tokens`, so the session
    /// refuses every later call.
    fn run(&mut self, tokens: &[u32]) -> Result<Vec<f32>, InferenceError>;
}

impl<S: TokenScores + ?Sized> TokenScores for Box<S> {
    fn run(&mut self, tokens: &[u32]) -> Result<Vec<f32>, InferenceError> {
        (**self).run(tokens)
    }
}

/// Grammar masks, log-probabilities, stop strings and reasoning budgets are not supported, so
/// the driver refuses a request that asks for any of them before the first session call.
const CAPABILITIES: ExecutionCapabilities = ExecutionCapabilities::none();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Created: only `prefill` and `finish` are accepted.
    Fresh,
    /// The scores of the next position are held for `select` and `metadata`.
    Ready,
    /// An evaluation was cancelled or failed part way, so the sequence holds part of it: only
    /// `finish` is accepted.
    Broken,
    /// Finished: nothing is accepted.
    Finished,
}

impl Phase {
    fn describe(self) -> &'static str {
        match self {
            Self::Fresh => "not prefilled",
            Self::Ready => "ready",
            Self::Broken => "broken by an interrupted or failed evaluation",
            Self::Finished => "finished",
        }
    }
}

/// A [`DecoderSession`] over a [`TokenScores`], owning the scores of the next position and the
/// sampling state.
pub struct ScoresSession<S> {
    decoder: S,
    prompt_ids: Vec<u32>,
    logits: Vec<f32>,
    position: usize,
    rng_state: u64,
    temperature: f32,
    ledger: PredictionLedger,
    phase: Phase,
    prefill_chunk: usize,
}

impl<S: TokenScores> ScoresSession<S> {
    /// A session for `request` on `decoder`, which has evaluated nothing yet. The prompt is
    /// evaluated `prefill_chunk` tokens at a time (at least one), and cancellation is checked
    /// between chunks. The sampler starts from the request's seed, or from the clock without one.
    ///
    /// # Errors
    ///
    /// The prediction ledger's error when the process has no ledger identity left.
    pub fn new(
        decoder: S,
        request: &SessionRequest,
        prefill_chunk: usize,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            decoder,
            prompt_ids: request.prompt_ids().to_vec(),
            logits: Vec::new(),
            position: 0,
            rng_state: initial_rng_state(request.config().seed),
            temperature: request.config().temperature,
            ledger: PredictionLedger::new()?,
            phase: Phase::Fresh,
            prefill_chunk: prefill_chunk.max(1),
        })
    }

    /// The scores of the next position; empty before the prefill.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// The number of tokens evaluated.
    pub fn position(&self) -> usize {
        self.position
    }

    fn require(&self, phase: Phase, call: &str) -> Result<(), InferenceError> {
        if self.phase == phase {
            Ok(())
        } else {
            Err(InferenceError::InvalidInput(format!(
                "{call} is out of order: the session is {}",
                self.phase.describe()
            )))
        }
    }

    /// Refuses a token the held scores have no entry for.
    fn check_token(&self, token: u32) -> Result<(), InferenceError> {
        let vocab = self.logits.len();
        if token as usize >= vocab {
            return Err(InferenceError::InvalidInput(format!(
                "token {token} is outside the vocabulary of {vocab} tokens"
            )));
        }
        Ok(())
    }

    /// Evaluates `tokens` and keeps the scores. A failure breaks the session.
    fn run(&mut self, tokens: &[u32]) -> Result<(), InferenceError> {
        match self.decoder.run(tokens) {
            Ok(logits) => {
                self.logits = logits;
                self.position += tokens.len();
                Ok(())
            }
            Err(error) => {
                self.phase = Phase::Broken;
                Err(error)
            }
        }
    }
}

impl<S: TokenScores> DecoderSession for ScoresSession<S> {
    fn capabilities(&self) -> &ExecutionCapabilities {
        &CAPABILITIES
    }

    /// Evaluates the prompt in chunks. A cancellation seen before the first chunk changes
    /// nothing; one seen between chunks breaks the session.
    fn prefill(&mut self, cancel: &dyn Cancellation) -> Result<StepStamp, InferenceError> {
        self.require(Phase::Fresh, "prefill")?;
        check_prompt_not_empty(self.prompt_ids.len())?;
        if cancel.is_cancelled() {
            return Err(InferenceError::Inference("cancelled before prefill".into()));
        }
        let prompt = std::mem::take(&mut self.prompt_ids);
        for (index, chunk) in prompt.chunks(self.prefill_chunk).enumerate() {
            if index > 0 && cancel.is_cancelled() {
                self.phase = Phase::Broken;
                return Err(InferenceError::Inference("cancelled during prefill".into()));
            }
            self.run(chunk)?;
        }
        self.phase = Phase::Ready;
        Ok(StepStamp::new(self.position, None))
    }

    fn prefill_interruptible(
        &mut self,
        cancel: &dyn Cancellation,
    ) -> Result<Option<StepStamp>, InferenceError> {
        let interrupted = std::cell::Cell::new(false);
        let observe = || {
            let cancelled = cancel.is_cancelled();
            interrupted.set(interrupted.get() || cancelled);
            cancelled
        };
        match self.prefill(&observe) {
            Ok(stamp) => Ok(Some(stamp)),
            Err(_) if interrupted.get() => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Consumes the accepted token's prediction and evaluates the token. A token outside the
    /// vocabulary, a stale prediction and a cancellation are refused before anything changes.
    fn decode(
        &mut self,
        accepted: &AcceptedToken,
        cancel: &dyn Cancellation,
    ) -> Result<StepStamp, InferenceError> {
        self.require(Phase::Ready, "decode")?;
        self.check_token(accepted.final_id)?;
        if cancel.is_cancelled() {
            return Err(InferenceError::Inference("cancelled before decode".into()));
        }
        self.ledger.consume(accepted.prediction)?;
        self.run(&[accepted.final_id])?;
        Ok(StepStamp::new(self.position, None))
    }

    /// Samples from the held scores with the request's sampling settings and opens the
    /// candidate's prediction. A grammar mask is refused: the session does not declare grammar.
    fn select(&mut self, request: &SelectionRequest<'_>) -> Result<SelectOutcome, InferenceError> {
        self.require(Phase::Ready, "select")?;
        if request.grammar_mask.is_some() {
            return Err(InferenceError::InvalidInput(
                "grammar-constrained selection is not supported by this session".into(),
            ));
        }
        let candidate = sample_full_logits(
            &self.logits,
            request.config,
            request.history,
            &mut self.rng_state,
            request.config.min_p,
            0.0,
        );
        let prediction = self.ledger.open()?;
        Ok(SelectOutcome::Candidate(SelectionCandidate::new(
            candidate, prediction,
        )))
    }

    fn metadata(
        &mut self,
        prediction: PredictionId,
        final_token: u32,
        request: &MetadataRequest,
    ) -> Result<TokenMetadata, InferenceError> {
        self.require(Phase::Ready, "metadata")?;
        let Some(top_n) = request.top_logprobs else {
            return Err(InferenceError::InvalidInput(
                "metadata capture is disabled in this request".into(),
            ));
        };
        if !self.ledger.is_live(prediction) {
            return Err(PredictionError::Stale.into());
        }
        self.check_token(final_token)?;
        let (logprob, top) =
            compute_step_logprobs(&self.logits, final_token, self.temperature, top_n);
        Ok(TokenMetadata::new(prediction, final_token, logprob, top))
    }

    fn finish(&mut self, _disposition: FinishDisposition) -> Result<(), InferenceError> {
        if self.phase == Phase::Finished {
            return Err(InferenceError::InvalidInput(
                "finish is out of order: the session is finished".into(),
            ));
        }
        self.ledger.invalidate();
        self.phase = Phase::Finished;
        Ok(())
    }
}
