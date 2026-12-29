//! The text decoder on the GPU, one token at a time.
//!
//! [`Decoder`] holds the weights and the vectors of the current token. A [`Sequence`] holds what
//! one sequence keeps between its tokens, so one decoder can run several of them in turn. A step
//! is one command buffer, and the CPU waits for the GPU once.
//!
//! The layers of the loop are stored once and run once per pass. Each run has a history of its
//! own.

mod kernels;
mod layer;
mod plan;
#[cfg(test)]
mod tests;
mod weights;

use std::sync::Arc;

use lattice_arch::inkling2_config::{AttentionSpan, Inkling2TextConfig};
use lattice_inference_core::InferenceError;
use lattice_metal_runtime::At;
use lattice_metal_runtime::context::{self, Context, floats};
use lattice_metal_runtime::dense::DenseMatrix;
use lattice_metal_runtime::norm::{GroupNorm, NormScale};
use metal::{Buffer, Device};

pub use lattice_metal_runtime::attention::HistoryFormat;

use self::kernels::{Kernels, count};
use self::layer::{Layer, LayerState, Pass, Scratch, Span};
use self::plan::Plan;
use self::weights::Loader;
use crate::Inkling2Model;
use crate::ops::rms_norm_weighted_into;
use crate::tensor::DenseMatrix as StoredMatrix;

/// The most states that the mixture kernel reads.
const MAX_STATES: usize = 8;

fn invalid(message: String) -> InferenceError {
    InferenceError::InvalidInput(message)
}

/// The f32 value with index `value` of a buffer.
fn at(buffer: &Buffer, value: usize) -> At<'_> {
    At {
        buffer,
        offset: (value * size_of::<f32>()) as u64,
    }
}

/// The text decoder with its layers in GPU memory. The token embedding stays in CPU memory.
pub struct Decoder {
    context: Context,
    kernels: Kernels,
    config: Inkling2TextConfig,
    format: HistoryFormat,
    /// Tells the sequences of this decoder from those of others.
    identity: Arc<()>,
    embedding: StoredMatrix,
    embedding_norm: Vec<f32>,
    spans: [Span; 2],
    layers: Vec<Layer>,
    plan: Plan,
    unit_norm: GroupNorm,
    output_query: Buffer,
    final_norm: GroupNorm,
    unembedding: DenseMatrix,
    scratch: Scratch,
    logits: Buffer,
}

/// What one sequence keeps between its tokens.
pub struct Sequence {
    decoder: Arc<()>,
    capacity: usize,
    tokens: usize,
    failed: bool,
    /// One for each run of a layer, in the order they run.
    runs: Box<[LayerState]>,
}

impl Sequence {
    /// Tokens run so far.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Start over with an empty sequence.
    pub fn reset(&mut self) {
        // Everything that is kept is read only as far as the count of tokens reaches.
        self.tokens = 0;
        self.failed = false;
    }
}

/// What a token leads to.
#[derive(Debug, Clone, PartialEq)]
pub struct DecoderStep {
    /// A score for each token of the unpadded vocabulary.
    pub logits: Vec<f32>,
    /// The experts that each run of a layer chose, best first. The runs are in the order of
    /// execution: a layer inside the loop has one in every pass.
    pub experts: Vec<Vec<usize>>,
}

impl Decoder {
    /// Move the weights of `model` onto `device`. A layer leaves CPU memory once it is there.
    ///
    /// `format` is the format of the keys and values that a sequence keeps.
    ///
    /// # Errors
    ///
    /// Returns an error if the kernels do not support the configuration, if a packed expert holds
    /// a value that is not a number, or if the device refuses a buffer or a kernel.
    pub fn load(
        device: &Device,
        model: Inkling2Model,
        format: HistoryFormat,
    ) -> Result<Self, InferenceError> {
        let (config, weights) = model.into_parts();
        let plan = Plan::new(&config);
        let widest = plan.widest_mixture();
        if widest > MAX_STATES {
            return Err(invalid(format!(
                "mixtures of {widest} states are not supported, the most is {MAX_STATES}"
            )));
        }
        let library = &kernels::library(device)?;
        let span = |span| Span::new(device, library, &config, span, format);
        let spans = [span(AttentionSpan::Global)?, span(AttentionSpan::Sliding)?];
        let loader = &Loader {
            device,
            config: &config,
        };
        let (messages, _) = weights.message_queries.as_chunks::<4>();
        let mut layers = Vec::with_capacity(weights.layers.len());
        for (index, layer) in weights.layers.into_iter().enumerate() {
            let messages = index
                .checked_sub(config.loop_config.core_start)
                .and_then(|index| messages.get(index));
            layers.push(Layer::load(loader, &spans, index, layer, messages)?);
        }
        let vocab = config.unpadded_vocab_size;
        Ok(Self {
            context: Context::new(device)?,
            kernels: Kernels::new(device, library, format)?,
            identity: Arc::new(()),
            layers,
            unit_norm: GroupNorm::with_scale(
                NormScale::Unit,
                None,
                [1, config.hidden_size],
                loader.epsilon(),
            )?,
            output_query: loader.floats("output query", &weights.output_query)?,
            final_norm: loader.norm("final norm", &weights.final_norm)?,
            unembedding: loader.rows("unembedding", &weights.unembedding, vocab)?,
            scratch: Scratch::new(device, &config, &spans, &plan)?,
            logits: floats(device, "logits", &[vocab])?,
            embedding: weights.embedding,
            embedding_norm: weights.embedding_norm,
            spans,
            plan,
            format,
            config,
        })
    }

    /// The configuration of the decoder.
    pub fn config(&self) -> &Inkling2TextConfig {
        &self.config
    }

    /// An empty sequence with room for `capacity` tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if the model does not support so many tokens, or if a buffer cannot be
    /// allocated.
    pub fn sequence(&self, capacity: usize) -> Result<Sequence, InferenceError> {
        let longest = self.config.max_position_embeddings;
        if capacity == 0 || capacity > longest {
            return Err(invalid(format!(
                "a sequence has room for 1 to {longest} tokens, not {capacity}"
            )));
        }
        let (device, config, spans) = (&self.context.device, &self.config, &self.spans);
        let runs = self
            .plan
            .applications
            .iter()
            .map(|run| self.layers[run.layer].state(device, config, spans, capacity, self.format))
            .collect::<Result<_, _>>()?;
        Ok(Sequence {
            decoder: Arc::clone(&self.identity),
            capacity,
            tokens: 0,
            failed: false,
            runs,
        })
    }

    /// Run the next token of a sequence.
    ///
    /// # Errors
    ///
    /// Returns an error, leaving the sequence unchanged, if it belongs to another decoder or is
    /// full, or if the token is outside the unpadded vocabulary. If the GPU fails, the sequence is
    /// lost and takes no more tokens until it is reset.
    pub fn step(
        &mut self,
        sequence: &mut Sequence,
        token: u32,
    ) -> Result<DecoderStep, InferenceError> {
        self.check(sequence, token)?;
        let embedded = self.embed(token);
        // SAFETY: the first row of the states has room for one hidden state, and the GPU is idle:
        // every step waits for it, and `&mut self` excludes another step.
        unsafe { context::write_at(&self.scratch.rows, 0, &embedded) };
        sequence.failed = true;
        self.context.run(|enc| {
            let pass = Pass {
                enc,
                kernels: &self.kernels,
                config: &self.config,
                spans: &self.spans,
                scratch: &self.scratch,
                unit_norm: &self.unit_norm,
                position: sequence.tokens,
            };
            for (run, state) in self.plan.applications.iter().zip(&sequence.runs) {
                self.layers[run.layer].encode(&pass, state, run, self.format)?;
            }
            self.encode_head(&pass)
        })?;
        let missing: usize = sequence.runs.iter().map(|run| run.route.missing()).sum();
        if missing != 0 {
            return Err(InferenceError::Inference(format!(
                "{missing} chosen experts are not in GPU memory"
            )));
        }
        sequence.failed = false;
        sequence.tokens += 1;
        // SAFETY: the buffer holds one score per token, and the GPU is idle again.
        let logits = unsafe { context::read(&self.logits, self.config.unpadded_vocab_size) };
        let experts = sequence
            .runs
            .iter()
            .map(|run| run.route.read().iter().map(|chosen| chosen.id).collect())
            .collect();
        Ok(DecoderStep { logits, experts })
    }

    fn check(&self, sequence: &Sequence, token: u32) -> Result<(), InferenceError> {
        if !Arc::ptr_eq(&self.identity, &sequence.decoder) {
            return Err(invalid("the sequence belongs to another decoder".into()));
        }
        if sequence.failed {
            return Err(invalid("the sequence was lost when a step failed".into()));
        }
        if sequence.tokens == sequence.capacity {
            return Err(invalid(format!(
                "the sequence is full with {} tokens",
                sequence.tokens
            )));
        }
        let vocab = self.config.unpadded_vocab_size;
        if token as usize >= vocab {
            return Err(invalid(format!(
                "token {token} is outside the vocabulary of {vocab} tokens"
            )));
        }
        Ok(())
    }

    fn embed(&self, token: u32) -> Vec<f32> {
        let mut row = vec![0.0f32; self.config.hidden_size];
        self.embedding.row_into(token as usize, &mut row);
        let mut state = vec![0.0f32; row.len()];
        let epsilon = self.config.rms_norm_eps as f32;
        rms_norm_weighted_into(&row, &self.embedding_norm, epsilon, &mut state);
        state
    }

    /// From the states after the last layer to the scores.
    fn encode_head(&self, pass: &Pass<'_>) -> Result<(), InferenceError> {
        let scratch = &self.scratch;
        pass.mix(
            &pass.states(&self.plan.head),
            std::slice::from_ref(&self.output_query),
            &scratch.mixed,
        )?;
        self.kernels
            .norm
            .encode(pass.enc, &self.final_norm, &scratch.mixed, &scratch.normed)?;
        pass.product(&self.unembedding, (&scratch.normed).into(), &self.logits)?;
        let cap = self.config.final_logit_softcapping as f32;
        let vocab = count(self.config.unpadded_vocab_size)?;
        self.kernels.softcap(pass.enc, &self.logits, cap, vocab);
        Ok(())
    }
}
