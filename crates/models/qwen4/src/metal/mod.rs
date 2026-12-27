//! The text decoder on the GPU, one token at a time.
//!
//! [`Decoder`] holds the weights and the vectors of the token it is running. A [`Sequence`] holds
//! what one sequence keeps between its tokens, so one decoder can run several of them in turn. Each
//! token is one command buffer.
//!
//! The rows of the n-gram table are looked up on the CPU before the token is submitted. The other
//! weights come from a [`MetalWeights`].

mod context;
mod kernels;
mod linear_attention;
mod moe;
mod ngram_layer;
mod residual;
mod sparse_attention;
#[cfg(test)]
pub(crate) mod tests;
mod weights;

use std::collections::VecDeque;
use std::sync::Arc;

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::attention::{MAX_HEAD_WIDTH, MAX_PAIRS};
use lattice_metal_runtime::q4::{Q4_BLOCK_BYTES, Q4_BLOCK_WEIGHTS, Q4Matrix};
use lattice_weights::q4_weights::dequantize_row_q4_0;
use metal::{Buffer, ComputeCommandEncoderRef, Device};

pub use lattice_metal_runtime::attention::HistoryFormat;

pub use self::weights::MetalWeights;

use self::context::{Context, floats, invalid, read, write};
use self::kernels::{Kernels, MAX_LINEAR_WIDTH};
use self::linear_attention::{LinearAttention, LinearState, LinearVectors};
use self::moe::Moe;
use self::ngram_layer::NgramLayer;
use self::residual::{ResidualBlock, ResidualMixer, Streams};
use self::sparse_attention::{SparseAttention, SparseState, SparseVectors, Turns};
use self::weights::Loader;
use crate::config::{MixerKind, Qwen4TextConfig};
use crate::cpu::{DecoderStep, LayerChoices, NgramRows, StepInput, check_token};
use crate::tensors::DECODER;

/// What a token is run for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Purpose {
    /// Only what the tokens after it read of it.
    Context,
    /// Its logits as well.
    Logits,
}

/// What the encoders of one token share.
struct Pass<'a> {
    enc: &'a ComputeCommandEncoderRef,
    kernels: &'a Kernels,
    streams: &'a Streams,
    /// Tokens of the sequence before this one.
    tokens: usize,
}

enum Mixer {
    Linear(LinearAttention),
    Sparse(SparseAttention),
}

enum MixerState {
    Linear(LinearState),
    Sparse(SparseState),
}

struct Layer {
    ngram: Option<NgramLayer>,
    attention: ResidualBlock,
    mixer: Mixer,
    feed_forward: ResidualBlock,
    moe: Moe,
}

struct LayerState {
    ngram: Option<Buffer>,
    mixer: MixerState,
}

/// The token embedding. Its rows are decoded on the CPU.
struct Embedding {
    buffer: Buffer,
    offset: usize,
    hidden: usize,
}

impl Embedding {
    fn load(
        loader: &mut Loader<'_>,
        vocab_size: usize,
        hidden: usize,
    ) -> Result<Self, InferenceError> {
        let name = format!("{DECODER}.embed_tokens.weight");
        let (buffer, offset) = loader.source.q4(&name, &[vocab_size, hidden])?;
        // Refuses a matrix that does not lie in the buffer.
        Q4Matrix::new(&buffer, offset, vocab_size, hidden)?;
        if buffer.contents().is_null() {
            return Err(invalid(format!("{name} is not in shared memory")));
        }
        Ok(Self {
            buffer,
            offset: offset as usize,
            hidden,
        })
    }

    /// `token` lies inside the vocabulary.
    fn row(&self, token: u32) -> Vec<f32> {
        let bytes = self.hidden / Q4_BLOCK_WEIGHTS * Q4_BLOCK_BYTES;
        // SAFETY: `load` checked that every row of the vocabulary lies in this shared buffer, and
        // nothing writes to weights.
        let row = unsafe {
            let first = self.buffer.contents().cast::<u8>().add(self.offset);
            std::slice::from_raw_parts(first.add(token as usize * bytes), bytes)
        };
        dequantize_row_q4_0(row, self.hidden)
    }
}

/// The text decoder with all its weights in GPU memory.
pub struct Decoder {
    context: Context,
    kernels: Kernels,
    config: Qwen4TextConfig,
    /// Tells the sequences of this decoder from those of others.
    identity: Arc<()>,
    rows: Option<NgramRows>,
    embedding: Embedding,
    layers: Vec<Layer>,
    mixer: ResidualMixer,
    head: Q4Matrix,
    streams: Streams,
    linear: LinearVectors,
    sparse: SparseVectors,
    inner: Buffer,
    logits: Buffer,
}

/// What one sequence keeps between its tokens.
pub struct Sequence {
    decoder: Arc<()>,
    capacity: usize,
    tokens: usize,
    failed: bool,
    /// The latest tokens the n-gram layer needs, newest first.
    before: VecDeque<u32>,
    /// The turns of the first token of the open group.
    group_turns: Vec<[f32; 2]>,
    scores: Buffer,
    layers: Vec<LayerState>,
}

impl Sequence {
    /// Tokens run so far.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Start over with an empty sequence.
    pub fn reset(&mut self) {
        self.tokens = 0;
        self.failed = false;
        self.before.clear();
        // Everything else that is kept is read only as far as the count of tokens reaches.
        for layer in &self.layers {
            if let MixerState::Linear(state) = &layer.mixer {
                state.clear();
            }
        }
    }
}

/// Refuse sizes that the kernels do not support, before anything is loaded.
fn check_sizes(config: &Qwen4TextConfig) -> Result<(), InferenceError> {
    let (linear, sparse) = (&config.linear_attention, &config.sparse_attention);
    let linear_width = linear.key_head_dim.max(linear.value_head_dim);
    if linear_width > MAX_LINEAR_WIDTH {
        return Err(invalid(format!(
            "linear attention heads of {linear_width} values are wider than {MAX_LINEAR_WIDTH}"
        )));
    }
    if sparse.head_dim > MAX_HEAD_WIDTH {
        return Err(invalid(format!(
            "attention heads of {} values are wider than {MAX_HEAD_WIDTH}",
            sparse.head_dim
        )));
    }
    for width in [sparse.head_dim, sparse.index_head_dim] {
        if !width.is_multiple_of(4) || config.rope.rotary_dim > width.min(2 * MAX_PAIRS) {
            return Err(invalid(format!(
                "attention heads of {width} values with {} rotated ones are not supported",
                config.rope.rotary_dim
            )));
        }
    }
    Ok(())
}

impl Decoder {
    /// Load the text decoder onto `device`.
    ///
    /// `rows` reads the n-gram table of the same checkpoint. `format` is the format of the keys and
    /// values that a sequence keeps.
    ///
    /// # Errors
    ///
    /// Returns an error if the kernels do not support the configuration, if a tensor cannot be read,
    /// if `rows` is absent from a model that has a table or was opened for another table, or if the
    /// device refuses a buffer or a kernel.
    pub fn load(
        device: &Device,
        config: &Qwen4TextConfig,
        weights: &mut dyn MetalWeights,
        rows: Option<NgramRows>,
        format: HistoryFormat,
    ) -> Result<Self, InferenceError> {
        check_sizes(config)?;
        let fits = match &rows {
            Some(rows) => rows.fits(config),
            None => config.ngram.is_none(),
        };
        if !fits {
            return Err(invalid(
                "a decoder needs the rows of its n-gram table, and only its own".into(),
            ));
        }
        let kernels = Kernels::new(device, format)?;
        let mut loader = Loader::new(device, config, weights);
        let loader = &mut loader;
        let (vocab_size, hidden) = (config.vocab_size, config.hidden_size);
        let embedding = Embedding::load(loader, vocab_size, hidden)?;
        let layers = (0..config.layers.len())
            .map(|index| Self::layer(loader, config, index))
            .collect::<Result<_, _>>()?;
        let mixer = format!("{DECODER}.hyper_connection_mixer");
        Ok(Self {
            context: Context::new(device)?,
            kernels,
            identity: Arc::new(()),
            rows,
            embedding,
            layers,
            mixer: ResidualMixer::load(loader, &mixer, config)?,
            head: loader.q4("lm_head.weight", vocab_size, hidden)?,
            streams: Streams::new(device, config)?,
            linear: LinearVectors::new(device, config)?,
            sparse: SparseVectors::new(device, config)?,
            inner: moe::inner(device, config)?,
            logits: floats(device, "logits", &[vocab_size])?,
            config: config.clone(),
        })
    }

    fn layer(
        loader: &mut Loader<'_>,
        config: &Qwen4TextConfig,
        index: usize,
    ) -> Result<Layer, InferenceError> {
        let name = |part: &str| format!("{DECODER}.layers.{index}.{part}");
        let ngram = match &config.ngram {
            Some(ngram) if ngram.layer == index => {
                Some(NgramLayer::load(loader, &name("ple"), ngram, config)?)
            }
            _ => None,
        };
        let mixer = match config.layers[index] {
            MixerKind::LinearAttention => {
                Mixer::Linear(LinearAttention::load(loader, &name("linear_attn"), config)?)
            }
            MixerKind::SparseAttention => {
                Mixer::Sparse(SparseAttention::load(loader, &name("self_attn"), config)?)
            }
        };
        Ok(Layer {
            ngram,
            attention: ResidualBlock::load(loader, &name("attn_hyper_connection"), config)?,
            mixer,
            feed_forward: ResidualBlock::load(loader, &name("mlp_hyper_connection"), config)?,
            moe: Moe::load(loader, &name("mlp"), config)?,
        })
    }

    /// An empty sequence with room for `capacity` tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if the model does not support so many tokens, or if a buffer cannot be
    /// allocated.
    pub fn sequence(&self, capacity: usize) -> Result<Sequence, InferenceError> {
        let (device, longest) = (&self.context.device, self.config.max_position_embeddings);
        if capacity == 0 || capacity > longest {
            return Err(invalid(format!(
                "a sequence has room for 1 to {longest} tokens, not {capacity}"
            )));
        }
        let format = self.kernels.attention.format();
        let layer = |layer: &Layer| {
            let ngram = layer.ngram.as_ref().map(|ngram| ngram.state(device));
            Ok::<_, InferenceError>(LayerState {
                ngram: ngram.transpose()?,
                mixer: match &layer.mixer {
                    Mixer::Linear(attention) => MixerState::Linear(attention.state(device)?),
                    Mixer::Sparse(attention) => {
                        MixerState::Sparse(attention.state(device, capacity, format)?)
                    }
                },
            })
        };
        let groups = capacity / self.config.sparse_attention.group_size;
        let mut sequence = Sequence {
            decoder: Arc::clone(&self.identity),
            capacity,
            tokens: 0,
            failed: false,
            before: VecDeque::new(),
            group_turns: Vec::new(),
            scores: floats(device, "group scores", &[groups])?,
            layers: self.layers.iter().map(layer).collect::<Result<_, _>>()?,
        };
        sequence.reset();
        Ok(sequence)
    }

    /// Run the next token of a sequence.
    ///
    /// # Errors
    ///
    /// Returns an error, leaving the sequence unchanged, if it belongs to another decoder or is
    /// full, if the token is outside the vocabulary, or if a row of the n-gram table cannot be read.
    /// If the GPU fails, the sequence is lost and takes no more tokens until it is reset.
    pub fn step(
        &mut self,
        sequence: &mut Sequence,
        input: StepInput,
    ) -> Result<DecoderStep, InferenceError> {
        self.check(sequence, &[input])?;
        self.run(sequence, input, Purpose::Logits)?;
        Ok(self.outcome(sequence))
    }

    /// Run tokens that follow each other, such as a prompt, and return the step of the last one.
    ///
    /// The sequence is left as [`Self::step`] leaves it after the same tokens. What only the logits
    /// of the tokens before the last one need is not computed.
    ///
    /// # Errors
    ///
    /// Returns an error, leaving the sequence unchanged, if there is no token, if the sequence
    /// belongs to another decoder or has no room for all tokens, or if one is outside the
    /// vocabulary. If a row of the n-gram table cannot be read, the tokens before it stay in the
    /// sequence, and [`Sequence::tokens`] counts them. If the GPU fails, the sequence is lost and
    /// takes no more tokens until it is reset.
    pub fn prefill(
        &mut self,
        sequence: &mut Sequence,
        inputs: &[StepInput],
    ) -> Result<DecoderStep, InferenceError> {
        let Some((&last, context)) = inputs.split_last() else {
            return Err(invalid("a prompt needs at least one token".into()));
        };
        self.check(sequence, inputs)?;
        for &input in context {
            self.run(sequence, input, Purpose::Context)?;
        }
        self.run(sequence, last, Purpose::Logits)?;
        Ok(self.outcome(sequence))
    }

    /// Refuse tokens that the sequence cannot take.
    fn check(&self, sequence: &Sequence, inputs: &[StepInput]) -> Result<(), InferenceError> {
        if !Arc::ptr_eq(&self.identity, &sequence.decoder) {
            return Err(invalid("the sequence belongs to another decoder".into()));
        }
        if sequence.failed {
            return Err(invalid("the sequence was lost when a step failed".into()));
        }
        if inputs.len() > sequence.capacity - sequence.tokens {
            return Err(invalid(format!(
                "{} more tokens do not fit into a sequence with {} of {} tokens",
                inputs.len(),
                sequence.tokens,
                sequence.capacity
            )));
        }
        inputs
            .iter()
            .try_for_each(|input| check_token(input.token, self.config.vocab_size))
    }

    /// Run one token that [`Self::check`] let through.
    fn run(
        &mut self,
        sequence: &mut Sequence,
        input: StepInput,
        purpose: Purpose,
    ) -> Result<(), InferenceError> {
        let ngram = self.layers.iter().find_map(|layer| layer.ngram.as_ref());
        if let (Some(rows), Some(ngram)) = (&mut self.rows, ngram) {
            write(
                &ngram.embedding,
                rows.look_up(input.token, &sequence.before)?,
            );
        }
        let embedding = self.embedding.row(input.token);
        write(
            &self.streams.values,
            &embedding.repeat(self.config.residual.streams),
        );

        let token_turns: Vec<_> = self.config.rope.turns(input.position).collect();
        let opens_group = sequence
            .tokens
            .is_multiple_of(self.config.sparse_attention.group_size);
        let turns = Turns {
            group: if opens_group {
                token_turns.clone()
            } else {
                sequence.group_turns.clone()
            },
            token: token_turns,
        };
        let mut submitted = false;
        let result = self.context.run(|enc| {
            self.encode(enc, sequence, &turns, purpose)?;
            submitted = true;
            Ok(())
        });
        sequence.failed = submitted && result.is_err();
        result?;

        sequence.tokens += 1;
        sequence.group_turns = turns.group;
        if let Some(rows) = &self.rows {
            rows.remember(input.token, &mut sequence.before);
        }
        Ok(())
    }

    /// The logits and choices of the token that was run last, for its logits.
    fn outcome(&self, sequence: &Sequence) -> DecoderStep {
        let choices = self.layers.iter().map(|layer| LayerChoices {
            groups: match &layer.mixer {
                Mixer::Linear(_) => None,
                Mixer::Sparse(attention) => Some(attention.groups(sequence.tokens)),
            },
            experts: layer.moe.chosen(),
        });
        DecoderStep {
            logits: read(&self.logits, self.config.vocab_size),
            choices: choices.collect(),
        }
    }

    fn encode(
        &self,
        enc: &ComputeCommandEncoderRef,
        sequence: &Sequence,
        turns: &Turns,
        purpose: Purpose,
    ) -> Result<(), InferenceError> {
        let pass = Pass {
            enc,
            kernels: &self.kernels,
            streams: &self.streams,
            tokens: sequence.tokens,
        };
        for (index, (layer, state)) in self.layers.iter().zip(&sequence.layers).enumerate() {
            if let (Some(ngram), Some(kept)) = (&layer.ngram, &state.ngram) {
                ngram.encode(&pass, kept)?;
            }
            // Nothing after the last layer keeps anything, so its output is only for the logits.
            let ends = purpose == Purpose::Context && index + 1 == self.layers.len();
            let mixer = || match (&layer.mixer, &state.mixer) {
                (Mixer::Linear(attention), MixerState::Linear(state)) => {
                    attention.encode(&pass, &self.linear, state)
                }
                (Mixer::Sparse(attention), MixerState::Sparse(state)) if ends => {
                    attention.encode_history(&pass, &self.sparse, state, turns)
                }
                (Mixer::Sparse(attention), MixerState::Sparse(state)) => {
                    attention.encode(&pass, &self.sparse, state, turns, &sequence.scores)
                }
                _ => Err(invalid("the sequence was made for other layers".into())),
            };
            if ends {
                layer.attention.encode_input(&pass)?;
                return mixer();
            }
            layer.attention.encode(&pass, mixer)?;
            layer
                .feed_forward
                .encode(&pass, || layer.moe.encode(&pass, &self.inner))?;
        }
        self.mixer.encode(&pass)?;
        self.kernels
            .q4
            .encode(enc, &self.head, &self.streams.mixed, &self.logits)
    }
}
