//! A forward pass of the text decoder on the CPU, kept as the reference that faster ones are
//! checked against. It favours plain code over speed and takes one token at a time.
//!
//! [`Decoder`] holds every layer. For a checkpoint that does not fit in memory, use
//! [`DecoderEnds`] and [`DecoderLayer`]: load one layer, take the residual streams of every token
//! through it, and drop it before loading the next. The public loaders hold the n-gram table
//! in memory.
//!
//! The integer tensors stored beside the n-gram table are not read. The rows are computed from
//! the configuration.

mod adapter;
mod linear_attention;
mod load;
#[cfg(test)]
#[path = "../../tests/support/margins.rs"]
mod margins;
#[cfg(test)]
#[path = "../../tests/support/metal_decoder.rs"]
pub(crate) mod metal_decoder;
mod moe;
mod ngram_layer;
mod ops;
mod residual;
#[cfg(test)]
mod score;
mod sparse_attention;

use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;

use lattice_compute::forward::cpu::weight_matrix::{CpuWeightStore, WeightMatrix};
use lattice_inference_core::InferenceError;
use lattice_weights::TensorSource;

pub use self::adapter::LoraAdapter;
use self::linear_attention::LinearAttention;
use self::load::Loader;
use self::moe::Moe;
use self::ngram_layer::NgramLayer;
pub use self::ngram_layer::NgramRows;
use self::ops::Linear;
use self::residual::{ResidualBlock, ResidualMixer};
use self::sparse_attention::SparseAttention;
use crate::config::{MixerKind, Qwen4TextConfig};
use crate::tensors::DECODER;

/// One token of a sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepInput {
    /// Token id.
    pub token: u32,
    /// Temporal, height and width position.
    pub position: [usize; 3],
}

impl StepInput {
    /// A text token, whose three positions are the same.
    pub fn text(token: u32, position: usize) -> Self {
        Self {
            token,
            position: [position; 3],
        }
    }
}

/// What one layer selected for one token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerChoices {
    /// Whole token groups the sparse attention read, in order; `None` for linear attention.
    pub groups: Option<Vec<usize>>,
    /// Routed experts, highest router weight first.
    pub experts: Vec<usize>,
}

/// The result of one token.
#[derive(Debug, Clone, PartialEq)]
pub struct DecoderStep {
    /// One score for every token of the vocabulary.
    pub logits: Vec<f32>,
    /// What each layer selected.
    pub choices: Vec<LayerChoices>,
}

fn invalid(message: String) -> InferenceError {
    InferenceError::InvalidInput(message)
}

pub(crate) fn check_token(token: u32, vocab_size: usize) -> Result<(), InferenceError> {
    if (token as usize) < vocab_size {
        return Ok(());
    }
    Err(invalid(format!(
        "token {token} is outside the vocabulary of {vocab_size}"
    )))
}

fn check_streams(streams: &[f32], width: usize) -> Result<(), InferenceError> {
    if streams.len() == width {
        return Ok(());
    }
    Err(invalid(format!(
        "the residual streams hold {} values instead of {width}",
        streams.len()
    )))
}

/// The token embedding, and the mixer and output head after the last layer.
#[derive(Debug)]
pub struct DecoderEnds {
    embedding: WeightMatrix,
    output: Readout,
    vocab_size: usize,
    hidden: usize,
    streams: usize,
}

// Keeping the two vocabulary matrices separate lets a layer-wise pass release
// the input weights before any layer and load the head only after the last.
fn load_embedding(
    loader: &mut Loader<'_>,
    config: &Qwen4TextConfig,
) -> Result<WeightMatrix, InferenceError> {
    loader.matrix(
        &format!("{DECODER}.embed_tokens.weight"),
        &[config.vocab_size, config.hidden_size],
    )
}

fn embed_into(embedding: &WeightMatrix, token: u32, hidden: usize, streams: &mut [f32]) {
    let (first, rest) = streams.split_at_mut(hidden);
    embedding.copy_row_into(token as usize, first);
    for stream in rest.chunks_exact_mut(hidden) {
        stream.copy_from_slice(first);
    }
}

#[derive(Debug)]
struct Readout {
    mixer: ResidualMixer,
    head: Linear,
}

impl Readout {
    fn load(loader: &mut Loader<'_>, config: &Qwen4TextConfig) -> Result<Self, InferenceError> {
        Ok(Self {
            mixer: ResidualMixer::load(
                loader,
                &format!("{DECODER}.hyper_connection_mixer"),
                config,
            )?,
            head: loader.linear("lm_head.weight", config.vocab_size, config.hidden_size)?,
        })
    }

    fn logits_into(&self, streams: &[f32], logits: &mut [f32]) {
        self.head.apply_into(&self.mixer.mix(streams), logits);
    }
}

impl DecoderEnds {
    /// Load the tensors outside the layers.
    ///
    /// # Errors
    ///
    /// Returns an error if a tensor cannot be read or has another shape than the configuration
    /// gives it.
    pub fn load(
        config: &Qwen4TextConfig,
        source: &mut dyn TensorSource,
        store: CpuWeightStore,
    ) -> Result<Self, InferenceError> {
        let mut loader = Loader::new(config, source, store);
        Ok(Self {
            embedding: load_embedding(&mut loader, config)?,
            output: Readout::load(&mut loader, config)?,
            vocab_size: config.vocab_size,
            hidden: config.hidden_size,
            streams: config.residual.streams,
        })
    }

    /// The residual streams that enter the first layer: one copy of the embedding in each.
    ///
    /// # Errors
    ///
    /// Returns an error if the token is outside the vocabulary.
    pub fn embed(&self, token: u32) -> Result<Vec<f32>, InferenceError> {
        check_token(token, self.vocab_size)?;
        let mut streams = vec![0.0; self.hidden * self.streams];
        embed_into(&self.embedding, token, self.hidden, &mut streams);
        Ok(streams)
    }

    /// Score every token of the vocabulary from the residual streams after the last layer.
    ///
    /// # Errors
    ///
    /// Returns an error if the streams do not have the configured width.
    pub fn logits(&self, streams: &[f32]) -> Result<Vec<f32>, InferenceError> {
        check_streams(streams, self.hidden * self.streams)?;
        let mut logits = vec![0.0; self.vocab_size];
        self.output.logits_into(streams, &mut logits);
        Ok(logits)
    }
}

#[derive(Debug)]
enum Mixer {
    Linear(Box<LinearAttention>),
    Sparse(Box<SparseAttention>),
}

impl Mixer {
    fn step(&mut self, input: &[f32], position: [usize; 3]) -> (Vec<f32>, Option<Vec<usize>>) {
        match self {
            Self::Linear(attention) => (attention.step(input), None),
            Self::Sparse(attention) => {
                let (output, groups) = attention.step(input, position);
                (output, Some(groups))
            }
        }
    }
}

/// One decoder layer and its state for the sequence it is running.
#[derive(Debug)]
pub struct DecoderLayer {
    ngram: Option<NgramLayer>,
    attention: ResidualBlock,
    mixer: Mixer,
    feed_forward: ResidualBlock,
    moe: Moe,
    vocab_size: usize,
    width: usize,
}

/// A file and the path it was opened under.
pub(crate) type Opened = Result<(File, PathBuf), InferenceError>;

/// Files containing the BF16 n-gram shards of the same immutable checkpoint as the layer.
pub(crate) struct NgramFiles<'a> {
    /// Opens one of the files.
    pub(crate) open: Box<dyn Fn(&str) -> Opened + 'a>,
    pub(crate) weight_map: &'a HashMap<String, String>,
}

impl DecoderLayer {
    /// Load layer `index`, counted from zero.
    ///
    /// # Errors
    ///
    /// Returns an error if the decoder has no such layer, or if a tensor cannot be read or has
    /// another shape than the configuration gives it.
    pub fn load(
        config: &Qwen4TextConfig,
        index: usize,
        source: &mut dyn TensorSource,
        store: CpuWeightStore,
    ) -> Result<Self, InferenceError> {
        Self::load_for_scoring(config, index, source, store, None)
    }

    /// Only the n-gram table may be external. Validate the complete checkpoint before scoring.
    /// Reads check the selected rows and leave the sequence and streams intact on failure.
    pub(crate) fn load_for_scoring(
        config: &Qwen4TextConfig,
        index: usize,
        source: &mut dyn TensorSource,
        store: CpuWeightStore,
        files: Option<NgramFiles<'_>>,
    ) -> Result<Self, InferenceError> {
        Self::load_with(config, index, source, store, files, None)
    }

    fn load_with(
        config: &Qwen4TextConfig,
        index: usize,
        source: &mut dyn TensorSource,
        store: CpuWeightStore,
        files: Option<NgramFiles<'_>>,
        adapter: Option<&LoraAdapter<'_>>,
    ) -> Result<Self, InferenceError> {
        let Some(kind) = config.layers.get(index) else {
            return Err(invalid(format!(
                "layer {index} does not exist in a decoder of {} layers",
                config.layers.len()
            )));
        };
        let mut loader = Loader::new(config, source, store);
        loader.adapter = adapter;
        let loader = &mut loader;
        let name = |part: &str| format!("{DECODER}.layers.{index}.{part}");
        let ngram = match &config.ngram {
            Some(ngram) if ngram.layer == index => NgramRows::open(loader, config, files)?
                .map(|rows| NgramLayer::load(loader, &name("ple"), ngram, config, rows))
                .transpose()?,
            _ => None,
        };
        let mixer = match kind {
            MixerKind::LinearAttention => Mixer::Linear(Box::new(LinearAttention::load(
                loader,
                &name("linear_attn"),
                config,
            )?)),
            MixerKind::SparseAttention => Mixer::Sparse(Box::new(SparseAttention::load(
                loader,
                &name("self_attn"),
                config,
            )?)),
        };
        Ok(Self {
            ngram,
            attention: ResidualBlock::load(loader, &name("attn_hyper_connection"), config)?,
            mixer,
            feed_forward: ResidualBlock::load(loader, &name("mlp_hyper_connection"), config)?,
            moe: Moe::load(loader, &name("mlp"), config)?,
            vocab_size: config.vocab_size,
            width: config.residual_width(),
        })
    }

    /// Forget the running sequence.
    pub fn reset(&mut self) {
        if let Some(ngram) = &mut self.ngram {
            ngram.reset();
        }
        match &mut self.mixer {
            Mixer::Linear(attention) => attention.reset(),
            Mixer::Sparse(attention) => attention.reset(),
        }
    }

    /// Take the residual streams of the next token of the sequence through the layer, in place.
    ///
    /// # Errors
    ///
    /// Returns an error, leaving the layer and the streams unchanged, if the streams do not have
    /// the configured width or the token is outside the vocabulary.
    pub fn step(
        &mut self,
        streams: &mut [f32],
        input: StepInput,
    ) -> Result<LayerChoices, InferenceError> {
        check_streams(streams, self.width)?;
        check_token(input.token, self.vocab_size)?;
        if let Some(ngram) = &mut self.ngram {
            ngram.step(streams, input.token)?;
        }
        let groups = self
            .attention
            .run(streams, |mixed| self.mixer.step(mixed, input.position));
        let experts = self
            .feed_forward
            .run(streams, |mixed| self.moe.apply(mixed));
        Ok(LayerChoices { groups, experts })
    }
}

/// The whole text decoder and its state for the sequence it is running.
#[derive(Debug)]
pub struct Decoder {
    ends: DecoderEnds,
    layers: Vec<DecoderLayer>,
}

impl Decoder {
    /// Load every tensor of the text decoder.
    ///
    /// # Errors
    ///
    /// Returns an error if a tensor cannot be read or has another shape than the configuration
    /// gives it.
    pub fn load(
        config: &Qwen4TextConfig,
        source: &mut dyn TensorSource,
        store: CpuWeightStore,
    ) -> Result<Self, InferenceError> {
        Self::load_with(config, source, store, None)
    }

    fn load_with(
        config: &Qwen4TextConfig,
        source: &mut dyn TensorSource,
        store: CpuWeightStore,
        adapter: Option<&LoraAdapter<'_>>,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            ends: DecoderEnds::load(config, source, store)?,
            layers: (0..config.layers.len())
                .map(|index| DecoderLayer::load_with(config, index, source, store, None, adapter))
                .collect::<Result<_, _>>()?,
        })
    }

    /// Forget the running sequence.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
    }

    /// Run the next token of the sequence.
    ///
    /// # Errors
    ///
    /// Returns an error, leaving the sequence unchanged, if the token is outside the vocabulary.
    pub fn step(&mut self, input: StepInput) -> Result<DecoderStep, InferenceError> {
        let mut streams = self.ends.embed(input.token)?;
        let choices = self
            .layers
            .iter_mut()
            .map(|layer| layer.step(&mut streams, input))
            .collect::<Result<_, _>>()?;
        Ok(DecoderStep {
            logits: self.ends.logits(&streams)?,
            choices,
        })
    }
}
