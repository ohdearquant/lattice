//! The whole decoder.
//!
//! A [`Decoder`] holds the weights and the vectors of the current tokens. A [`Sequence`] holds what
//! one conversation keeps, so one decoder can run several of them in turn.

use std::sync::Arc;

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::add::AddKernel;
use lattice_metal_runtime::attention::run::{Ring, RunAttention, RunOptions, RunQuery};
use lattice_metal_runtime::attention::{AttentionSizes, HistoryFormat, HistoryStore};
use lattice_metal_runtime::context::{self, floats};
use lattice_metal_runtime::experts::{
    ChosenExpert, ExpertBatch, ExpertLayer, ExpertOutput, ExpertRoute, ExpertVectors,
    GroupedSquaredExperts, SlotMatrices, SquaredBank, SquaredExpertKernels, SquaredExperts,
};
use lattice_metal_runtime::half::HalfGemmQ4;
use lattice_metal_runtime::norm::{GroupNorm, NormScale};
use lattice_metal_runtime::{At, compile_library, concat_msl, msl};
use metal::{Buffer, ComputeCommandEncoderRef, Device, MTLGPUFamily};

use self::prompt::Prompt;
use super::weights::{Embedding, MetalWeights, Projection, check_device, finite, upload};
use super::{Block, Result, Rows, State, Workspace, invalid};
use crate::{LayerKind, NemotronHConfig};

mod prompt;

/// What the attention and the experts need besides the kernels of the Mamba blocks.
const SOURCE: &str = concat_msl!(
    msl::GEMV_Q4,
    msl::EXPERTS,
    msl::BIASED_ROUTE,
    msl::SQUARED_EXPERTS,
    msl::CHOSEN_ATTENTION,
    msl::RUN_ATTENTION,
    msl::GEMV_DENSE,
    msl::VECTOR_ADD,
);
const GROUPED: &str = concat_msl!(SOURCE, msl::GEMM, msl::GROUPED_EXPERTS);

struct Kernels {
    experts: SquaredExpertKernels,
    /// The experts of many tokens at once, where the GPU can run them.
    grouped: Option<GroupedSquaredExperts>,
    /// Whether the experts of long prompts round their factors, on GPUs with matrix units.
    rounds: bool,
    attention: RunAttention,
    store: HistoryStore,
    copy: HistoryStore,
    add: AddKernel,
}

impl Kernels {
    fn new(
        device: &Device,
        config: &NemotronHConfig,
        format: HistoryFormat,
        round: bool,
    ) -> Result<Self> {
        let error = InferenceError::Inference;
        let c = &config.raw;
        let group = device.supports_family(MTLGPUFamily::Apple7)
            && c.n_routed_experts <= 256
            && c.num_experts_per_tok <= 8;
        let library = &compile_library(device, if group { GROUPED } else { SOURCE }, error)?;
        let half = if group && round {
            HalfGemmQ4::new(device, error)?
        } else {
            None
        };
        let grouped = if group {
            let experts = GroupedSquaredExperts::new(device, library, error)?;
            Some(match &half {
                Some(half) => experts.with_half(device, half, error)?,
                None => experts,
            })
        } else {
            None
        };
        let sizes = AttentionSizes {
            heads: c.num_attention_heads,
            key_heads: c.num_key_value_heads,
            width: c.head_dim,
            scale: (c.head_dim as f32).sqrt().recip(),
        };
        let options = RunOptions {
            format,
            bias: false,
            sink: false,
        };
        Ok(Self {
            experts: SquaredExpertKernels::new(device, library, error)?,
            grouped,
            rounds: half.is_some(),
            attention: RunAttention::new(device, library, sizes, options, error)?,
            store: HistoryStore::new(device, library, format, error)?,
            copy: HistoryStore::new(device, library, HistoryFormat::F32, error)?,
            add: AddKernel::new(device, library, error)?,
        })
    }
}

/// Attention to every token so far. The model has no position embedding.
struct Attention {
    query: Projection,
    key: Projection,
    value: Projection,
    output: Projection,
}

impl Attention {
    fn load(
        device_id: u64,
        config: &NemotronHConfig,
        layer: usize,
        weights: &mut dyn MetalWeights,
    ) -> Result<Self> {
        let (stored, queries) = (stored_values(config), query_values(config));
        let hidden = config.hidden_size();
        let mut projection = |part: &str, [rows, columns]: [usize; 2]| {
            let name = format!("backbone.layers.{layer}.mixer.{part}_proj.weight");
            weights
                .matrix(&name, [rows, columns])?
                .view(device_id, 0, rows, columns)
        };
        Ok(Self {
            query: projection("q", [queries, hidden])?,
            key: projection("k", [stored, hidden])?,
            value: projection("v", [stored, hidden])?,
            output: projection("o", [hidden, queries])?,
        })
    }
}

/// Keys of one token in one layer, and as many values.
fn stored_values(config: &NemotronHConfig) -> usize {
    config.raw.num_key_value_heads * config.raw.head_dim
}

/// Queries of one token in one layer.
fn query_values(config: &NemotronHConfig) -> usize {
    config.raw.num_attention_heads * config.raw.head_dim
}

/// The experts that a token chooses, and the one that all of them share.
struct Moe {
    routed: ExpertLayer<SquaredExperts>,
    /// The two matrices of the shared expert.
    shared: [Projection; 2],
    /// The choice of the latest token that ran alone.
    route: ExpertRoute,
}

impl Moe {
    /// With `round`, the grouped products may round weights that have a value in half precision.
    fn load(
        device: &Device,
        config: &NemotronHConfig,
        layer: usize,
        weights: &mut dyn MetalWeights,
        round: bool,
    ) -> Result<Self> {
        let (c, hidden) = (&config.raw, config.hidden_size());
        let device_id = device.registry_id();
        let prefix = format!("backbone.layers.{layer}.mixer");
        let mut side = |part: &str, shape| -> Result<SlotMatrices> {
            let name = |expert| format!("{prefix}.experts.{expert}.{part}_proj.weight");
            let names: Vec<_> = (0..c.n_routed_experts).map(name).collect();
            let slots = weights.slots(&names, shape)?;
            check_device(&slots.buffer, device_id)?;
            Ok(slots)
        };
        let width = c.moe_intermediate_size;
        let (up, down) = (side("up", [width, hidden])?, side("down", [hidden, width])?);
        let mut routed = SquaredBank::new([hidden, width], c.n_routed_experts, up, down)?;
        if round {
            // SAFETY: a source hands out buffers that nothing writes any more.
            unsafe { routed.round_weights() }?;
        }
        let width = c.moe_shared_expert_intermediate_size;
        let mut side = |part: &str, [rows, columns]: [usize; 2]| {
            let name = format!("{prefix}.shared_experts.{part}_proj.weight");
            weights
                .matrix(&name, [rows, columns])?
                .view(device_id, 0, rows, columns)
        };
        let shared = [side("up", [width, hidden])?, side("down", [hidden, width])?];

        let shape = [c.n_routed_experts, hidden];
        let router = weights
            .matrix(&format!("{prefix}.gate.weight"), shape)?
            .router(device_id, shape)?;
        let name = format!("{prefix}.gate.e_score_correction_bias");
        let bias = finite(weights, &name, &[c.n_routed_experts])?;
        let (chosen, scale) = (c.num_experts_per_tok, c.routed_scaling_factor);
        Ok(Self {
            routed: ExpertLayer::squared(device, routed, router, chosen, &bias, scale)?,
            shared,
            route: ExpertRoute::new(device, chosen)?,
        })
    }
}

enum Mixer {
    Mamba(Box<Block>),
    Attention(Box<Attention>),
    Moe(Box<Moe>),
}

struct Layer {
    norm: GroupNorm,
    mixer: Mixer,
}

/// What one layer keeps of a sequence.
enum History {
    Mamba(State),
    /// Keys and values, `[capacity, key heads, head width]` each.
    Attention([Buffer; 2]),
    Nothing,
}

/// Vectors of the tokens that run together. The input and output of a mixer are in [`Rows`].
struct Vectors {
    hidden: Buffer,
    query: Buffer,
    /// Keys or values before they are stored.
    projected: Buffer,
    heads: Buffer,
    experts: Buffer,
}

impl Vectors {
    /// Room for `count` tokens, with `experts` values between the matrices of the experts.
    fn new(
        device: &Device,
        config: &NemotronHConfig,
        count: usize,
        experts: usize,
    ) -> Result<Self> {
        let new = |label, size| floats(device, label, &[count, size]);
        let queries = query_values(config);
        Ok(Self {
            hidden: new("hidden state", config.hidden_size())?,
            query: new("attention queries", queries)?,
            projected: new("keys or values", stored_values(config))?,
            heads: new("attention heads", queries)?,
            experts: floats(device, "expert products", &[experts])?,
        })
    }
}

/// `count` tokens on their way through the layers, after `tokens` others of the sequence.
#[derive(Clone, Copy)]
struct Pass<'a> {
    enc: &'a ComputeCommandEncoderRef,
    rows: &'a Rows,
    vectors: &'a Vectors,
    tokens: usize,
    count: usize,
}

/// Which token has the latest logits, and with them the choices of its experts.
#[derive(Clone, Copy)]
enum Latest {
    /// None since the last failure.
    Nothing,
    /// One that ran alone.
    Single,
    /// A row of the prompt.
    Row(usize),
}

/// The decoder with all its weights in GPU memory.
pub struct Decoder {
    workspace: Workspace,
    kernels: Kernels,
    embedding: Embedding,
    layers: Vec<Layer>,
    norm: GroupNorm,
    head: Projection,
    /// Those of a token that runs alone.
    vectors: Vectors,
    /// Attention runs one query at a time.
    parts: Buffer,
    logits: Buffer,
    /// Room for the longest part of a prompt so far.
    prompt: Option<Prompt>,
    latest: Latest,
}

/// What one sequence keeps between its tokens.
pub struct Sequence {
    decoder: Arc<()>,
    capacity: usize,
    tokens: usize,
    failed: bool,
    layers: Vec<History>,
}

impl Sequence {
    /// Tokens run so far.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Start over with an empty sequence, also after a failed step.
    pub fn reset(&mut self) {
        // Keys and values are read only as far as the count of tokens reaches.
        for layer in &mut self.layers {
            if let History::Mamba(state) = layer {
                state.reset();
            }
        }
        self.tokens = 0;
        self.failed = false;
    }

    fn advance(&mut self, count: usize) {
        self.tokens += count;
        for layer in &mut self.layers {
            if let History::Mamba(state) = layer {
                state.tokens = self.tokens;
            }
        }
    }
}

impl Decoder {
    /// Load the decoder onto `device`. `format` is the format of the keys and values that a
    /// sequence keeps.
    ///
    /// # Errors
    ///
    /// Refuses a model that first chooses among groups of experts, a router or an embedding that
    /// is not in BF16, sizes that the kernels do not support and small weights that are not finite.
    /// Reports the errors of the source and of the device.
    pub fn load(
        device: &Device,
        config: &NemotronHConfig,
        format: HistoryFormat,
        weights: &mut dyn MetalWeights,
    ) -> Result<Self> {
        Self::with_rounding(device, config, format, weights, true)
    }

    /// Without `round`, the expert products of prompts stay in 32-bit floats on every GPU.
    pub(crate) fn with_rounding(
        device: &Device,
        config: &NemotronHConfig,
        format: HistoryFormat,
        weights: &mut dyn MetalWeights,
        round: bool,
    ) -> Result<Self> {
        let c = &config.raw;
        if c.topk_group != c.n_group {
            return Err(invalid("a choice among groups of experts is not supported"));
        }
        let workspace = Workspace::new(device, config, 1)?;
        let kernels = Kernels::new(device, config, format, round)?;
        let device_id = device.registry_id();
        let (vocab, hidden) = (config.vocab_size(), config.hidden_size());
        let norm = |weights: &mut dyn MetalWeights, name: &str| {
            let weight = upload(device, name, &finite(weights, name, &[hidden])?)?;
            let (scale, epsilon) = (NormScale::Direct, c.layer_norm_epsilon);
            GroupNorm::with_scale(scale, Some(&weight), [1, hidden], epsilon)
        };
        let mut layers = Vec::with_capacity(config.layers().len());
        for (index, kind) in config.layers().iter().enumerate() {
            let norm = norm(weights, &format!("backbone.layers.{index}.norm.weight"))?;
            let mixer = match kind {
                LayerKind::Mamba => Mixer::Mamba(Box::new(workspace.load(index, weights)?)),
                LayerKind::Attention => {
                    let attention = Attention::load(device_id, config, index, weights)?;
                    Mixer::Attention(Box::new(attention))
                }
                LayerKind::Moe => {
                    let rounds = kernels.rounds;
                    Mixer::Moe(Box::new(Moe::load(device, config, index, weights, rounds)?))
                }
            };
            layers.push(Layer { norm, mixer });
        }
        // First the products of the shared expert and its output, then the scores of the others, and
        // then the products of the chosen ones.
        let inner = (c.num_experts_per_tok * c.moe_intermediate_size)
            .max(c.moe_shared_expert_intermediate_size + hidden)
            .max(c.n_routed_experts);
        let parts = kernels
            .attention
            .part_values(config.max_position_embeddings())?;
        let embedding = weights.matrix("backbone.embeddings.weight", [vocab, hidden])?;
        Ok(Self {
            embedding: Embedding::new(embedding, device_id, [vocab, hidden])?,
            layers,
            norm: norm(weights, "backbone.norm_f.weight")?,
            head: weights
                .matrix("lm_head.weight", [vocab, hidden])?
                .view(device_id, 0, vocab, hidden)?,
            vectors: Vectors::new(device, config, 1, inner)?,
            parts: floats(device, "attention parts", &[parts])?,
            logits: floats(device, "logits", &[vocab])?,
            workspace,
            kernels,
            prompt: None,
            latest: Latest::Nothing,
        })
    }

    /// An empty sequence with room for `capacity` tokens.
    ///
    /// # Errors
    ///
    /// Refuses no room or more than the context window of the model, and reports allocation
    /// failures.
    pub fn sequence(&self, capacity: usize) -> Result<Sequence> {
        let config = &self.workspace.config;
        if !(1..=config.max_position_embeddings()).contains(&capacity) {
            return Err(invalid("a sequence needs room for 1 token to the window"));
        }
        let device = &self.workspace.context.device;
        // The width of a head is a multiple of four, so this is exact in both formats.
        let words = stored_values(config) * self.kernels.store.format().bytes() / 4;
        let history = |label| floats(device, label, &[capacity, words]);
        let layers = self.layers.iter().map(|layer| {
            Ok(match &layer.mixer {
                Mixer::Mamba(block) => History::Mamba(self.workspace.state(block)?),
                Mixer::Attention(_) => History::Attention([history("keys")?, history("values")?]),
                Mixer::Moe(_) => History::Nothing,
            })
        });
        Ok(Sequence {
            decoder: Arc::clone(&self.workspace.identity),
            capacity,
            tokens: 0,
            failed: false,
            layers: layers.collect::<Result<_>>()?,
        })
    }

    /// Run one token and borrow the logits of the next.
    ///
    /// # Errors
    ///
    /// As for [`prefill`](Self::prefill).
    pub fn step(&mut self, sequence: &mut Sequence, token: u32) -> Result<&[f32]> {
        self.prefill(sequence, &[token])
    }

    /// Run one or more tokens and borrow the logits after the last one.
    ///
    /// Tokens that run together give nearly the same values as tokens that run one by one: sums are
    /// rounded in another order, and from 256 tokens on, GPUs with matrix units round the factors of
    /// the expert products to half precision.
    ///
    /// # Errors
    ///
    /// Refuses a sequence of another decoder, no token, more tokens than the sequence has room for
    /// and a token outside the vocabulary without changing the sequence. A failed command or a
    /// value that is not finite leaves a sequence that must be [reset](Sequence::reset). After any
    /// other error the sequence holds the tokens that it [counts](Sequence::tokens).
    pub fn prefill(&mut self, sequence: &mut Sequence, tokens: &[u32]) -> Result<&[f32]> {
        self.check(sequence, tokens)?;
        self.latest = Latest::Nothing;
        let mut latest = Latest::Nothing;
        let mut blocks = tokens.chunks(prompt::BLOCK);
        while let Some(block) = blocks.next() {
            let last = blocks.len() == 0;
            if self.kernels.grouped.is_some() && block.len() >= prompt::MIN_ROWS {
                self.group(sequence, block, last)?;
                latest = Latest::Row(block.len() - 1);
                continue;
            }
            for (i, token) in block.iter().enumerate() {
                let logits = last && i + 1 == block.len();
                self.run(sequence, std::slice::from_ref(token), logits, None)?;
            }
            latest = Latest::Single;
        }
        self.latest = latest;
        // SAFETY: the buffer comes from `floats` with this many values and the GPU is done with
        // it. Its next use requires a new exclusive borrow.
        Ok(unsafe { values(&self.logits, self.workspace.config.vocab_size()) })
    }

    fn check(&self, sequence: &Sequence, tokens: &[u32]) -> Result<()> {
        if !Arc::ptr_eq(&self.workspace.identity, &sequence.decoder) {
            return Err(invalid("sequence belongs to another decoder"));
        }
        if sequence.failed {
            return Err(invalid("reset the failed sequence first"));
        }
        if tokens.is_empty() {
            return Err(invalid("no tokens to run"));
        }
        if tokens.len() > sequence.capacity - sequence.tokens {
            return Err(invalid("the sequence is full"));
        }
        let vocab = self.workspace.config.vocab_size();
        if tokens.iter().any(|&token| token as usize >= vocab) {
            return Err(invalid("token outside vocabulary"));
        }
        Ok(())
    }

    /// Run checked tokens together. More than one needs `prompt`.
    fn run(
        &mut self,
        sequence: &mut Sequence,
        tokens: &[u32],
        logits: bool,
        mut prompt: Option<&mut Prompt>,
    ) -> Result<()> {
        let config = &self.workspace.config;
        let (count, width) = (tokens.len(), config.hidden_size());
        let vectors = prompt.as_ref().map_or(&self.vectors, |p| &p.vectors);
        for (i, &token) in tokens.iter().enumerate() {
            let row = self.embedding.row(token as usize);
            // SAFETY: a private shared buffer. Exclusive access to the decoder rules out another
            // step, and every earlier command has finished.
            unsafe { context::write_at(&vectors.hidden, i * width, &row) };
        }
        let mut submitted = false;
        let result = match prompt.as_deref_mut() {
            Some(prompt) => self.encode_rows(sequence, prompt, count, logits, &mut submitted),
            None => {
                let encode = |enc: &_, ()| self.encode_one(enc, sequence, logits);
                let parts = std::iter::once(());
                self.workspace
                    .context
                    .run_parts(parts, &mut submitted, encode)
            }
        };
        sequence.failed = submitted;
        result?;
        if let Some(prompt) = &prompt {
            prompt.check(count)?;
        }
        // A value that is not finite anywhere in the model reaches the hidden state through the
        // sum of the layers, and the logits through the hidden state.
        let hidden = &prompt.map_or(&self.vectors, |p| &p.vectors).hidden;
        let results = [
            Some((hidden, count * width)),
            logits.then(|| (&self.logits, config.vocab_size())),
        ];
        for (buffer, len) in results.into_iter().flatten() {
            // SAFETY: both buffers come from `floats` with at least this many values, and the
            // GPU is done with them.
            let all = unsafe { values(buffer, len) };
            if !all.iter().fold(true, |all, x| all & x.is_finite()) {
                return Err(InferenceError::Inference(
                    "Nemotron-H Metal: non-finite values".into(),
                ));
            }
        }
        sequence.failed = false;
        sequence.advance(count);
        Ok(())
    }

    /// The experts of the token before the latest logits, best first, for each layer that has any.
    ///
    /// # Errors
    ///
    /// Returns an error before the first token and after a run that failed. A refused call keeps
    /// the choices, as it keeps the logits.
    pub fn experts(&self) -> Result<Vec<Vec<ChosenExpert>>> {
        if matches!(self.latest, Latest::Nothing) {
            return Err(invalid("no token has run"));
        }
        let mut all = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let Mixer::Moe(moe) = &layer.mixer else {
                continue;
            };
            let batch = self.prompt.as_ref().and_then(|p| p.batch(index));
            all.push(match (self.latest, batch) {
                (Latest::Row(row), Some(batch)) => batch.read(row)?,
                // The last layer runs alone for the last row of a prompt.
                _ => moe.route.read(),
            });
        }
        Ok(all)
    }

    /// The layers that every token has to run for the ones after it. The last layer keeps nothing
    /// of a token if it holds experts.
    fn kept_layers(&self) -> usize {
        let ends_with_experts =
            matches!(self.layers.last(), Some(layer) if matches!(layer.mixer, Mixer::Moe(_)));
        self.layers.len() - usize::from(ends_with_experts)
    }

    fn encode_one(
        &self,
        enc: &ComputeCommandEncoderRef,
        sequence: &Sequence,
        logits: bool,
    ) -> Result<()> {
        let pass = Pass {
            enc,
            rows: &self.workspace.rows,
            vectors: &self.vectors,
            tokens: sequence.tokens,
            count: 1,
        };
        for index in 0..self.kept_layers() {
            self.encode_layer(pass, sequence, index, None)?;
        }
        if logits {
            self.finish(pass, sequence)?;
        }
        Ok(())
    }

    /// The logits of a single token that has run the layers which keep something.
    fn finish(&self, pass: Pass<'_>, sequence: &Sequence) -> Result<()> {
        for index in self.kept_layers()..self.layers.len() {
            self.encode_layer(pass, sequence, index, None)?;
        }
        let (kernels, io) = (&self.workspace.kernels, &pass.rows.io);
        kernels
            .norm
            .encode(pass.enc, &self.norm, &pass.vectors.hidden, io)?;
        self.head.encode(pass.enc, kernels, io, &self.logits, 1)
    }

    /// Add the output of a layer to the hidden state. Experts of more than one token need `batch`.
    fn encode_layer(
        &self,
        pass: Pass<'_>,
        sequence: &Sequence,
        index: usize,
        batch: Option<&mut ExpertBatch>,
    ) -> Result<()> {
        let (workspace, layer) = (&self.workspace, &self.layers[index]);
        let (enc, count) = (pass.enc, pass.count);
        let (hidden, io) = (&pass.vectors.hidden, &pass.rows.io);
        let norm = &workspace.kernels.norm;
        norm.encode_rows(enc, &layer.norm, count, hidden, io)?;
        match (&layer.mixer, &sequence.layers[index]) {
            (Mixer::Mamba(block), History::Mamba(state)) => {
                workspace.encode(enc, block, state, pass.rows, count)?;
            }
            (Mixer::Attention(attention), History::Attention(history)) => {
                self.attend(pass, attention, history, sequence.capacity)?;
            }
            (Mixer::Moe(moe), History::Nothing) => return self.encode_experts(pass, moe, batch),
            _ => return Err(invalid("a history belongs to another kind of layer")),
        }
        let values = count * workspace.config.hidden_size();
        self.kernels.add.encode(enc, hidden, io, values)
    }

    /// The experts add their outputs to the hidden state themselves.
    fn encode_experts(
        &self,
        pass: Pass<'_>,
        moe: &Moe,
        batch: Option<&mut ExpertBatch>,
    ) -> Result<()> {
        let (enc, count, kernels) = (pass.enc, pass.count, &self.kernels);
        let (hidden, inner) = (&pass.vectors.hidden, &pass.vectors.experts);
        let config = &self.workspace.config;
        let [up, down] = &moe.shared;
        let values = count * config.raw.moe_shared_expert_intermediate_size;
        // The output of the shared expert follows its products.
        let output = At {
            buffer: inner,
            offset: 4 * values as u64,
        };
        self.product(pass, up, &pass.rows.io, inner)?;
        kernels.experts.encode_square(enc, inner, values)?;
        self.product(pass, down, inner, output)?;
        let sums = count * config.hidden_size();
        kernels.add.encode(enc, hidden, output, sums)?;

        let vectors = ExpertVectors {
            input: &pass.rows.io,
            inner,
            output: hidden,
        };
        let add = ExpertOutput::Add;
        match (batch, &kernels.grouped) {
            (Some(batch), Some(grouped)) => {
                grouped.encode(enc, &moe.routed, batch, vectors, add, count)
            }
            _ if count == 1 => {
                let experts = &kernels.experts;
                experts.encode_layer(enc, &moe.routed, &moe.route, vectors, add)
            }
            _ => Err(invalid("no room for the experts of a prompt")),
        }
    }

    fn product<'a>(
        &self,
        pass: Pass<'_>,
        matrix: &Projection,
        input: &'a Buffer,
        output: impl Into<At<'a>>,
    ) -> Result<()> {
        matrix.encode(pass.enc, &self.workspace.kernels, input, output, pass.count)
    }

    fn attend(
        &self,
        pass: Pass<'_>,
        attention: &Attention,
        [keys, values]: &[Buffer; 2],
        capacity: usize,
    ) -> Result<()> {
        let (enc, vectors, io) = (pass.enc, pass.vectors, &pass.rows.io);
        let (store, config) = (&self.kernels.store, &self.workspace.config);
        let stored = stored_values(config);
        self.product(pass, &attention.query, io, &vectors.query)?;
        for (projection, history) in [(&attention.key, keys), (&attention.value, values)] {
            self.product(pass, projection, io, &vectors.projected)?;
            let place = At {
                buffer: history,
                offset: (pass.tokens * stored * store.format().bytes()) as u64,
            };
            let rows = pass.count * stored;
            store.encode(enc, (&vectors.projected).into(), rows, place)?;
        }
        for row in 0..pass.count {
            let offset = (row * query_values(config) * 4) as u64;
            let at = |buffer| At { buffer, offset };
            self.kernels.attention.encode(
                enc,
                Ring {
                    keys: keys.into(),
                    values: values.into(),
                    capacity,
                },
                0..pass.tokens + row + 1,
                RunQuery {
                    queries: at(&vectors.query),
                    bias: None,
                    sink: None,
                    parts: (&self.parts).into(),
                    output: at(&vectors.heads),
                },
            )?;
        }
        self.product(pass, &attention.output, &vectors.heads, io)
    }
}

/// The first `len` values of a buffer.
///
/// # Safety
///
/// The buffer must come from [`floats`] with at least `len` values, and no command or other thread
/// may write it while the result lives.
unsafe fn values(buffer: &Buffer, len: usize) -> &[f32] {
    // SAFETY: shared, aligned memory of this length that nothing writes, as the caller vouches.
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<f32>(), len) }
}
