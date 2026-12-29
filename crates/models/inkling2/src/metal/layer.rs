//! One stored layer: its weights, what a sequence keeps of each run of it, and its kernels in
//! order.

use lattice_arch::inkling2_config::{AttentionSpan, Inkling2TextConfig};
use lattice_inference_core::InferenceError;
use lattice_metal_runtime::attention::run::{
    DistanceBias, Ring, RunAttention, RunOptions, RunQuery,
};
use lattice_metal_runtime::attention::{AttentionSizes, HistoryFormat};
use lattice_metal_runtime::context::floats;
use lattice_metal_runtime::conv::CausalConv;
use lattice_metal_runtime::dense::DenseMatrix;
use lattice_metal_runtime::experts::{
    CappedExperts, ExpertLayer, ExpertOutput, ExpertRoute, ExpertVectors,
};
use lattice_metal_runtime::norm::{GroupNorm, NormScale};
use lattice_metal_runtime::{At, elements};
use metal::{Buffer, ComputeCommandEncoderRef, Device, Library};

use super::kernels::{BiasParams, ClipParams, Kernels, count, runtime};
use super::plan::{Application, Plan};
use super::weights::Loader;
use super::{at, invalid};
use crate::ops::{MIXTURE_NORM_EPS, log_scale};
use crate::weights::{AttentionWeights, KvConvolution, LayerWeights, MessageGateWeights};

/// What the attention of all layers with the same span has in common.
pub(super) struct Span {
    queries: usize,
    keys: usize,
    width: usize,
    /// Distances with a bias.
    extent: usize,
    /// Positions that a token sees, its own among them. Without a window it sees all.
    window: Option<usize>,
    kernel: RunAttention,
    /// The norm of a key head, without a weight.
    norm: GroupNorm,
}

impl Span {
    pub(super) fn new(
        device: &Device,
        library: &Library,
        config: &Inkling2TextConfig,
        span: AttentionSpan,
        format: HistoryFormat,
    ) -> Result<Self, InferenceError> {
        let heads = config.heads(span);
        let (queries, keys, width) = (
            heads.num_attention_heads,
            heads.num_key_value_heads,
            heads.head_dim,
        );
        let extent = config.relative_extent(span);
        elements("distance bias", queries, extent, invalid)?;
        let sizes = AttentionSizes {
            heads: queries,
            key_heads: keys,
            width,
            scale: (width as f64).powf(-0.5) as f32,
        };
        let options = RunOptions {
            format,
            bias: true,
            sink: true,
        };
        Ok(Self {
            queries,
            keys,
            width,
            extent,
            window: match span {
                AttentionSpan::Global => None,
                AttentionSpan::Sliding => Some(config.sliding_window_size),
            },
            kernel: RunAttention::new(device, library, sizes, options, runtime)?,
            norm: GroupNorm::with_scale(
                NormScale::Unit,
                None,
                [keys, width],
                config.rms_norm_eps as f32,
            )?,
        })
    }

    /// Positions of a sequence with room for `capacity` tokens that are kept.
    fn places(&self, capacity: usize) -> usize {
        self.window.map_or(capacity, |window| window.min(capacity))
    }
}

/// Where the vectors of the current token are while its kernels run. All runs share them.
pub(super) struct Scratch {
    /// The states of a [`Plan`].
    pub(super) rows: Buffer,
    messages: Buffer,
    pub(super) mixed: Buffer,
    gated: Buffer,
    pub(super) normed: Buffer,
    joined: Buffer,
    low: Buffer,
    forget: Buffer,
    gain: Buffer,
    query: Buffer,
    relative: Buffer,
    sinks: Buffer,
    output_gate: Buffer,
    bias: Buffer,
    projected: Buffer,
    convolved: Buffer,
    normalized: Buffer,
    token_taps: Buffer,
    parts: Buffer,
    heads: Buffer,
    attended: Buffer,
    residual: Buffer,
    expert_input: Buffer,
    expert_inner: Buffer,
    expert_output: Buffer,
}

impl Scratch {
    pub(super) fn new(
        device: &Device,
        config: &Inkling2TextConfig,
        spans: &[Span; 2],
        plan: &Plan,
    ) -> Result<Self, InferenceError> {
        let hidden = config.hidden_size;
        let largest = |size: fn(&Span) -> usize| spans.iter().map(size).fold(0, usize::max);
        let queries = largest(|span| span.queries);
        let query_values = largest(|span| span.queries * span.width);
        let key_values = largest(|span| span.keys * span.width);
        let mut parts = 0;
        for span in spans {
            let longest = span.places(config.max_position_embeddings);
            parts = parts.max(span.kernel.part_values(longest)?);
        }
        // One value for each intermediate one of a chosen expert, and before that the scores of
        // all experts.
        let inner = (config.moe_intermediate_size * config.num_experts_per_tok)
            .max(config.n_routed_experts);
        let new = |label: &str, sizes: &[usize]| floats(device, label, sizes);
        Ok(Self {
            rows: new("states", &[plan.rows, hidden])?,
            messages: new("messages", &[4, hidden])?,
            mixed: new("mixtures", &[3, hidden])?,
            gated: new("gated states", &[3, hidden])?,
            normed: new("normalized states", &[3, hidden])?,
            joined: new("state and message", &[2, hidden])?,
            low: new("message gate", &[config.loop_config.gate_rank.max(1)])?,
            forget: new("forget gate", &[hidden])?,
            gain: new("gain gate", &[hidden])?,
            query: new("queries", &[query_values])?,
            relative: new("relative states", &[queries, config.d_rel])?,
            sinks: new("sinks", &[queries])?,
            output_gate: new("output gate", &[query_values])?,
            bias: new(
                "distance bias",
                &[largest(|span| span.queries * span.extent)],
            )?,
            projected: new("projected history", &[key_values])?,
            convolved: new("convolved history", &[key_values])?,
            normalized: new("normalized values", &[key_values])?,
            token_taps: new(
                "token taps",
                &[largest(|span| span.keys), config.conv_kernel_size],
            )?,
            parts: new("attention parts", &[parts])?,
            heads: new("attended heads", &[query_values])?,
            attended: new("attention output", &[hidden])?,
            residual: new("residual", &[hidden])?,
            expert_input: new("expert input", &[hidden])?,
            expert_inner: new("expert activations", &[inner])?,
            expert_output: new("expert output", &[hidden])?,
        })
    }
}

/// The current token on its way through the layers.
pub(super) struct Pass<'a> {
    pub(super) enc: &'a ComputeCommandEncoderRef,
    pub(super) kernels: &'a Kernels,
    pub(super) config: &'a Inkling2TextConfig,
    pub(super) spans: &'a [Span; 2],
    pub(super) scratch: &'a Scratch,
    /// The norm of a hidden state, without a weight.
    pub(super) unit_norm: &'a GroupNorm,
    pub(super) position: usize,
}

impl<'a> Pass<'a> {
    /// Row `index` of a buffer with one hidden state per row.
    fn row(&self, buffer: &'a Buffer, index: usize) -> At<'a> {
        at(buffer, index * self.config.hidden_size)
    }

    pub(super) fn state(&self, index: usize) -> At<'a> {
        self.row(&self.scratch.rows, index)
    }

    pub(super) fn states(&self, rows: &[usize]) -> Vec<At<'a>> {
        rows.iter().map(|&row| self.state(row)).collect()
    }

    /// One mixture of `states` per query, in consecutive rows of `output`.
    pub(super) fn mix(
        &self,
        states: &[At<'_>],
        queries: &[Buffer],
        output: &Buffer,
    ) -> Result<(), InferenceError> {
        let hidden = self.config.hidden_size;
        let queries: Vec<At<'_>> = queries.iter().map(At::from).collect();
        self.kernels.mixture.encode(
            self.enc,
            hidden,
            MIXTURE_NORM_EPS,
            (hidden as f64).powf(-0.5) as f32,
            states,
            &queries,
            output,
        )
    }

    pub(super) fn product(
        &self,
        matrix: &DenseMatrix,
        input: At<'_>,
        output: &Buffer,
    ) -> Result<(), InferenceError> {
        self.kernels.product.encode(self.enc, matrix, input, output)
    }
}

/// The convolution of the keys or the values.
struct HistoryConv {
    conv: CausalConv,
    /// Gives each key head taps of the current token, which are added to the stored ones.
    token_taps: Option<DenseMatrix>,
}

impl HistoryConv {
    fn load(
        loader: &Loader<'_>,
        label: &str,
        conv: KvConvolution,
        channels: usize,
    ) -> Result<Self, InferenceError> {
        let taps = loader.config.conv_kernel_size;
        let taps_label = format!("{label} taps");
        Ok(match conv {
            KvConvolution::Static { taps } => Self {
                conv: loader.conv(&taps_label, &taps, channels)?,
                token_taps: None,
            },
            KvConvolution::Dynamic {
                static_taps,
                projection,
            } => {
                // Stored with a row per tap, latest token first.
                let mut ordered = vec![0.0f32; static_taps.len()];
                for (lag, row) in static_taps.chunks_exact(channels).enumerate() {
                    for (channel, tap) in row.iter().enumerate() {
                        ordered[channel * taps + taps - 1 - lag] = *tap;
                    }
                }
                Self {
                    conv: loader.conv(&taps_label, &ordered, channels)?,
                    token_taps: Some(loader.matrix(&format!("{label} token taps"), projection)?),
                }
            }
        })
    }
}

struct Attention {
    query: DenseMatrix,
    query_scale: Buffer,
    relative: DenseMatrix,
    relative_scale: Buffer,
    /// `[d_rel, extent]`
    profiles: Buffer,
    sink: DenseMatrix,
    output_gate: DenseMatrix,
    key: DenseMatrix,
    key_conv: HistoryConv,
    value: DenseMatrix,
    value_conv: HistoryConv,
    output: DenseMatrix,
}

impl Attention {
    fn load(
        loader: &Loader<'_>,
        label: &str,
        weights: AttentionWeights,
        channels: usize,
    ) -> Result<Self, InferenceError> {
        let name = |part: &str| format!("{label} {part}");
        let (key_conv, value_conv) = (weights.key_convolution, weights.value_convolution);
        Ok(Self {
            query: loader.matrix(&name("query"), weights.query)?,
            query_scale: loader.floats(&name("query scale"), &weights.query_scale)?,
            relative: loader.matrix(&name("relative"), weights.relative)?,
            relative_scale: loader.floats(&name("relative scale"), &weights.relative_scale)?,
            profiles: loader.widened(&name("relative profiles"), &weights.relative_profiles)?,
            sink: loader.matrix(&name("sink"), weights.sink)?,
            output_gate: loader.matrix(&name("output gate"), weights.output_gate)?,
            key: loader.matrix(&name("key"), weights.key)?,
            key_conv: HistoryConv::load(loader, &name("key"), key_conv, channels)?,
            value: loader.matrix(&name("value"), weights.value)?,
            value_conv: HistoryConv::load(loader, &name("value"), value_conv, channels)?,
            output: loader.matrix(&name("output"), weights.output)?,
        })
    }
}

/// Mixes a message of the previous pass into a state.
struct MessageGate {
    down: DenseMatrix,
    forget: DenseMatrix,
    gain: DenseMatrix,
}

impl MessageGate {
    fn load(
        loader: &Loader<'_>,
        label: &str,
        weights: MessageGateWeights,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            down: loader.matrix(&format!("{label} down"), weights.down)?,
            forget: loader.matrix(&format!("{label} forget"), weights.forget)?,
            gain: loader.matrix(&format!("{label} gain"), weights.gain)?,
        })
    }

    /// The gates see the normalized state and message, the output is made of them as they are.
    fn encode(
        &self,
        pass: &Pass<'_>,
        state: At<'_>,
        message: At<'_>,
        output: At<'_>,
    ) -> Result<(), InferenceError> {
        let (kernels, scratch) = (pass.kernels, pass.scratch);
        for (row, input) in [state, message].into_iter().enumerate() {
            let to = pass.row(&scratch.joined, row);
            kernels
                .unit_norm
                .encode(pass.enc, pass.unit_norm, input, to)?;
        }
        pass.product(&self.down, (&scratch.joined).into(), &scratch.low)?;
        pass.product(&self.forget, (&scratch.low).into(), &scratch.forget)?;
        pass.product(&self.gain, (&scratch.low).into(), &scratch.gain)?;
        kernels.message_gate(
            pass.enc,
            [state, message],
            [&scratch.forget, &scratch.gain],
            output,
            count(pass.config.hidden_size)?,
        );
        Ok(())
    }
}

/// What a layer inside the loop has for the passes after the first.
struct Looped {
    /// Of the messages to the attention query, key and value and to the experts.
    queries: [Buffer; 4],
    gates: [MessageGate; 4],
}

/// The message to the experts.
const EXPERTS: usize = 3;

pub(super) struct Layer {
    span: usize,
    /// Queries of the mixtures that enter the attention: none, one for all three inputs, or one
    /// for each.
    inputs: Box<[Buffer]>,
    /// One norm for all three inputs, or one for each.
    norms: Box<[GroupNorm]>,
    attention: Attention,
    attention_conv: CausalConv,
    expert_query: Buffer,
    expert_norm: GroupNorm,
    experts: ExpertLayer<CappedExperts>,
    expert_conv: CausalConv,
    looped: Option<Looped>,
}

/// What a sequence keeps of one run of a layer.
pub(super) struct LayerState {
    /// `[places, key heads, width]`, position `p` in place `p % places`.
    keys: Buffer,
    values: Buffer,
    places: usize,
    /// The latest inputs of the convolutions, in the order key, value, attention, experts.
    kept: [Buffer; 4],
    pub(super) route: ExpertRoute,
}

#[cfg(test)]
impl LayerState {
    /// The sizes of the kept keys and values.
    pub(super) fn history_bytes(&self) -> [u64; 2] {
        [&self.keys, &self.values].map(|kept| kept.length())
    }

    /// The keys and the values of the token at `position`, kept in 16 bits.
    pub(super) fn half_history(&self, position: usize) -> [Vec<f32>; 2] {
        [&self.keys, &self.values].map(|kept| {
            let count = kept.length() as usize / size_of::<u16>() / self.places;
            let first = position % self.places * count;
            // SAFETY: the place is inside the buffer, and the tests read it between two steps, when
            // the GPU is idle.
            let place = unsafe {
                std::slice::from_raw_parts(kept.contents().cast::<u16>().add(first), count)
            };
            place
                .iter()
                .map(|&bits| lattice_weights::half_bits::f16_bits_to_f32(bits))
                .collect()
        })
    }
}

/// The index of a span in [`Pass::spans`].
fn span_index(span: AttentionSpan) -> usize {
    match span {
        AttentionSpan::Global => 0,
        AttentionSpan::Sliding => 1,
    }
}

impl Layer {
    /// `messages` are the queries of the messages of a layer inside the loop.
    pub(super) fn load(
        loader: &Loader<'_>,
        spans: &[Span; 2],
        index: usize,
        weights: LayerWeights,
        messages: Option<&[Vec<f32>; 4]>,
    ) -> Result<Self, InferenceError> {
        let hidden = loader.config.hidden_size;
        let span = span_index(loader.config.layer_spans[index]);
        let channels = spans[span].keys * spans[span].width;
        let name = |part: &str| format!("layer {index} {part}");
        let looped = match (weights.gates, messages) {
            (Some(gates), Some([query, key, value, experts])) => {
                let query_name = name("message query");
                let gate = |part: &str, gate| MessageGate::load(loader, &name(part), gate);
                Some(Looped {
                    queries: [
                        loader.floats(&query_name, query)?,
                        loader.floats(&query_name, key)?,
                        loader.floats(&query_name, value)?,
                        loader.floats(&query_name, experts)?,
                    ],
                    gates: [
                        gate("query message gate", gates.query)?,
                        gate("key message gate", gates.key)?,
                        gate("value message gate", gates.value)?,
                        gate("expert message gate", gates.mlp)?,
                    ],
                })
            }
            _ => None,
        };
        Ok(Self {
            span,
            inputs: weights
                .attention_input_queries
                .iter()
                .map(|query| loader.floats(&name("attention input query"), query))
                .collect::<Result<_, _>>()?,
            norms: weights
                .attention_norms
                .iter()
                .map(|norm| loader.norm(&name("attention norm"), norm))
                .collect::<Result<_, _>>()?,
            attention: Attention::load(loader, &name("attention"), weights.attention, channels)?,
            attention_conv: loader.conv(
                &name("attention output taps"),
                &weights.post_attention_convolution,
                hidden,
            )?,
            expert_query: loader.floats(&name("expert input query"), &weights.mlp_input_query)?,
            expert_norm: loader.norm(&name("expert norm"), &weights.mlp_norm)?,
            experts: loader.experts(&name("experts"), weights.moe)?,
            expert_conv: loader.conv(
                &name("expert output taps"),
                &weights.post_mlp_convolution,
                hidden,
            )?,
            looped,
        })
    }

    pub(super) fn state(
        &self,
        device: &Device,
        config: &Inkling2TextConfig,
        spans: &[Span; 2],
        capacity: usize,
        format: HistoryFormat,
    ) -> Result<LayerState, InferenceError> {
        let span = &spans[self.span];
        let places = span.places(capacity);
        let history = |label: &str| {
            let bytes = [places, span.keys, span.width, format.bytes()]
                .into_iter()
                .try_fold(1usize, usize::checked_mul)
                .ok_or_else(|| invalid(format!("{label}: the size overflows")))?;
            floats(device, label, &[bytes.div_ceil(4)])
        };
        let kept = |conv: &CausalConv| floats(device, "convolution inputs", &[conv.kept_values()]);
        Ok(LayerState {
            keys: history("keys")?,
            values: history("values")?,
            places,
            kept: [
                kept(&self.attention.key_conv.conv)?,
                kept(&self.attention.value_conv.conv)?,
                kept(&self.attention_conv)?,
                kept(&self.expert_conv)?,
            ],
            route: ExpertRoute::new(device, config.num_experts_per_tok)?,
        })
    }

    pub(super) fn encode(
        &self,
        pass: &Pass<'_>,
        state: &LayerState,
        run: &Application,
        format: HistoryFormat,
    ) -> Result<(), InferenceError> {
        let (enc, kernels, scratch) = (pass.enc, pass.kernels, pass.scratch);
        let hidden = pass.config.hidden_size;
        let looped = self.looped.as_ref().filter(|_| !run.sources.is_empty());
        if let Some(looped) = looped {
            pass.mix(
                &pass.states(&run.sources),
                &looped.queries,
                &scratch.messages,
            )?;
        }
        let input = pass.state(run.input);
        let mut states = pass.states(&run.blocks);

        self.attention_inputs(pass, &states, input, looped)?;
        self.attend(pass, state, format)?;
        let divisor = Some(skip_divisor(pass.config.conv_kernel_size, 1));
        let residual = At::from(&scratch.residual);
        kernels.conv.encode_with_options(
            enc,
            &self.attention_conv,
            pass.position,
            1,
            &scratch.attended,
            &state.kept[2],
            residual,
            divisor,
            None,
        )?;
        if run.opens {
            states.push(input);
        } else {
            kernels.add.encode(enc, residual, input, hidden)?;
        }

        states.push(residual);
        pass.mix(
            &states,
            std::slice::from_ref(&self.expert_query),
            &scratch.mixed,
        )?;
        let mut mixed = pass.row(&scratch.mixed, 0);
        if let Some(looped) = looped {
            let gated = pass.row(&scratch.gated, 0);
            let message = pass.row(&scratch.messages, EXPERTS);
            looped.gates[EXPERTS].encode(pass, mixed, message, gated)?;
            mixed = gated;
        }
        kernels
            .norm
            .encode(enc, &self.expert_norm, mixed, &scratch.expert_input)?;
        kernels.experts.encode_layer(
            enc,
            &self.experts,
            &state.route,
            ExpertVectors {
                input: &scratch.expert_input,
                inner: &scratch.expert_inner,
                output: &scratch.expert_output,
            },
            ExpertOutput::Replace,
        )?;
        let output = pass.state(run.output);
        kernels.conv.encode_with_options(
            enc,
            &self.expert_conv,
            pass.position,
            1,
            &scratch.expert_output,
            &state.kept[3],
            output,
            divisor,
            None,
        )?;
        kernels.add.encode(enc, output, residual, hidden)
    }

    /// The inputs of the query, key and value projections, in the rows of [`Scratch::normed`].
    fn attention_inputs(
        &self,
        pass: &Pass<'_>,
        blocks: &[At<'_>],
        input: At<'_>,
        looped: Option<&Looped>,
    ) -> Result<(), InferenceError> {
        let scratch = pass.scratch;
        let mut inputs = [input; 3];
        if !self.inputs.is_empty() {
            let mut states = blocks.to_vec();
            states.push(input);
            pass.mix(&states, &self.inputs, &scratch.mixed)?;
            let last = self.inputs.len() - 1;
            inputs = std::array::from_fn(|part| pass.row(&scratch.mixed, part.min(last)));
        }
        if let Some(looped) = looped {
            for (part, (input, gate)) in inputs.iter_mut().zip(&looped.gates).enumerate() {
                let gated = pass.row(&scratch.gated, part);
                gate.encode(pass, *input, pass.row(&scratch.messages, part), gated)?;
                *input = gated;
            }
        }
        for (part, input) in inputs.into_iter().enumerate() {
            let norm = self.norms.get(part).unwrap_or(&self.norms[0]);
            let to = pass.row(&scratch.normed, part);
            pass.kernels.norm.encode(pass.enc, norm, input, to)?;
        }
        Ok(())
    }

    /// The attention of the token to the history and itself.
    fn attend(
        &self,
        pass: &Pass<'_>,
        state: &LayerState,
        format: HistoryFormat,
    ) -> Result<(), InferenceError> {
        let (enc, kernels, scratch, config) = (pass.enc, pass.kernels, pass.scratch, pass.config);
        let (span, weights) = (&pass.spans[self.span], &self.attention);
        let [query, key, value] = std::array::from_fn(|part| pass.row(&scratch.normed, part));
        let last = pass.position + 1;
        let first = last.saturating_sub(span.window.unwrap_or(last));

        let scale = if span.window.is_none() {
            log_scale(
                pass.position,
                config.log_scaling_alpha as f32,
                config.log_scaling_n_floor,
            )
        } else {
            1.0
        };
        let clip = ClipParams {
            width: count(span.width)?,
            threshold: config.qk_l2_clip_threshold as f32,
            scale,
        };
        let relative_clip = ClipParams {
            width: count(config.d_rel)?,
            threshold: config.rel_l2_clip_threshold as f32,
            scale,
        };
        let bias = BiasParams {
            heads: count(span.queries)?,
            depth: relative_clip.width,
            extent: count(span.extent)?,
            distances: count(span.extent.min(last - first))?,
        };
        pass.product(&weights.query, query, &scratch.query)?;
        let query_scale = Some(&weights.query_scale);
        kernels.clip(enc, &scratch.query, query_scale, span.queries, clip);
        pass.product(&weights.relative, query, &scratch.relative)?;
        let relative_scale = Some(&weights.relative_scale);
        kernels.clip(
            enc,
            &scratch.relative,
            relative_scale,
            span.queries,
            relative_clip,
        );
        kernels.distance_bias(
            enc,
            [&scratch.relative, &weights.profiles, &scratch.bias],
            bias,
        );
        pass.product(&weights.sink, query, &scratch.sinks)?;
        pass.product(&weights.output_gate, query, &scratch.output_gate)?;

        let values = span.keys * span.width;
        // An even width keeps this a multiple of four in both formats.
        let place = At {
            buffer: &state.keys,
            offset: (pass.position % state.places * values * format.bytes()) as u64,
        };
        self.project_history(
            pass,
            span,
            &weights.key,
            &weights.key_conv,
            key,
            &state.kept[0],
        )?;
        let unscaled = ClipParams { scale: 1.0, ..clip };
        kernels.clip(enc, &scratch.convolved, None, span.keys, unscaled);
        let store = &kernels.store;
        store.encode(enc, (&scratch.convolved).into(), values, place)?;
        self.project_history(
            pass,
            span,
            &weights.value,
            &weights.value_conv,
            value,
            &state.kept[1],
        )?;
        kernels
            .unit_norm
            .encode(enc, &span.norm, &scratch.convolved, &scratch.normalized)?;
        let place = At {
            buffer: &state.values,
            ..place
        };
        store.encode(enc, (&scratch.normalized).into(), values, place)?;

        span.kernel.encode(
            enc,
            Ring {
                keys: (&state.keys).into(),
                values: (&state.values).into(),
                capacity: state.places,
            },
            first..last,
            RunQuery {
                queries: (&scratch.query).into(),
                bias: Some(DistanceBias {
                    values: (&scratch.bias).into(),
                    extent: bias.distances as usize,
                }),
                sink: Some((&scratch.sinks).into()),
                parts: (&scratch.parts).into(),
                output: (&scratch.heads).into(),
            },
        )?;
        let gates = count(span.queries * span.width)?;
        kernels.output_gate(enc, &scratch.heads, &scratch.output_gate, gates);
        pass.product(&weights.output, (&scratch.heads).into(), &scratch.attended)
    }

    /// Project and convolve the new key or value of every key head into [`Scratch::convolved`].
    fn project_history(
        &self,
        pass: &Pass<'_>,
        span: &Span,
        matrix: &DenseMatrix,
        conv: &HistoryConv,
        input: At<'_>,
        kept: &Buffer,
    ) -> Result<(), InferenceError> {
        let (kernels, scratch) = (pass.kernels, pass.scratch);
        pass.product(matrix, input, &scratch.projected)?;
        let mut kernel = &kernels.conv;
        let (mut token_taps, mut sets) = (None, 1);
        if let Some(projection) = &conv.token_taps {
            pass.product(projection, input, &scratch.token_taps)?;
            token_taps = Some((span.keys, At::from(&scratch.token_taps)));
            (kernel, sets) = (&kernels.token_conv, 2);
        }
        kernel.encode_with_options(
            pass.enc,
            &conv.conv,
            pass.position,
            1,
            &scratch.projected,
            kept,
            &scratch.convolved,
            Some(skip_divisor(pass.config.conv_kernel_size, sets)),
            token_taps,
        )
    }
}

/// The input is added to `sets` sets of taps, and the sum is divided by the root of its terms.
fn skip_divisor(taps: usize, sets: usize) -> f32 {
    ((sets * taps + 1) as f64).sqrt() as f32
}
