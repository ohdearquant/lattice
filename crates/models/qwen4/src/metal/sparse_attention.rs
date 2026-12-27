//! Attention over the token groups an index selects, and over the tokens of the open group.
//!
//! See the CPU decoder's module of the same name for the rule. Here the keys of the tokens of the
//! open group stay in a buffer until the group is whole.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::At;
use lattice_metal_runtime::attention::{
    AttentionBuffers, AttentionSizes, HeadLayout, HeadNorm, History, HistoryFormat, IndexKeys,
    PositionList,
};
use metal::{Buffer, Device};

use super::Pass;
use super::context::floats;
use super::kernels::Rows;
use super::weights::{Loader, Projection};
use crate::config::{Qwen4TextConfig, SparseAttentionConfig};

const F32: usize = size_of::<f32>();

fn at(buffer: &Buffer, bytes: usize) -> At<'_> {
    At {
        buffer,
        offset: bytes as u64,
    }
}

fn sizes(sparse: &SparseAttentionConfig) -> AttentionSizes {
    AttentionSizes {
        heads: sparse.num_heads,
        key_heads: sparse.num_kv_heads,
        width: sparse.head_dim,
        scale: (sparse.head_dim as f32).sqrt().recip(),
    }
}

/// Both single steps and grouped prompts attend to one query at a time.
pub(super) struct SparseVectors {
    query: Buffer,
    /// What the attention leaves between its two steps.
    pub(super) parts: Buffer,
}

impl SparseVectors {
    pub(super) fn new(device: &Device, s: &SparseAttentionConfig) -> Result<Self, InferenceError> {
        let values = sizes(s).part_values(s.token_budget / s.group_size, s.group_size)?;
        let width = (s.num_heads * s.head_dim).max(s.index_query_heads * s.index_head_dim);
        Ok(Self {
            query: floats(device, "one query", &[width])?,
            parts: floats(device, "attention parts", &[values])?,
        })
    }
}

/// What a sequence keeps for one layer.
pub(super) struct SparseState {
    keys: Buffer,
    values: Buffer,
    /// Index queries and key of every token of the open group.
    open: Buffer,
    /// Keys of the whole groups.
    index: Buffer,
}

/// Rotations are shared by all layers. The open group may start in an earlier block.
#[derive(Clone, Copy)]
pub(super) struct Turns<'a> {
    pub(super) tokens: &'a [[f32; 2]],
    pub(super) saved: &'a [[f32; 2]],
    pub(super) pairs: usize,
    pub(super) first: usize,
    pub(super) size: usize,
}

impl<'a> Turns<'a> {
    pub(super) fn token(&self, i: usize) -> &'a [[f32; 2]] {
        &self.tokens[i * self.pairs..(i + 1) * self.pairs]
    }
    pub(super) fn group(&self, i: usize) -> &'a [[f32; 2]] {
        match i.checked_sub((self.first + i) % self.size) {
            Some(start) => self.token(start),
            None => self.saved,
        }
    }

    pub(super) fn one(self, i: usize) -> Self {
        Self {
            tokens: self.token(i),
            saved: self.group(i),
            first: self.first + i,
            ..self
        }
    }
}

pub(super) struct SparseAttention {
    config: SparseAttentionConfig,
    query_gates: Projection,
    key: Projection,
    value: Projection,
    output: Projection,
    query_norm: HeadNorm,
    key_norm: HeadNorm,
    index: Projection,
    index_query_norm: HeadNorm,
    index_key_norm: HeadNorm,
    list: PositionList,
}

impl SparseAttention {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        config: &Qwen4TextConfig,
    ) -> Result<Self, InferenceError> {
        let (sparse, hidden) = (&config.sparse_attention, config.hidden_size);
        let (width, index_width) = (sparse.head_dim, sparse.index_head_dim);
        let queries = sparse.num_heads * width;
        let keys = sparse.num_kv_heads * width;
        let name = |tensor: &str| format!("{prefix}.{tensor}.weight");
        let mut norm = |tensor: &str, width: usize| {
            let weight = loader.f32(&name(tensor), &[width])?;
            HeadNorm::new(&weight, width, loader.epsilon)
        };
        Ok(Self {
            query_norm: norm("q_norm", width)?,
            key_norm: norm("k_norm", width)?,
            index_query_norm: norm("indexer.q_layernorm", index_width)?,
            index_key_norm: norm("indexer.k_layernorm", index_width)?,
            query_gates: loader.q4(&name("q_proj"), 2 * queries, hidden)?,
            key: loader.q4(&name("k_proj"), keys, hidden)?,
            value: loader.q4(&name("v_proj"), keys, hidden)?,
            output: loader.q4(&name("o_proj"), hidden, queries)?,
            index: loader.q4(
                &name("indexer.index_qk_proj"),
                (sparse.index_query_heads + 1) * index_width,
                hidden,
            )?,
            list: PositionList::new(
                loader.device,
                sparse.token_budget / sparse.group_size,
                sparse.group_size,
            )?,
            config: sparse.clone(),
        })
    }

    /// Room for `capacity` tokens.
    pub(super) fn state(
        &self,
        device: &Device,
        capacity: usize,
        format: HistoryFormat,
    ) -> Result<SparseState, InferenceError> {
        let sparse = &self.config;
        // A head holds a multiple of 4 values, so it fills whole f32 values in either format.
        let packed = |width: usize| width * format.bytes() / F32;
        let heads = [capacity, sparse.num_kv_heads, packed(sparse.head_dim)];
        let groups = capacity / sparse.group_size;
        Ok(SparseState {
            keys: floats(device, "kept keys", &heads)?,
            values: floats(device, "kept values", &heads)?,
            open: floats(
                device,
                "open group",
                &[
                    sparse.group_size,
                    sparse.index_query_heads + 1,
                    sparse.index_head_dim,
                ],
            )?,
            index: floats(
                device,
                "group keys",
                &[groups, packed(sparse.index_head_dim)],
            )?,
        })
    }

    fn history(
        &self,
        pass: &Pass<'_>,
        state: &SparseState,
        turns: Turns<'_>,
    ) -> Result<(), InferenceError> {
        let (s, enc, a) = (&self.config, pass.enc, &pass.kernels.attention);
        let bytes = a.format().bytes();
        let input = &pass.streams.mixed;
        let [projection, index, _] = &pass.streams.scratch;
        let kept = s.num_kv_heads * s.head_dim;
        let layout = HeadLayout::row(s.num_kv_heads, s.head_dim);
        self.key.encode(pass, input, projection)?;
        for i in 0..pass.count {
            a.encode_heads_to_history(
                enc,
                &self.key_norm,
                at(projection, i * kept * F32),
                layout,
                turns.token(i),
                at(&state.keys, (pass.tokens + i) * kept * bytes),
            )?;
        }
        self.value.encode(pass, input, projection)?;
        a.encode_store(
            enc,
            projection.into(),
            pass.count * kept,
            at(&state.values, pass.tokens * kept * bytes),
        )?;

        let (g, width) = (s.group_size, s.index_head_dim);
        let stride = self.index_row();
        let prior = pass.tokens % g;
        let single = pass.count == 1;
        let projected = if single {
            at(&state.open, prior * stride * F32)
        } else {
            index.into()
        };
        self.index.encode(pass, input, projected)?;
        // Only groups touching a boundary need the persistent FP32 rows. Finish
        // the old group before writing the next open group over its first row.
        let mut i = 0;
        while i < pass.count {
            let position = pass.tokens + i;
            let held = position % g;
            let take = (g - held).min(pass.count - i);
            let source = if held != 0 || take != g || single {
                if !single {
                    pass.kernels.copy(
                        enc,
                        at(index, i * stride * F32),
                        at(&state.open, held * stride * F32),
                        take * stride,
                    )?;
                }
                at(&state.open, 0)
            } else {
                at(index, i * stride * F32)
            };
            if held + take == g {
                let input = At {
                    offset: source.offset + (s.index_query_heads * width * F32) as u64,
                    ..source
                };
                a.encode_heads_to_history(
                    enc,
                    &self.index_key_norm,
                    input,
                    HeadLayout {
                        heads: 1,
                        stride: width,
                        rows: g,
                        row_stride: stride,
                    },
                    turns.group(i),
                    at(&state.index, position / g * width * bytes),
                )?;
            }
            i += take;
        }
        Ok(())
    }

    pub(super) fn encode(
        &self,
        pass: &Pass<'_>,
        state: &SparseState,
        turns: Turns<'_>,
        scores: &Buffer,
        history_only: bool,
    ) -> Result<(), InferenceError> {
        self.history(pass, state, turns)?;
        if history_only {
            return Ok(());
        }
        let [query_gates, _, attended] = &pass.streams.scratch;
        self.query_gates
            .encode(pass, &pass.streams.mixed, query_gates)?;
        for i in 0..pass.count {
            self.attend(pass, state, turns.token(i), scores, i)?;
        }
        pass.kernels.head_gate(
            pass.enc,
            attended,
            query_gates,
            Rows {
                width: self.config.head_dim as u32,
                rows: self.config.num_heads as u32,
                count: pass.count as u32,
            },
        );
        self.output.encode(pass, attended, &pass.streams.output)
    }

    /// One score buffer and list suffice because each query consumes both before the next.
    fn attend(
        &self,
        pass: &Pass<'_>,
        state: &SparseState,
        turn: &[[f32; 2]],
        scores: &Buffer,
        i: usize,
    ) -> Result<(), InferenceError> {
        let (a, s, enc) = (&pass.kernels.attention, &self.config, pass.enc);
        let [query_gates, index, attended] = &pass.streams.scratch;
        let query = &pass.sparse.query;
        // Later rows may already have written keys, including a complete group.
        let positions = pass.tokens + i + 1;
        let whole = positions / s.group_size;
        if whole > s.token_budget / s.group_size {
            let (heads, width) = (s.index_query_heads, s.index_head_dim);
            let from = if pass.count == 1 {
                at(
                    &state.open,
                    (pass.tokens % s.group_size) * self.index_row() * F32,
                )
            } else {
                at(index, i * self.index_row() * F32)
            };
            a.encode_heads(
                enc,
                &self.index_query_norm,
                from,
                HeadLayout::row(heads, width),
                turn,
                query.into(),
            )?;
            a.encode_scores(
                enc,
                query,
                heads,
                IndexKeys {
                    keys: &state.index,
                    count: whole,
                    width,
                },
                (width as f32).sqrt().recip(),
                scores,
            )?;
        }
        a.encode_choice(enc, scores, positions, &self.list)?;
        let width = s.head_dim;
        let values = s.num_heads * width;
        a.encode_heads(
            enc,
            &self.query_norm,
            at(query_gates, i * 2 * values * F32),
            HeadLayout::row(s.num_heads, 2 * width),
            turn,
            query.into(),
        )?;
        a.encode_attention(
            enc,
            sizes(s),
            History {
                keys: &state.keys,
                values: &state.values,
                positions,
            },
            &self.list,
            AttentionBuffers {
                queries: query.into(),
                parts: &pass.sparse.parts,
                output: at(attended, i * values * F32),
            },
        )
    }

    fn index_row(&self) -> usize {
        (self.config.index_query_heads + 1) * self.config.index_head_dim
    }

    /// The whole groups the last token read, in order, when the sequence held `positions` tokens.
    pub(super) fn groups(&self, positions: usize) -> Vec<usize> {
        let group = self.config.group_size;
        let whole = positions / group;
        let listed = self.list.read().into_iter();
        listed
            .step_by(group)
            .map(|position| position / group)
            .filter(|&index| index < whole)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{device, load, reference, spread};
    use super::super::{Mixer, Streams, read, write_at};
    use super::*;
    use lattice_metal_runtime::measurement::gpu_test_lock;

    /// Hold the layer inputs fixed. These lengths all use the same one-row
    /// projection kernels, so compare raw words, including pairs of FP16 values.
    #[test]
    fn a_block_keeps_the_previous_first_row_and_uses_each_current_query() {
        let Some(device) = device() else { return };
        let _gpu = gpu_test_lock();
        const N: usize = 23;
        for format in [HistoryFormat::F32, HistoryFormat::F16] {
            let d = load(&device, reference(), format);
            let Mixer::Sparse(a) = &d.layers[2].mixer else {
                panic!("expected a sparse layer")
            };
            let width = d.config.hidden_size;
            let g = a.config.group_size;
            assert_eq!(g, 4);
            let x = spread(N * width, 792);
            let streams = Streams::new(&device, &d.config, N).unwrap();
            let scores = floats(&device, "scores", &[N / g]).unwrap();
            let rope = &d.config.rope;
            let pairs = rope.rotary_dim / 2;
            let rotations: Vec<_> = (0..N)
                .flat_map(|i| rope.turns([i, i * 3 + 1, i * 7 + 3]))
                .collect();
            let words =
                |b: &Buffer, n| read(b, n).into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let run = |chunks: &[usize]| {
                let state = a.state(&device, N, format).unwrap();
                let mut b = 0;
                let mut out = Vec::new();
                for &count in chunks {
                    let end = b + count;
                    write_at(&streams.mixed, 0, &x[b * width..end * width]);
                    let start = b - b % g;
                    let turns = Turns {
                        tokens: &rotations[b * pairs..end * pairs],
                        saved: &rotations[start * pairs..(start + 1) * pairs],
                        pairs,
                        first: b,
                        size: g,
                    };
                    d.context
                        .run(|enc| {
                            let pass = Pass {
                                enc,
                                kernels: &d.kernels,
                                streams: &streams,
                                sparse: &d.sparse,
                                tokens: b,
                                count,
                            };
                            a.encode(&pass, &state, turns, &scores, false)
                        })
                        .unwrap();
                    out.extend(words(&streams.output, count * width));
                    b = end;
                }
                assert_eq!(b, N);
                for buffer in [&state.keys, &state.values, &state.index] {
                    out.extend(words(buffer, buffer.length() as usize / F32));
                }
                out.extend(words(&state.open, (N % g) * a.index_row()));
                (out, a.groups(N))
            };
            let (expected, choices) = run(&[1; N]);
            assert_eq!(choices.len(), 2);
            for chunks in [&[N][..], &[1, 9, 13], &[1, 1, 8, 13], &[1, 1, 1, 9, 11]] {
                let (got, selected) = run(chunks);
                assert_eq!(choices, selected, "{format:?} {chunks:?}");
                assert_eq!(got.len(), expected.len());
                if let Some(i) = got.iter().zip(&expected).position(|(a, b)| a != b) {
                    panic!(
                        "{format:?} {chunks:?} word {i}: {} vs {}",
                        got[i], expected[i]
                    );
                }
            }
        }
    }
}
