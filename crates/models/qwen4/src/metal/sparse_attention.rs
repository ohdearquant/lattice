//! Attention over the token groups an index selects, and over the tokens of the open group.
//!
//! See the CPU decoder's module of the same name for the rule. Here the keys of the tokens of the
//! open group stay in a buffer until the group is whole.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::At;
use lattice_metal_runtime::attention::{
    AttentionSizes, HeadLayout, HeadNorm, History, HistoryFormat, HistoryRotations, IndexKeys,
    MAX_PAIRS, MAX_QUERIES, PositionList,
};
use lattice_metal_runtime::context::floats;
use metal::{Buffer, Device};

use super::Pass;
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

#[derive(Clone, Copy)]
struct QuerySpace<'a> {
    rows: usize,
    query: At<'a>,
    lists: At<'a>,
    scores: At<'a>,
    parts: At<'a>,
}

/// Single steps and blocks too small for a second query.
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
    pub(super) keys: Buffer,
    pub(super) values: Buffer,
    /// Index queries and key of every token of the open group.
    pub(super) open: Buffer,
    /// Keys of the whole groups.
    pub(super) index: Buffer,
}

/// Rotations are shared by all layers. The open group may start in an earlier block.
#[derive(Clone, Copy)]
pub(super) struct Turns<'a> {
    pub(super) tokens: &'a [[f32; 2]],
    pub(super) table: Option<&'a Buffer>,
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

    fn rows(&self, start: usize, groups: usize) -> Result<HistoryRotations<'a>, InferenceError> {
        let table = self
            .table
            .ok_or_else(|| super::invalid("missing prompt rotations".into()))?;
        Ok(HistoryRotations {
            table: at(table, start * self.pairs * 2 * F32),
            pairs: self.pairs,
            groups,
        })
    }

    pub(super) fn one(self, i: usize) -> Self {
        Self {
            tokens: self.token(i),
            table: None,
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
        let single = pass.count == 1;
        let keys = at(&state.keys, pass.tokens * kept * bytes);
        if single {
            a.encode_heads_to_history(
                enc,
                &self.key_norm,
                projection.into(),
                layout,
                turns.token(0),
                keys,
            )?;
        } else {
            a.encode_history_rows(
                enc,
                &self.key_norm,
                projection.into(),
                HeadLayout {
                    row_stride: kept,
                    ..layout
                },
                turns.rows(0, pass.count)?,
                keys,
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
        let projected = if single {
            at(&state.open, prior * stride * F32)
        } else {
            index.into()
        };
        self.index.encode(pass, input, projected)?;
        // Only groups touching a boundary need the persistent FP32 rows. Finish
        // the old group before writing the next open group over its first row.
        let layout = HeadLayout {
            heads: 1,
            stride: width,
            rows: g,
            row_stride: stride,
        };
        let key = s.index_query_heads * width;
        let mut i = 0;
        while i < pass.count {
            let position = pass.tokens + i;
            let held = position % g;
            let left = pass.count - i;
            let output = at(&state.index, position / g * width * bytes);
            if !single && held == 0 && left >= g {
                let groups = left / g;
                a.encode_history_rows(
                    enc,
                    &self.index_key_norm,
                    at(index, (i * stride + key) * F32),
                    layout,
                    turns.rows(i, groups)?,
                    output,
                )?;
                i += groups * g;
                continue;
            }
            let take = (g - held).min(left);
            if !single {
                pass.kernels.copy(
                    enc,
                    at(index, i * stride * F32),
                    at(&state.open, held * stride * F32),
                    take * stride,
                )?;
            }
            if held + take == g {
                a.encode_heads_to_history(
                    enc,
                    &self.index_key_norm,
                    at(&state.open, key * F32),
                    layout,
                    turns.group(i),
                    output,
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
        let space = self
            .grouped_space(pass, turns.pairs, scores)
            .unwrap_or(QuerySpace {
                rows: 1,
                query: (&pass.sparse.query).into(),
                lists: scores.into(),
                scores: scores.into(),
                parts: (&pass.sparse.parts).into(),
            });
        for i in (0..pass.count).step_by(space.rows) {
            self.attend(pass, state, turns, space, i)?;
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

    /// Preserve all index projections at the start of the buffer. The two
    /// query projections take turns, as do scores and attention parts.
    fn grouped_space<'a>(
        &self,
        pass: &'a Pass<'_>,
        pairs: usize,
        scores: &Buffer,
    ) -> Option<QuerySpace<'a>> {
        if pass.count < 2 {
            return None;
        }
        let b = &pass.streams.scratch[1];
        let raw = pass.count.checked_mul(self.index_row())?.checked_mul(F32)?;
        let available = (b.length() as usize).checked_sub(raw)?;
        let query = pass.sparse.query.length() as usize;
        let length = self.config.token_budget + self.config.group_size - 1;
        let list = (length * F32).next_multiple_of(16);
        let work = scores.length().max(pass.sparse.parts.length()) as usize;
        let per_row = query.checked_add(list)?.checked_add(work)?;
        let rows = pass
            .count
            .min(MAX_QUERIES)
            .min(2 * (MAX_PAIRS / pairs.max(1)))
            .min(available / per_row);
        if rows < 2 {
            return None;
        }
        // rows * per_row <= available. Projections have widths divisible by four.
        let lists = raw + rows * query;
        let shared = at(b, lists + rows * list);
        Some(QuerySpace {
            rows,
            query: at(b, raw),
            lists: at(b, lists),
            scores: shared,
            parts: shared,
        })
    }

    fn attend(
        &self,
        pass: &Pass<'_>,
        state: &SparseState,
        turns: Turns<'_>,
        space: QuerySpace<'_>,
        i: usize,
    ) -> Result<(), InferenceError> {
        let (a, s, enc) = (&pass.kernels.attention, &self.config, pass.enc);
        let [query_gates, index, attended] = &pass.streams.scratch;
        let rows = space.rows.min(pass.count - i);
        let positions = pass.tokens + i + rows;
        let batch = a.batch(&self.list, rows, positions, space.lists)?;
        let rotations = &turns.tokens[i * turns.pairs..(i + rows) * turns.pairs];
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
            batch.encode_heads(
                enc,
                &self.index_query_norm,
                from,
                HeadLayout {
                    row_stride: self.index_row(),
                    ..HeadLayout::row(heads, width)
                },
                rotations,
                space.query,
            )?;
            batch.encode_scores(
                enc,
                space.query,
                heads,
                IndexKeys {
                    keys: &state.index,
                    count: whole,
                    width,
                },
                (width as f32).sqrt().recip(),
                space.scores,
            )?;
        }
        batch.encode_choice(enc, space.scores)?;
        let width = s.head_dim;
        let values = s.num_heads * width;
        batch.encode_heads(
            enc,
            &self.query_norm,
            at(query_gates, i * 2 * values * F32),
            HeadLayout {
                row_stride: 2 * values,
                ..HeadLayout::row(s.num_heads, 2 * width)
            },
            rotations,
            space.query,
        )?;
        batch.encode_attention(
            enc,
            sizes(s),
            History {
                keys: &state.keys,
                values: &state.values,
                positions,
            },
            space.query,
            space.parts,
            at(attended, i * values * F32),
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
    use super::super::tests::{device, load, read, reference, spread, write_at};
    use super::super::{Mixer, Streams};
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
            let scores = floats(&device, "scores", &[N / g]).unwrap();
            let rope = &d.config.rope;
            let pairs = rope.rotary_dim / 2;
            let rotations: Vec<_> = (0..N)
                .flat_map(|i| rope.turns([i, i * 3 + 1, i * 7 + 3]))
                .collect();
            let words =
                |b: &Buffer, n| read(b, n).into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let run = |chunks: &[usize], capacity: usize| {
                let streams = Streams::new(&device, &d.config, capacity, false).unwrap();
                let table = floats(&device, "block rotations", &[capacity, pairs, 2]).unwrap();
                let mut lists = Vec::new();
                let state = a.state(&device, N, format).unwrap();
                let mut b = 0;
                let mut out = Vec::new();
                for &count in chunks {
                    let end = b + count;
                    write_at(&streams.mixed, 0, &x[b * width..end * width]);
                    let start = b - b % g;
                    write_at(&table, 0, rotations[b * pairs..end * pairs].as_flattened());
                    let turns = Turns {
                        tokens: &rotations[b * pairs..end * pairs],
                        table: Some(&table),
                        saved: &rotations[start * pairs..(start + 1) * pairs],
                        pairs,
                        first: b,
                        size: g,
                    };
                    let mut trace = None;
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
                            if capacity == 32 {
                                trace = a
                                    .grouped_space(&pass, pairs, &scores)
                                    .map(|space| (space.rows, space.lists.offset as usize / F32));
                            }
                            a.encode(&pass, &state, turns, &scores, false)
                        })
                        .unwrap();
                    if capacity == 32 {
                        let (rows, at) = trace.unwrap();
                        assert_eq!(rows, count);
                        let length = a.config.token_budget + g - 1;
                        let scratch = words(&streams.scratch[1], at + (rows - 1) * length);
                        lists.extend_from_slice(&scratch[at..]);
                    }
                    if count == 1 || capacity == 32 {
                        let mut last: Vec<_> =
                            a.list.read().into_iter().map(|n| n as u32).collect();
                        last.resize(a.config.token_budget + g - 1, u32::MAX);
                        lists.extend(last);
                    }
                    out.extend(words(&streams.output, count * width));
                    b = end;
                }
                assert_eq!(b, N);
                for buffer in [&state.keys, &state.values, &state.index] {
                    out.extend(words(buffer, buffer.length() as usize / F32));
                }
                out.extend(words(&state.open, (N % g) * a.index_row()));
                (out, a.groups(N), lists)
            };
            let (expected, choices, lists) = run(&[1; N], N);
            let (grouped, _, packed) = run(&[16, 7], 32);
            assert_eq!(lists, packed, "{format:?} lists");
            assert_eq!(expected, grouped, "{format:?} outputs and state");
            assert_eq!(choices.len(), 2);
            for chunks in [&[N][..], &[1, 9, 13], &[1, 1, 8, 13], &[1, 1, 1, 9, 11]] {
                let (got, selected, _) = run(chunks, N);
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
