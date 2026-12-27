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
use lattice_metal_runtime::q4::Q4Matrix;
use metal::{Buffer, Device};

use super::Pass;
use super::context::floats;
use super::kernels::Rows;
use super::weights::Loader;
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

/// Vectors between the kernels of one token.
pub(super) struct SparseVectors {
    keys: Buffer,
    values: Buffer,
    /// The query of each head followed by its output gates.
    query_gates: Buffer,
    queries: Buffer,
    index_queries: Buffer,
    /// What the attention leaves between its two steps.
    pub(super) parts: Buffer,
    attended: Buffer,
}

impl SparseVectors {
    pub(super) fn new(device: &Device, config: &Qwen4TextConfig) -> Result<Self, InferenceError> {
        let sparse = &config.sparse_attention;
        let queries = [sparse.num_heads, sparse.head_dim];
        let keys = [sparse.num_kv_heads, sparse.head_dim];
        let index = [sparse.index_query_heads, sparse.index_head_dim];
        let (kept, group) = (sparse.token_budget / sparse.group_size, sparse.group_size);
        let parts = sizes(sparse).part_values(kept, group)?;
        Ok(Self {
            keys: floats(device, "attention keys", &keys)?,
            values: floats(device, "attention values", &keys)?,
            query_gates: floats(
                device,
                "attention queries and gates",
                &[2, queries[0], queries[1]],
            )?,
            queries: floats(device, "attention queries", &queries)?,
            index_queries: floats(device, "index queries", &index)?,
            parts: floats(device, "attention parts", &[parts])?,
            attended: floats(device, "attention heads", &queries)?,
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

/// The turns of the current token and of the first token of its group.
pub(super) struct Turns {
    pub(super) token: Vec<[f32; 2]>,
    pub(super) group: Vec<[f32; 2]>,
}

pub(super) struct SparseAttention {
    config: SparseAttentionConfig,
    query_gates: Q4Matrix,
    key: Q4Matrix,
    value: Q4Matrix,
    output: Q4Matrix,
    query_norm: HeadNorm,
    key_norm: HeadNorm,
    index: Q4Matrix,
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

    /// Take in what later tokens read of this one: its key, its value and its part of the index.
    pub(super) fn encode_history(
        &self,
        pass: &Pass<'_>,
        vectors: &SparseVectors,
        state: &SparseState,
        turns: &Turns,
    ) -> Result<(), InferenceError> {
        let &Pass {
            enc,
            kernels,
            streams,
            tokens,
        } = pass;
        let (sparse, attention) = (&self.config, &kernels.attention);
        let (width, bytes) = (sparse.head_dim, attention.format().bytes());
        let input = &streams.mixed;

        let kept = sparse.num_kv_heads * width;
        let place = tokens * kept * bytes;
        kernels.q4.encode(enc, &self.key, input, &vectors.keys)?;
        attention.encode_heads_to_history(
            enc,
            &self.key_norm,
            at(&vectors.keys, 0),
            HeadLayout::row(sparse.num_kv_heads, width),
            &turns.token,
            at(&state.keys, place),
        )?;
        kernels
            .q4
            .encode(enc, &self.value, input, &vectors.values)?;
        attention.encode_store(enc, at(&vectors.values, 0), kept, at(&state.values, place))?;

        let (width, group) = (sparse.index_head_dim, sparse.group_size);
        let row = self.index_row();
        kernels.q4.encode(
            enc,
            &self.index,
            input,
            at(&state.open, tokens % group * row * F32),
        )?;
        if !(tokens + 1).is_multiple_of(group) {
            return Ok(());
        }
        attention.encode_heads_to_history(
            enc,
            &self.index_key_norm,
            at(&state.open, sparse.index_query_heads * width * F32),
            HeadLayout {
                heads: 1,
                stride: width,
                rows: group,
                row_stride: row,
            },
            &turns.group,
            at(&state.index, tokens / group * width * bytes),
        )
    }

    /// `scores` has room for one value for each whole group.
    pub(super) fn encode(
        &self,
        pass: &Pass<'_>,
        vectors: &SparseVectors,
        state: &SparseState,
        turns: &Turns,
        scores: &Buffer,
    ) -> Result<(), InferenceError> {
        self.encode_history(pass, vectors, state, turns)?;
        self.encode_scores(pass, vectors, state, turns, scores)?;

        let &Pass {
            enc,
            kernels,
            streams,
            tokens,
        } = pass;
        let (sparse, attention) = (&self.config, &kernels.attention);
        let width = sparse.head_dim;
        attention.encode_choice(enc, scores, tokens + 1, &self.list)?;
        kernels
            .q4
            .encode(enc, &self.query_gates, &streams.mixed, &vectors.query_gates)?;
        attention.encode_heads(
            enc,
            &self.query_norm,
            at(&vectors.query_gates, 0),
            HeadLayout::row(sparse.num_heads, 2 * width),
            &turns.token,
            at(&vectors.queries, 0),
        )?;
        attention.encode_attention(
            enc,
            sizes(sparse),
            History {
                keys: &state.keys,
                values: &state.values,
                positions: tokens + 1,
            },
            &self.list,
            AttentionBuffers {
                queries: at(&vectors.queries, 0),
                parts: &vectors.parts,
                output: at(&vectors.attended, 0),
            },
        )?;
        kernels.head_gate(
            enc,
            &vectors.attended,
            &vectors.query_gates,
            Rows {
                width: width as u32,
                rows: sparse.num_heads as u32,
            },
        );
        kernels
            .q4
            .encode(enc, &self.output, &vectors.attended, &streams.output)
    }

    /// Index values of one token: the query heads, then the only key head.
    fn index_row(&self) -> usize {
        (self.config.index_query_heads + 1) * self.config.index_head_dim
    }

    /// Score the whole groups if some must be left out.
    fn encode_scores(
        &self,
        pass: &Pass<'_>,
        vectors: &SparseVectors,
        state: &SparseState,
        turns: &Turns,
        scores: &Buffer,
    ) -> Result<(), InferenceError> {
        let &Pass {
            enc,
            kernels,
            tokens,
            ..
        } = pass;
        let (sparse, attention) = (&self.config, &kernels.attention);
        let (heads, width, group) = (
            sparse.index_query_heads,
            sparse.index_head_dim,
            sparse.group_size,
        );
        let whole = (tokens + 1) / group;
        if whole <= sparse.token_budget / group {
            return Ok(());
        }
        attention.encode_heads(
            enc,
            &self.index_query_norm,
            at(&state.open, tokens % group * self.index_row() * F32),
            HeadLayout::row(heads, width),
            &turns.token,
            at(&vectors.index_queries, 0),
        )?;
        attention.encode_scores(
            enc,
            &vectors.index_queries,
            heads,
            IndexKeys {
                keys: &state.index,
                count: whole,
                width,
            },
            (width as f32).sqrt().recip(),
            scores,
        )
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
