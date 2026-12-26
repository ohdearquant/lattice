//! Attention over the token groups an index selects, and over the tokens of the open group.
//!
//! Consecutive tokens form groups of a fixed size, and each whole group has one index key. A token
//! reads the groups whose keys score highest against its index queries, up to the token budget,
//! and every token after the last whole group. A group the token itself completes competes with
//! the others, so a token may end up not reading itself.

use lattice_compute::attention::gdn::sigmoid;
use lattice_inference_core::InferenceError;

use super::load::Loader;
use super::ops::{Linear, RmsNorm, add_scaled, dot, softmax, top_indices};
use crate::config::{Qwen4TextConfig, RopeConfig, SparseAttentionConfig};

/// The rotary position embedding of one token.
#[derive(Debug, Clone)]
struct Rotation {
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rotation {
    /// Of every three frequencies the second follows the height position and the third the width
    /// position, as far as their sections reach. All others follow the temporal position.
    fn new(rope: &RopeConfig, position: [usize; 3]) -> Self {
        let (sin, cos) = (0..rope.rotary_dim / 2)
            .map(|index| {
                let axis = match index % 3 {
                    axis @ (1 | 2) if index < 3 * rope.sections[axis] => axis,
                    _ => 0,
                };
                let exponent = (2 * index) as f64 / rope.rotary_dim as f64;
                let frequency = rope.theta.powf(-exponent) as f32;
                (position[axis] as f32 * frequency).sin_cos()
            })
            .unzip();
        Self { cos, sin }
    }

    /// Rotate the leading values of a head. Value `i` pairs with value `i + rotary_dim / 2`.
    fn apply(&self, head: &mut [f32]) {
        let (first, second) = head.split_at_mut(self.cos.len());
        let pairs = first.iter_mut().zip(second);
        for ((a, b), (cos, sin)) in pairs.zip(self.cos.iter().zip(&self.sin)) {
            (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
        }
    }
}

/// The tokens after the last whole group.
#[derive(Debug)]
struct OpenGroup {
    tokens: usize,
    key_sum: Vec<f32>,
    /// Rotation of the first token, which the group key takes.
    rotation: Rotation,
}

/// Scores the whole groups against each token.
#[derive(Debug)]
struct GroupIndex {
    query_key: Linear,
    query_norm: RmsNorm,
    key_norm: RmsNorm,
    head_dim: usize,
    group_size: usize,
    max_groups: usize,
    keys: Vec<f32>,
    open: Option<OpenGroup>,
}

impl GroupIndex {
    fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        config: &Qwen4TextConfig,
    ) -> Result<Self, InferenceError> {
        let sparse = &config.sparse_attention;
        let width = sparse.index_head_dim;
        Ok(Self {
            query_key: loader.linear(
                &format!("{prefix}.index_qk_proj.weight"),
                (sparse.index_query_heads + 1) * width,
                config.hidden_size,
            )?,
            query_norm: loader.norm(&format!("{prefix}.q_layernorm.weight"), width, width)?,
            key_norm: loader.norm(&format!("{prefix}.k_layernorm.weight"), width, width)?,
            head_dim: width,
            group_size: sparse.group_size,
            max_groups: sparse.token_budget / sparse.group_size,
            keys: Vec::new(),
            open: None,
        })
    }

    /// Take in one token and return the whole groups it reads, in order.
    fn step(&mut self, input: &[f32], rotation: &Rotation) -> Vec<usize> {
        let width = self.head_dim;
        // The query heads, then the only key head.
        let mut queries = self.query_key.apply(input);
        let key = queries.split_off(queries.len() - width);
        self.add_key(&key, rotation);
        for query in queries.chunks_exact_mut(width) {
            self.query_norm.normalize(query);
            rotation.apply(query);
        }
        let scale = (width as f32).sqrt().recip();
        let scores: Vec<f32> = self
            .keys
            .chunks_exact(width)
            .map(|key| {
                let heads = queries.chunks_exact(width);
                heads.map(|query| dot(query, key).max(0.0)).sum::<f32>() * scale
            })
            .collect();
        let mut groups = top_indices(&scores, self.max_groups);
        groups.sort_unstable();
        groups
    }

    /// The key of a whole group is the normalised mean of its tokens' keys.
    fn add_key(&mut self, key: &[f32], rotation: &Rotation) {
        let open = self.open.get_or_insert_with(|| OpenGroup {
            tokens: 0,
            key_sum: vec![0.0; key.len()],
            rotation: rotation.clone(),
        });
        open.tokens += 1;
        add_scaled(&mut open.key_sum, key, 1.0);
        if open.tokens < self.group_size {
            return;
        }
        for value in &mut open.key_sum {
            *value /= self.group_size as f32;
        }
        self.key_norm.normalize(&mut open.key_sum);
        open.rotation.apply(&mut open.key_sum);
        self.keys.extend_from_slice(&open.key_sum);
        self.open = None;
    }
}

#[derive(Debug)]
pub(super) struct SparseAttention {
    config: SparseAttentionConfig,
    rope: RopeConfig,
    query_gate: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    query_norm: RmsNorm,
    key_norm: RmsNorm,
    index: GroupIndex,
    /// Rotated keys and values of every token so far.
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl SparseAttention {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        config: &Qwen4TextConfig,
    ) -> Result<Self, InferenceError> {
        let sparse = &config.sparse_attention;
        let (width, hidden) = (sparse.head_dim, config.hidden_size);
        let queries = sparse.num_heads * width;
        let keys = sparse.num_kv_heads * width;
        let name = |tensor: &str| format!("{prefix}.{tensor}.weight");
        Ok(Self {
            query_gate: loader.linear(&name("q_proj"), 2 * queries, hidden)?,
            key: loader.linear(&name("k_proj"), keys, hidden)?,
            value: loader.linear(&name("v_proj"), keys, hidden)?,
            output: loader.linear(&name("o_proj"), hidden, queries)?,
            query_norm: loader.norm(&name("q_norm"), width, width)?,
            key_norm: loader.norm(&name("k_norm"), width, width)?,
            index: GroupIndex::load(loader, &format!("{prefix}.indexer"), config)?,
            config: sparse.clone(),
            rope: config.rope.clone(),
            keys: Vec::new(),
            values: Vec::new(),
        })
    }

    pub(super) fn reset(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.index.keys.clear();
        self.index.open = None;
    }

    /// The output for one token and the whole groups it read, in order.
    pub(super) fn step(&mut self, input: &[f32], position: [usize; 3]) -> (Vec<f32>, Vec<usize>) {
        let sparse = &self.config;
        let width = sparse.head_dim;
        let rotation = Rotation::new(&self.rope, position);
        let mut keys = self.key.apply(input);
        for key in keys.chunks_exact_mut(width) {
            self.key_norm.normalize(key);
            rotation.apply(key);
        }
        self.keys.extend(keys);
        self.values.extend(self.value.apply(input));

        let token_width = sparse.num_kv_heads * width;
        let tokens = self.keys.len() / token_width;
        let groups = self.index.step(input, &rotation);
        let open = tokens - tokens % sparse.group_size..tokens;
        let visible: Vec<usize> = groups
            .iter()
            .flat_map(|group| group * sparse.group_size..(group + 1) * sparse.group_size)
            .chain(open)
            .collect();

        let query_heads_per_key = sparse.num_heads / sparse.num_kv_heads;
        let scale = (width as f32).sqrt().recip();
        let mut attended = vec![0.0; sparse.num_heads * width];
        // Each head stores its query, then the gate of its output.
        let mut query_gate = self.query_gate.apply(input);
        let heads = query_gate.chunks_exact_mut(2 * width);
        for (head, (query_gate, output)) in heads.zip(attended.chunks_exact_mut(width)).enumerate()
        {
            let (query, gate) = query_gate.split_at_mut(width);
            self.query_norm.normalize(query);
            rotation.apply(query);
            let of_token = |token: usize| {
                let start = token * token_width + head / query_heads_per_key * width;
                start..start + width
            };
            let mut weights: Vec<f32> = visible
                .iter()
                .map(|&token| dot(query, &self.keys[of_token(token)]) * scale)
                .collect();
            softmax(&mut weights);
            for (&token, weight) in visible.iter().zip(weights) {
                add_scaled(output, &self.values[of_token(token)], weight);
            }
            for (value, gate) in output.iter_mut().zip(gate) {
                *value *= sigmoid(*gate);
            }
        }
        (self.output.apply(&attended), groups)
    }
}
