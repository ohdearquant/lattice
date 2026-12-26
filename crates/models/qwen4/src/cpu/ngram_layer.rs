//! Adds rows of the n-gram table to the residual streams.

use std::collections::VecDeque;

use lattice_compute::attention::gdn::sigmoid;
use lattice_compute::forward::cpu::weight_matrix::WeightMatrix;
use lattice_inference_core::InferenceError;

use super::load::Loader;
use super::ops::{Linear, RmsNorm, dot, silu};
use crate::config::{NgramConfig, Qwen4TextConfig};
use crate::ngram::NgramTable;

#[derive(Debug)]
pub(super) struct NgramLayer {
    config: NgramConfig,
    table: NgramTable,
    /// The token that ends a sequence. It also stands in for tokens before the first one.
    separator: u32,
    /// Consecutive rows of the table.
    shards: Vec<WeightMatrix>,
    shard_rows: usize,
    key: Linear,
    value: Linear,
    key_norm: RmsNorm,
    query_norm: RmsNorm,
    conv_norm: RmsNorm,
    conv: Vec<f32>,
    hidden: usize,
    /// The latest tokens, newest first.
    tokens: VecDeque<u32>,
    /// Inputs of the convolution, newest first.
    conv_inputs: VecDeque<Vec<f32>>,
}

impl NgramLayer {
    /// `separator` is the first end-of-sequence token of the configuration.
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        ngram: &NgramConfig,
        config: &Qwen4TextConfig,
        separator: u32,
    ) -> Result<Self, InferenceError> {
        let (width, hidden) = (config.residual_width(), config.hidden_size);
        let table = NgramTable::new(ngram, config.vocab_size);
        let shard_rows = table.table_rows as usize / ngram.shards;
        let shards = (0..ngram.shards)
            .map(|shard| {
                loader.matrix(
                    &format!("{prefix}.ple_embedding.ngram_embedding.shard_{shard}.weight"),
                    &[shard_rows, ngram.head_dim()],
                )
            })
            .collect::<Result<_, _>>()?;
        let name = |tensor: &str| format!("{prefix}.{tensor}.weight");
        Ok(Self {
            table,
            separator,
            shards,
            shard_rows,
            key: loader.linear(&name("key_proj"), width, ngram.embed_dim)?,
            value: loader.linear(&name("value_proj"), hidden, ngram.embed_dim)?,
            key_norm: loader.norm(&name("norm_key"), width, hidden)?,
            query_norm: loader.norm(&name("norm_query"), width, hidden)?,
            conv_norm: loader.norm(&name("norm_conv"), width, hidden)?,
            conv: loader.values(&name("conv1d"), &[width, 1, ngram.conv_kernel])?,
            hidden,
            config: ngram.clone(),
            tokens: VecDeque::new(),
            conv_inputs: VecDeque::new(),
        })
    }

    pub(super) fn reset(&mut self) {
        self.tokens.clear();
        self.conv_inputs.clear();
    }

    pub(super) fn step(&mut self, streams: &mut [f32], token: u32) {
        self.tokens.push_front(token);
        self.tokens.truncate(self.config.max_ngram);
        let embedding = self.embedding();

        let mut keys = self.key.apply(&embedding);
        self.key_norm.normalize(&mut keys);
        let mut queries = streams.to_vec();
        self.query_norm.normalize(&mut queries);
        let value = self.value.apply(&embedding);
        let scale = (self.hidden as f32).sqrt().recip();
        let gated: Vec<f32> = keys
            .chunks_exact(self.hidden)
            .zip(queries.chunks_exact(self.hidden))
            .flat_map(|(key, query)| {
                let gate = sigmoid(signed_root(dot(key, query) * scale));
                value.iter().map(move |value| gate * value)
            })
            .collect();

        let mut normalized = gated.clone();
        self.conv_norm.normalize(&mut normalized);
        // The taps lie `max_ngram` tokens apart.
        let (kernel, dilation) = (self.config.conv_kernel, self.config.max_ngram);
        self.conv_inputs.push_front(normalized);
        self.conv_inputs.truncate((kernel - 1) * dilation + 1);
        let taps = self.conv.chunks_exact(kernel);
        for (index, ((stream, gated), taps)) in streams.iter_mut().zip(gated).zip(taps).enumerate()
        {
            let inputs = self.conv_inputs.iter().step_by(dilation);
            let filtered: f32 = taps
                .iter()
                .rev()
                .zip(inputs)
                .map(|(tap, input)| tap * input[index])
                .sum();
            *stream += gated + silu(filtered);
        }
    }

    /// The rows the latest token reads, one after another.
    fn embedding(&mut self) -> Vec<f32> {
        let rows = self
            .table
            .rows(self.tokens.make_contiguous(), self.separator);
        let mut embedding = vec![0.0; self.config.embed_dim];
        for (row, values) in rows
            .into_iter()
            .zip(embedding.chunks_exact_mut(self.config.head_dim()))
        {
            let row = row as usize;
            self.shards[row / self.shard_rows].copy_row_into(row % self.shard_rows, values);
        }
        embedding
    }
}

/// The square root of the magnitude, with the sign of `x`. Zero stays zero.
fn signed_root(x: f32) -> f32 {
    if x == 0.0 {
        return 0.0;
    }
    x.abs().max(1e-6).sqrt().copysign(x)
}
