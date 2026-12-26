//! Adds rows of the n-gram table to the residual streams.

mod file_rows;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;

use lattice_compute::attention::gdn::sigmoid;
use lattice_compute::forward::cpu::weight_matrix::WeightMatrix;
use lattice_inference_core::InferenceError;

use self::file_rows::FileRows;
use super::NgramFiles;
use super::load::Loader;
use super::ops::{Linear, RmsNorm, dot, silu};
use crate::config::{NgramConfig, Qwen4TextConfig};
use crate::ngram::NgramTable;

#[derive(Debug)]
enum Rows {
    Resident(Vec<WeightMatrix>),
    Disk(FileRows),
}

#[derive(Debug)]
pub(super) struct NgramLayer {
    config: NgramConfig,
    table: NgramTable,
    /// The token that ends a sequence. It also stands in for tokens before the first one.
    separator: u32,
    /// Consecutive rows of the table.
    shards: Rows,
    shard_rows: usize,
    row_ids: Vec<u64>,
    embedding: Vec<f32>,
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
        files: Option<NgramFiles<'_>>,
    ) -> Result<Self, InferenceError> {
        let (width, hidden) = (config.residual_width(), config.hidden_size);
        let table = NgramTable::new(ngram, config.vocab_size);
        let shard_rows = table.table_rows as usize / ngram.shards;
        let shape = [shard_rows, ngram.head_dim()];
        let names = (0..ngram.shards)
            .map(|shard| format!("{prefix}.ple_embedding.ngram_embedding.shard_{shard}.weight"));
        let shards = match files {
            Some(files) => Rows::Disk(FileRows::open(files, names, shape)?),
            None => Rows::Resident(
                names
                    .map(|name| loader.matrix(&name, &shape))
                    .collect::<Result<_, _>>()?,
            ),
        };
        let name = |tensor: &str| format!("{prefix}.{tensor}.weight");
        Ok(Self {
            table,
            separator,
            shards,
            shard_rows,
            row_ids: Vec::with_capacity(ngram.num_heads()),
            embedding: vec![0.0; ngram.embed_dim],
            key: loader.linear(&name("key_proj"), width, ngram.embed_dim)?,
            value: loader.linear(&name("value_proj"), hidden, ngram.embed_dim)?,
            key_norm: loader.norm(&name("norm_key"), width, hidden)?,
            query_norm: loader.norm(&name("norm_query"), width, hidden)?,
            conv_norm: loader.norm(&name("norm_conv"), width, hidden)?,
            conv: loader.values(&name("conv1d"), &[width, 1, ngram.conv_kernel])?,
            hidden,
            config: ngram.clone(),
            tokens: VecDeque::with_capacity(ngram.max_ngram),
            conv_inputs: VecDeque::new(),
        })
    }

    pub(super) fn reset(&mut self) {
        self.tokens.clear();
        self.conv_inputs.clear();
    }

    pub(super) fn step(&mut self, streams: &mut [f32], token: u32) -> Result<(), InferenceError> {
        // A failed read must leave the previous token and every recurrent state available for retry.
        self.prepare_embedding(token)?;
        self.tokens.push_front(token);
        self.tokens.truncate(self.config.max_ngram - 1);

        let mut keys = self.key.apply(&self.embedding);
        self.key_norm.normalize(&mut keys);
        let mut queries = streams.to_vec();
        self.query_norm.normalize(&mut queries);
        let value = self.value.apply(&self.embedding);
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
        Ok(())
    }

    /// The rows the latest token reads, one after another.
    fn prepare_embedding(&mut self, token: u32) -> Result<(), InferenceError> {
        self.table.rows(
            std::iter::once(&token).chain(&self.tokens),
            self.separator,
            &mut self.row_ids,
        );
        for (&row, values) in self
            .row_ids
            .iter()
            .zip(self.embedding.chunks_exact_mut(self.config.head_dim()))
        {
            let row = row as usize;
            let (shard, local) = (row / self.shard_rows, row % self.shard_rows);
            match &mut self.shards {
                Rows::Resident(matrices) => matrices[shard].copy_row_into(local, values),
                Rows::Disk(files) => files.read(shard, local, values)?,
            }
        }
        Ok(())
    }
}

/// The square root of the magnitude, with the sign of `x`. Zero stays zero.
fn signed_root(x: f32) -> f32 {
    if x == 0.0 {
        return 0.0;
    }
    x.abs().max(1e-6).sqrt().copysign(x)
}
