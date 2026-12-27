//! Adds rows of the n-gram table to the residual streams.

mod file_rows;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;

use lattice_compute::attention::gdn::sigmoid;
use lattice_compute::forward::cpu::weight_matrix::{CpuWeightStore, WeightMatrix};
use lattice_inference_core::InferenceError;
use lattice_weights::TensorSource;

use self::file_rows::FileRows;
use super::NgramFiles;
use super::load::Loader;
use super::ops::{Linear, RmsNorm, dot, silu};
use crate::config::{NgramConfig, Qwen4TextConfig};
use crate::ngram::NgramTable;
use crate::tensors::DECODER;

#[derive(Debug)]
enum Rows {
    Resident(Vec<WeightMatrix>),
    Disk(FileRows),
}

/// Reads the rows of the n-gram table that belong to a token.
#[derive(Debug)]
pub struct NgramRows {
    table: NgramTable,
    /// The token that ends a sequence. It also stands in for tokens before the first one.
    separator: u32,
    /// Consecutive rows of the table.
    shards: Rows,
    shard_rows: usize,
    row_width: usize,
    /// How many tokens before the current one a row depends on.
    reach: usize,
    row_ids: Vec<u64>,
    embedding: Vec<f32>,
}

impl NgramRows {
    /// Hold the whole table in memory. Returns `None` if the model has none.
    ///
    /// # Errors
    ///
    /// Returns an error if a tensor cannot be read or has another shape than the configuration
    /// gives it.
    pub fn load(
        config: &Qwen4TextConfig,
        source: &mut dyn TensorSource,
        store: CpuWeightStore,
    ) -> Result<Option<Self>, InferenceError> {
        Self::open(&mut Loader::new(config, source, store), config, None)
    }

    /// Without `files` the whole table is held in memory.
    pub(super) fn open(
        loader: &mut Loader<'_>,
        config: &Qwen4TextConfig,
        files: Option<NgramFiles<'_>>,
    ) -> Result<Option<Self>, InferenceError> {
        if let Some(files) = files {
            return Self::from_files(config, files);
        }
        Self::build(config, |names, shape| {
            names
                .map(|name| loader.matrix(&name, &shape))
                .collect::<Result<_, _>>()
                .map(Rows::Resident)
        })
    }

    pub(crate) fn from_files(
        config: &Qwen4TextConfig,
        files: NgramFiles<'_>,
    ) -> Result<Option<Self>, InferenceError> {
        Self::build(config, |names, shape| {
            FileRows::open(files, names, shape).map(Rows::Disk)
        })
    }

    fn build(
        config: &Qwen4TextConfig,
        load: impl FnOnce(&mut dyn Iterator<Item = String>, [usize; 2]) -> Result<Rows, InferenceError>,
    ) -> Result<Option<Self>, InferenceError> {
        let (Some(ngram), Some(&separator)) = (&config.ngram, config.eos_token_ids.first()) else {
            return Ok(None);
        };
        let table = NgramTable::new(ngram, config.vocab_size);
        let shard_rows = table.table_rows as usize / ngram.shards;
        let shape = [shard_rows, ngram.head_dim()];
        let mut names = (0..ngram.shards).map(|shard| {
            format!(
                "{DECODER}.layers.{}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight",
                ngram.layer
            )
        });
        let shards = load(&mut names, shape)?;
        Ok(Some(Self {
            table,
            separator,
            shards,
            shard_rows,
            row_width: ngram.head_dim(),
            reach: ngram.max_ngram - 1,
            row_ids: Vec::with_capacity(ngram.num_heads()),
            embedding: vec![0.0; ngram.embed_dim],
        }))
    }

    /// Whether a model with `config` reads the same rows for every token. Another checkpoint of
    /// the same shape does too, and its values are not compared.
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub(crate) fn fits(&self, config: &Qwen4TextConfig) -> bool {
        config.eos_token_ids.first() == Some(&self.separator)
            && config.ngram_table().as_ref() == Some(&self.table)
            && config
                .ngram
                .as_ref()
                .is_some_and(|ngram| ngram.head_dim() == self.row_width)
    }

    /// The rows for `token`, one after another. `before` holds the tokens of its sequence before
    /// it, newest first, and like it they lie inside the vocabulary.
    pub(crate) fn look_up(
        &mut self,
        token: u32,
        before: &VecDeque<u32>,
    ) -> Result<&[f32], InferenceError> {
        self.table.rows(
            std::iter::once(&token).chain(before),
            self.separator,
            &mut self.row_ids,
        );
        let rows = self.row_ids.iter();
        for (&row, values) in rows.zip(self.embedding.chunks_exact_mut(self.row_width)) {
            let row = row as usize;
            let (shard, local) = (row / self.shard_rows, row % self.shard_rows);
            match &mut self.shards {
                Rows::Resident(matrices) => matrices[shard].copy_row_into(local, values),
                Rows::Disk(files) => files.read(shard, local, values)?,
            }
        }
        Ok(&self.embedding)
    }

    /// Add `token` to `before`, and drop the tokens that no later row depends on.
    pub(crate) fn remember(&self, token: u32, before: &mut VecDeque<u32>) {
        before.push_front(token);
        before.truncate(self.reach);
    }
}

#[derive(Debug)]
pub(super) struct NgramLayer {
    config: NgramConfig,
    rows: NgramRows,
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
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        ngram: &NgramConfig,
        config: &Qwen4TextConfig,
        rows: NgramRows,
    ) -> Result<Self, InferenceError> {
        let (width, hidden) = (config.residual_width(), config.hidden_size);
        let name = |tensor: &str| format!("{prefix}.{tensor}.weight");
        Ok(Self {
            rows,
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
        let embedding = self.rows.look_up(token, &self.tokens)?;
        let mut keys = self.key.apply(embedding);
        let value = self.value.apply(embedding);
        self.rows.remember(token, &mut self.tokens);

        self.key_norm.normalize(&mut keys);
        let mut queries = streams.to_vec();
        self.query_norm.normalize(&mut queries);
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
}

/// The square root of the magnitude, with the sign of `x`. Zero stays zero.
fn signed_root(x: f32) -> f32 {
    if x == 0.0 {
        return 0.0;
    }
    x.abs().max(1e-6).sqrt().copysign(x)
}
