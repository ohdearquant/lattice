//! Adds rows of the n-gram table to the residual streams.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::conv::{CausalConv, ConvActivation, ConvSizes};
use lattice_metal_runtime::norm::GroupNorm;
use lattice_metal_runtime::q4::Q4Matrix;
use metal::{Buffer, Device};

use super::Pass;
use super::context::floats;
use super::weights::Loader;
use crate::config::{NgramConfig, Qwen4TextConfig};

pub(super) struct NgramLayer {
    /// The rows of the token, one after another.
    pub(super) embedding: Buffer,
    key: Q4Matrix,
    value: Q4Matrix,
    key_norm: GroupNorm,
    query_norm: GroupNorm,
    filter_norm: GroupNorm,
    filter: CausalConv,
    projected: Buffer,
    keys: Buffer,
    queries: Buffer,
    values: Buffer,
    gated: Buffer,
    normalized: Buffer,
    filtered: Buffer,
}

impl NgramLayer {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        ngram: &NgramConfig,
        config: &Qwen4TextConfig,
    ) -> Result<Self, InferenceError> {
        let (streams, hidden) = (config.residual.streams, config.hidden_size);
        let width = config.residual_width();
        let device = loader.device;
        let name = |tensor: &str| format!("{prefix}.{tensor}.weight");
        let vector = |label: &str| floats(device, label, &[streams, hidden]);
        let filter = loader.f32(&name("conv1d"), &[width, 1, ngram.conv_kernel])?;
        Ok(Self {
            embedding: floats(device, "n-gram rows", &[ngram.embed_dim])?,
            key: loader.q4(&name("key_proj"), width, ngram.embed_dim)?,
            value: loader.q4(&name("value_proj"), hidden, ngram.embed_dim)?,
            key_norm: loader.norm(&name("norm_key"), streams, hidden)?,
            query_norm: loader.norm(&name("norm_query"), streams, hidden)?,
            filter_norm: loader.norm(&name("norm_conv"), streams, hidden)?,
            // The taps lie `max_ngram` tokens apart.
            filter: CausalConv::new(
                &filter,
                ConvSizes {
                    channels: width,
                    taps: ngram.conv_kernel,
                    dilation: ngram.max_ngram,
                },
                ConvActivation::Silu,
            )?,
            projected: vector("n-gram projection")?,
            keys: vector("n-gram keys")?,
            queries: vector("n-gram queries")?,
            values: floats(device, "n-gram values", &[hidden])?,
            gated: vector("gated n-gram values")?,
            normalized: vector("normalized n-gram values")?,
            filtered: vector("filtered n-gram values")?,
        })
    }

    /// Room for what a sequence keeps: earlier inputs of the filter.
    pub(super) fn state(&self, device: &Device) -> Result<Buffer, InferenceError> {
        floats(device, "kept n-gram values", &[self.filter.kept_values()])
    }

    pub(super) fn encode(&self, pass: &Pass<'_>, kept: &Buffer) -> Result<(), InferenceError> {
        let Pass {
            enc,
            kernels,
            streams,
            tokens,
        } = pass;
        let (q4, norm) = (&kernels.q4, &kernels.norm);
        q4.encode(enc, &self.key, &self.embedding, &self.projected)?;
        norm.encode(enc, &self.key_norm, &self.projected, &self.keys)?;
        norm.encode(enc, &self.query_norm, &streams.values, &self.queries)?;
        q4.encode(enc, &self.value, &self.embedding, &self.values)?;
        kernels.ngram_gate(
            enc,
            [&self.keys, &self.queries, &self.values],
            &self.gated,
            streams.rows,
        );
        norm.encode(enc, &self.filter_norm, &self.gated, &self.normalized)?;
        kernels.conv.encode(
            enc,
            &self.filter,
            *tokens,
            &self.normalized,
            kept,
            &self.filtered,
        )?;
        kernels.ngram_add(
            enc,
            &streams.values,
            [&self.gated, &self.filtered],
            streams.rows,
        );
        Ok(())
    }
}
