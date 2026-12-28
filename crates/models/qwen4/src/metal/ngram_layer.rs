//! Adds rows of the n-gram table to the residual streams.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::context::floats;
use lattice_metal_runtime::conv::{CausalConv, ConvActivation, ConvSizes};
use lattice_metal_runtime::norm::GroupNorm;
use metal::{Buffer, Device};

use super::Pass;
use super::invalid;
use super::weights::{Loader, Projection};
use crate::config::{NgramConfig, Qwen4TextConfig};

pub(super) struct NgramLayer {
    key: Projection,
    value: Projection,
    key_norm: GroupNorm,
    query_norm: GroupNorm,
    filter_norm: GroupNorm,
    filter: CausalConv,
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
        let name = |tensor: &str| format!("{prefix}.{tensor}.weight");
        let filter = loader.f32(&name("conv1d"), &[width, 1, ngram.conv_kernel])?;
        Ok(Self {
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
        })
    }

    /// Room for what a sequence keeps: earlier inputs of the filter.
    pub(super) fn state(&self, device: &Device) -> Result<Buffer, InferenceError> {
        floats(device, "kept n-gram values", &[self.filter.kept_values()])
    }

    pub(super) fn encode(&self, pass: &Pass<'_>, kept: &Buffer) -> Result<(), InferenceError> {
        let (enc, kernels, s) = (pass.enc, pass.kernels, pass.streams);
        let embedding = s
            .embedding
            .as_ref()
            .ok_or_else(|| invalid("missing n-gram rows".into()))?;
        let [projected, keys, gated] = &s.scratch;
        self.key.encode(pass, embedding, projected)?;
        let norm = &kernels.norm;
        norm.encode_rows(enc, &self.key_norm, pass.count, projected, keys)?;
        let queries = projected;
        norm.encode_rows(enc, &self.query_norm, pass.count, &s.values, queries)?;
        self.value.encode(pass, embedding, &s.mixed)?;
        kernels.ngram_gate(enc, [keys, queries, &s.mixed], gated, pass.rows());
        let (normalized, filtered) = (keys, queries);
        norm.encode_rows(enc, &self.filter_norm, pass.count, gated, normalized)?;
        kernels.conv.encode_rows(
            enc,
            &self.filter,
            pass.tokens,
            pass.count,
            normalized,
            kept,
            filtered,
        )?;
        kernels.ngram_add(enc, &s.values, [gated, filtered], pass.rows());
        Ok(())
    }
}
