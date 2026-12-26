//! The parallel residual streams and the gates that mix them.

use lattice_compute::attention::gdn::sigmoid;
use lattice_inference_core::InferenceError;

use super::load::Loader;
use super::ops::{Linear, RmsNorm, add_scaled, silu};
use crate::config::Qwen4TextConfig;

/// Mixes the residual streams into one vector as wide as the hidden size.
#[derive(Debug)]
pub(super) struct ResidualMixer {
    norm: RmsNorm,
    down: Linear,
    up: Linear,
    streams: usize,
}

impl ResidualMixer {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        config: &Qwen4TextConfig,
    ) -> Result<Self, InferenceError> {
        let width = config.residual_width();
        let rank = config.residual.rank;
        Ok(Self {
            norm: loader.norm(
                &format!("{prefix}.hc_norm.weight"),
                width,
                config.hidden_size,
            )?,
            down: loader.linear(
                &format!("{prefix}.input_mix_weight_down.weight"),
                rank,
                width,
            )?,
            up: loader.linear(&format!("{prefix}.input_mix_weight_up.weight"), width, rank)?,
            streams: config.residual.streams,
        })
    }

    pub(super) fn mix(&self, streams: &[f32]) -> Vec<f32> {
        self.mix_normalized(&self.normalized(streams))
    }

    fn normalized(&self, streams: &[f32]) -> Vec<f32> {
        let mut normalized = streams.to_vec();
        self.norm.normalize(&mut normalized);
        normalized
    }

    /// The mean over the streams, each value weighted by its own gate.
    fn mix_normalized(&self, normalized: &[f32]) -> Vec<f32> {
        let count = self.streams as f32;
        let mut narrow = self.down.apply(normalized);
        for value in &mut narrow {
            *value = silu(*value / count);
        }
        let gates = self.up.apply(&narrow);
        let hidden = normalized.len() / self.streams;
        let mut mixed = vec![0.0; hidden];
        for (stream, gates) in normalized
            .chunks_exact(hidden)
            .zip(gates.chunks_exact(hidden))
        {
            for ((mixed, value), gate) in mixed.iter_mut().zip(stream).zip(gates) {
                *mixed += sigmoid(*gate) * value / count;
            }
        }
        mixed
    }
}

/// Runs one block on the mixed streams and adds its output back to every stream.
#[derive(Debug)]
pub(super) struct ResidualBlock {
    mixer: ResidualMixer,
    inject: Linear,
}

impl ResidualBlock {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        config: &Qwen4TextConfig,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            mixer: ResidualMixer::load(loader, prefix, config)?,
            inject: loader.linear(
                &format!("{prefix}.block_inject_weight.weight"),
                config.residual.streams,
                config.residual_width(),
            )?,
        })
    }

    /// `block` maps the mixed input to its output and whatever else the caller wants to keep.
    pub(super) fn run<T>(
        &self,
        streams: &mut [f32],
        block: impl FnOnce(&[f32]) -> (Vec<f32>, T),
    ) -> T {
        let normalized = self.mixer.normalized(streams);
        let count = self.mixer.streams as f32;
        let weights = self.inject.apply(&normalized);
        let (output, kept) = block(&self.mixer.mix_normalized(&normalized));
        for (stream, weight) in streams.chunks_exact_mut(output.len()).zip(weights) {
            add_scaled(stream, &output, 2.0 * sigmoid(weight / count));
        }
        kept
    }
}
