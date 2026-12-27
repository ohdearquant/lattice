//! The parallel residual streams and the gates that mix them.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::dense::DenseMatrix;
use lattice_metal_runtime::norm::GroupNorm;
use lattice_metal_runtime::q4::Q4Matrix;
use metal::{Buffer, Device};

use super::Pass;
use super::context::floats;
use super::kernels::Rows;
use super::weights::Loader;
use crate::config::Qwen4TextConfig;

/// The residual streams of one token, and the vectors on the way into and out of a block.
pub(super) struct Streams {
    /// One row of values for each stream.
    pub(super) values: Buffer,
    normalized: Buffer,
    narrow: Buffer,
    gates: Buffer,
    weights: Buffer,
    /// Input of a block.
    pub(super) mixed: Buffer,
    /// Output of a block.
    pub(super) output: Buffer,
    pub(super) rows: Rows,
    rank: u32,
}

impl Streams {
    pub(super) fn new(device: &Device, config: &Qwen4TextConfig) -> Result<Self, InferenceError> {
        let (hidden, residual) = (config.hidden_size, &config.residual);
        let streams = [residual.streams, hidden];
        Ok(Self {
            values: floats(device, "residual streams", &streams)?,
            normalized: floats(device, "normalized streams", &streams)?,
            narrow: floats(device, "narrow mixing gates", &[residual.rank])?,
            gates: floats(device, "mixing gates", &streams)?,
            weights: floats(device, "stream weights", &[residual.streams])?,
            mixed: floats(device, "block input", &[hidden])?,
            output: floats(device, "block output", &[hidden])?,
            rows: Rows {
                width: hidden as u32,
                rows: residual.streams as u32,
            },
            rank: residual.rank as u32,
        })
    }
}

/// Mixes the residual streams into one vector as wide as the hidden size.
pub(super) struct ResidualMixer {
    norm: GroupNorm,
    down: Q4Matrix,
    up: Q4Matrix,
}

impl ResidualMixer {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        config: &Qwen4TextConfig,
    ) -> Result<Self, InferenceError> {
        let (width, rank) = (config.residual_width(), config.residual.rank);
        Ok(Self {
            norm: loader.norm(
                &format!("{prefix}.hc_norm.weight"),
                config.residual.streams,
                config.hidden_size,
            )?,
            down: loader.q4(
                &format!("{prefix}.input_mix_weight_down.weight"),
                rank,
                width,
            )?,
            up: loader.q4(&format!("{prefix}.input_mix_weight_up.weight"), width, rank)?,
        })
    }

    /// From the streams to the mean over them, each value weighted by its own gate.
    pub(super) fn encode(&self, pass: &Pass<'_>) -> Result<(), InferenceError> {
        let Pass {
            enc,
            kernels,
            streams,
            ..
        } = pass;
        let narrow = Rows {
            width: streams.rank,
            ..streams.rows
        };
        kernels
            .norm
            .encode(enc, &self.norm, &streams.values, &streams.normalized)?;
        kernels
            .q4
            .encode(enc, &self.down, &streams.normalized, &streams.narrow)?;
        kernels.silu_mean(enc, &streams.narrow, narrow);
        kernels
            .q4
            .encode(enc, &self.up, &streams.narrow, &streams.gates)?;
        kernels.mix(
            enc,
            [&streams.normalized, &streams.gates],
            &streams.mixed,
            streams.rows,
        );
        Ok(())
    }
}

/// Runs one block on the mixed streams and adds its output back to every stream.
pub(super) struct ResidualBlock {
    mixer: ResidualMixer,
    inject: DenseMatrix,
}

impl ResidualBlock {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        config: &Qwen4TextConfig,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            mixer: ResidualMixer::load(loader, prefix, config)?,
            inject: loader.bf16(
                &format!("{prefix}.block_inject_weight.weight"),
                config.residual.streams,
                config.residual_width(),
            )?,
        })
    }

    /// Only the way from the streams to the input of the block, [`Streams::mixed`].
    pub(super) fn encode_input(&self, pass: &Pass<'_>) -> Result<(), InferenceError> {
        self.mixer.encode(pass)
    }

    /// `block` encodes the way from [`Streams::mixed`] to [`Streams::output`].
    pub(super) fn encode(
        &self,
        pass: &Pass<'_>,
        block: impl FnOnce() -> Result<(), InferenceError>,
    ) -> Result<(), InferenceError> {
        let Pass {
            enc,
            kernels,
            streams,
            ..
        } = pass;
        self.mixer.encode(pass)?;
        kernels
            .dense
            .encode(enc, &self.inject, &streams.normalized, &streams.weights)?;
        block()?;
        kernels.inject(
            enc,
            &streams.values,
            [&streams.output, &streams.weights],
            streams.rows,
        );
        Ok(())
    }
}
