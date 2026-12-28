//! The parallel residual streams and the gates that mix them.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::context::floats;
use lattice_metal_runtime::half::HalfInputs;
use lattice_metal_runtime::norm::GroupNorm;
use metal::{Buffer, Device};

use super::Pass;
use super::kernels::Rows;
use super::weights::{Loader, Projection};
use crate::config::Qwen4TextConfig;

/// Scratch has one writer. Each block borrows the same three large vectors
/// once the previous block's last reader has finished on the serial encoder.
pub(super) struct Streams {
    pub(super) values: Buffer,
    pub(super) scratch: [Buffer; 3],
    narrow: Buffer,
    weights: Buffer,
    pub(super) mixed: Buffer,
    pub(super) output: Buffer,
    pub(super) alpha: Buffer,
    pub(super) beta: Buffer,
    pub(super) embedding: Option<Buffer>,
    /// Room for the inputs of one product at a time, for the kernels that round them.
    pub(super) rounded: Option<HalfInputs>,
    pub(super) rows: Rows,
    rank: u32,
}

impl Streams {
    pub(super) fn new(
        device: &Device,
        config: &Qwen4TextConfig,
        capacity: usize,
        round: bool,
    ) -> Result<Self, InferenceError> {
        let (hidden, residual) = (config.hidden_size, &config.residual);
        let width = config.residual_width();
        let (l, s) = (&config.linear_attention, &config.sparse_attention);
        let values = l.value_width();
        let projected = 2 * l.key_width() + values;
        let q = s.num_heads * s.head_dim;
        let index = s.index_query_heads * s.index_head_dim;
        let inner = super::moe::inner(config);
        let large = width.max(projected);
        let rows = |name, n| floats(device, name, &[capacity, n]);
        let scratch = [
            rows(
                "projections and expert products",
                large.max(2 * q).max(inner),
            )?,
            rows(
                "filtered projections and index",
                large.max(index + s.index_head_dim),
            )?,
            rows(
                "gates and attention outputs",
                values
                    .max(q)
                    .max(if config.ngram.is_some() { width } else { 0 }),
            )?,
        ];
        Ok(Self {
            values: rows("residual streams", width)?,
            scratch,
            narrow: rows("narrow mixing gates", residual.rank)?,
            weights: rows("stream weights", residual.streams)?,
            mixed: rows("block input", hidden)?,
            output: rows("block output", hidden)?,
            alpha: rows("linear decay", l.num_value_heads)?,
            beta: rows("linear write gates", l.num_value_heads)?,
            embedding: config
                .ngram
                .as_ref()
                .map(|n| rows("n-gram rows", n.embed_dim))
                .transpose()?,
            rounded: if round {
                // The widest input of a projection.
                let ngram = config.ngram.as_ref().map_or(0, |n| n.embed_dim);
                let widest = width.max(values).max(q).max(residual.rank).max(ngram);
                Some(HalfInputs::new(device, capacity, widest)?)
            } else {
                None
            },
            rows: Rows {
                width: hidden as u32,
                rows: residual.streams as u32,
                count: 1,
            },
            rank: residual.rank as u32,
        })
    }
}

impl Pass<'_> {
    pub(super) fn rows(&self) -> Rows {
        Rows {
            count: self.count as u32,
            ..self.streams.rows
        }
    }
}

/// Mixes the residual streams into one vector as wide as the hidden size.
pub(super) struct ResidualMixer {
    norm: GroupNorm,
    down: Projection,
    up: Projection,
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
            ..pass.rows()
        };
        let [normalized, gates, _] = &streams.scratch;
        kernels
            .norm
            .encode_rows(enc, &self.norm, pass.count, &streams.values, normalized)?;
        self.down.encode(pass, normalized, &streams.narrow)?;
        kernels.silu_mean(enc, &streams.narrow, narrow);
        self.up.encode(pass, &streams.narrow, gates)?;
        kernels.mix(enc, [normalized, gates], &streams.mixed, pass.rows());
        Ok(())
    }
}

/// Runs one block on the mixed streams and adds its output back to every stream.
pub(super) struct ResidualBlock {
    mixer: ResidualMixer,
    inject: Projection,
}

impl ResidualBlock {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        config: &Qwen4TextConfig,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            mixer: ResidualMixer::load(loader, prefix, config)?,
            inject: loader.dense(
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
        self.inject
            .encode(pass, &streams.scratch[0], &streams.weights)?;
        block()?;
        kernels.inject(
            enc,
            &streams.values,
            [&streams.output, &streams.weights],
            pass.rows(),
        );
        Ok(())
    }
}
