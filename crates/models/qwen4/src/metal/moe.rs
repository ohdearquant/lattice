//! The mixture-of-experts feed-forward block, with every expert in memory.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::experts::{
    ExpertBatch, ExpertLayer, ExpertOutput, ExpertRoute, ExpertVectors, GatedExpert, SlotMatrices,
};
use lattice_metal_runtime::q4::q4_matrix_bytes;
use metal::Device;

use super::Pass;
use super::invalid;
use super::weights::Loader;
use crate::config::Qwen4TextConfig;

/// Room for the inner values of the experts of one token, or for the scores of all experts.
pub(super) fn inner(config: &Qwen4TextConfig) -> usize {
    let m = &config.moe;
    m.expert_width
        .saturating_mul(m.experts_per_token)
        .max(m.shared_width)
        .max(m.num_experts)
}

/// The fewest tokens whose expert products round their factors on GPUs with matrix units.
///
/// Timed on Apple M5 Pro and M6 GPUs with experts of 2,048 by 512 values: up to 128 tokens spread
/// too thinly over the experts to fill the tiles, and the FP32 products are as fast or faster.
pub(super) const ROUNDED_ROWS: usize = 256;

/// The most values in an input of the expert products.
pub(super) fn widest(config: &Qwen4TextConfig) -> usize {
    let m = &config.moe;
    config.hidden_size.max(m.expert_width).max(m.shared_width)
}

pub(super) struct Records {
    routed: ExpertBatch,
    gate: ExpertBatch,
}

impl Records {
    pub(super) fn check(&self, count: usize) -> Result<(), InferenceError> {
        self.gate.check_rows(count)?;
        self.routed.check_rows(count)
    }

    pub(super) fn chosen(&self, row: usize) -> Result<Vec<usize>, InferenceError> {
        Ok(self.routed.read(row)?.into_iter().map(|e| e.id).collect())
    }
}

pub(super) struct Moe {
    shared: GatedExpert,
    shared_route: ExpertRoute,
    experts: ExpertLayer,
    route: ExpertRoute,
}

impl Moe {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        config: &Qwen4TextConfig,
    ) -> Result<Self, InferenceError> {
        let (moe, hidden, device) = (&config.moe, config.hidden_size, loader.device);
        let (experts, width) = (moe.num_experts, moe.expert_width);
        let name = |tensor: &str| format!("{prefix}.{tensor}");

        // The gate rows of an expert come before its up rows.
        let half = q4_matrix_bytes(width, hidden)?;
        let (buffer, offset) = loader
            .source
            .q4(&name("experts.gate_up_proj"), &[experts, 2 * width, hidden])?;
        let gate = SlotMatrices {
            buffer,
            offset,
            stride: 2 * half,
        };
        let up = SlotMatrices {
            offset: offset + half,
            ..gate.clone()
        };
        let (buffer, offset) = loader
            .source
            .q4(&name("experts.down_proj"), &[experts, hidden, width])?;
        let down = SlotMatrices {
            buffer,
            offset,
            stride: q4_matrix_bytes(hidden, width)?,
        };
        let router = loader.bf16(&name("gate.weight"), experts, hidden)?;
        let bank = loader.bank([hidden, width], experts, [gate, up, down])?;

        let width = moe.shared_width;
        let mut single = |tensor: &str, shape: [usize; 2]| {
            let name = name(&format!("shared_expert.{tensor}_proj.weight"));
            let (buffer, offset) = loader.source.q4(&name, &shape)?;
            Ok::<_, InferenceError>(SlotMatrices {
                buffer,
                offset,
                stride: 0,
            })
        };
        let matrices = [
            single("gate", [width, hidden])?,
            single("up", [width, hidden])?,
            single("down", [hidden, width])?,
        ];
        let shared = loader.bank([hidden, width], 1, matrices)?;
        let shared_gate = loader.bf16(&name("shared_expert_gate.weight"), 1, hidden)?;
        Ok(Self {
            shared: GatedExpert::new(shared, shared_gate)?,
            shared_route: ExpertRoute::new(device, 1)?,
            experts: ExpertLayer::new(device, bank, router, moe.experts_per_token)?,
            route: ExpertRoute::new(device, moe.experts_per_token)?,
        })
    }

    /// Storage for prompts of up to `capacity` tokens. All layers share most of that of the
    /// `first`, which has room for `rounded` inputs of that width.
    pub(super) fn records(
        &self,
        device: &Device,
        capacity: usize,
        first: Option<&Records>,
        rounded: Option<usize>,
    ) -> Result<Records, InferenceError> {
        let routed = match first {
            Some(other) => other.routed.next_layer(device, None)?,
            None => {
                let mut batch = ExpertBatch::new(device, &self.experts, capacity)?;
                if let Some(columns) = rounded {
                    batch.round_inputs(device, columns, ROUNDED_ROWS as u32)?;
                }
                batch
            }
        };
        let gate = routed.next_layer(device, Some(&self.shared))?;
        Ok(Records { routed, gate })
    }

    pub(super) fn encode(
        &self,
        pass: &Pass<'_>,
        records: Option<&mut Records>,
    ) -> Result<(), InferenceError> {
        let enc = pass.enc;
        let vectors = ExpertVectors {
            input: &pass.streams.mixed,
            inner: &pass.streams.scratch[0],
            output: &pass.streams.output,
        };
        if let Some(records) = records {
            let products = pass
                .kernels
                .products
                .as_ref()
                .ok_or_else(|| invalid("grouped products unavailable".into()))?;
            products.experts.encode_gated(
                enc,
                &self.shared,
                &mut records.gate,
                vectors,
                pass.count,
            )?;
            products.experts.encode(
                enc,
                &self.experts,
                &mut records.routed,
                vectors,
                ExpertOutput::Add,
                pass.count,
            )
        } else {
            if pass.count != 1 {
                return Err(invalid("missing grouped expert records".into()));
            }
            let kernels = &pass.kernels.experts;
            kernels.encode_gated(
                enc,
                &self.shared,
                &self.shared_route,
                vectors,
                ExpertOutput::Replace,
            )?;
            kernels.encode_layer(enc, &self.experts, &self.route, vectors, ExpertOutput::Add)
        }
    }

    pub(super) fn check(&self) -> Result<(), InferenceError> {
        if self.route.missing() != 0 || self.shared_route.missing() != 0 {
            return Err(invalid("an expert is missing".into()));
        }
        Ok(())
    }

    /// The experts of the last token, highest router weight first.
    pub(super) fn chosen(&self) -> Vec<usize> {
        let chosen = self.route.read().into_iter();
        chosen.map(|expert| expert.id).collect()
    }
}
