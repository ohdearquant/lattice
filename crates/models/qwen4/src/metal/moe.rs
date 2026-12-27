//! The mixture-of-experts feed-forward block, with every expert in memory.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::experts::{
    ExpertBank, ExpertLayer, ExpertOutput, ExpertRoute, ExpertVectors, GatedExpert, SlotMatrices,
};
use lattice_metal_runtime::q4::q4_matrix_bytes;
use metal::{Buffer, Device};

use super::Pass;
use super::context::floats;
use super::weights::Loader;
use crate::config::Qwen4TextConfig;

/// Room for the inner values of the experts of one token, or for the scores of all experts.
pub(super) fn inner(device: &Device, config: &Qwen4TextConfig) -> Result<Buffer, InferenceError> {
    let moe = &config.moe;
    let widest = moe.shared_width.max(moe.expert_width);
    let values = moe.experts_per_token.saturating_mul(widest);
    floats(
        device,
        "expert inner values",
        &[values.max(moe.num_experts)],
    )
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
        let bank = ExpertBank::new([hidden, width], experts, gate, up, down)?;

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
        let shared = ExpertBank::new(
            [hidden, width],
            1,
            single("gate", [width, hidden])?,
            single("up", [width, hidden])?,
            single("down", [hidden, width])?,
        )?;
        let shared_gate = loader.f32(&name("shared_expert_gate.weight"), &[1, hidden])?;
        Ok(Self {
            shared: GatedExpert::new(shared, &shared_gate)?,
            shared_route: ExpertRoute::new(device, 1)?,
            experts: ExpertLayer::new(device, bank, router, moe.experts_per_token)?,
            route: ExpertRoute::new(device, moe.experts_per_token)?,
        })
    }

    pub(super) fn encode(&self, pass: &Pass<'_>, inner: &Buffer) -> Result<(), InferenceError> {
        let (enc, experts) = (pass.enc, &pass.kernels.experts);
        let vectors = || ExpertVectors {
            input: &pass.streams.mixed,
            inner,
            output: &pass.streams.output,
        };
        let (shared, route) = (&self.shared, &self.shared_route);
        experts.encode_gated(enc, shared, route, vectors(), ExpertOutput::Replace)?;
        experts.encode_layer(
            enc,
            &self.experts,
            &self.route,
            vectors(),
            ExpertOutput::Add,
        )
    }

    /// The experts of the last token, highest router weight first.
    pub(super) fn chosen(&self) -> Vec<usize> {
        let chosen = self.route.read().into_iter();
        chosen.map(|expert| expert.id).collect()
    }
}
