//! The mixture-of-experts feed-forward block.

use lattice_compute::attention::gdn::sigmoid;
use lattice_inference_core::InferenceError;

use super::load::Loader;
use super::ops::{Linear, add_scaled, silu, softmax, top_indices};
use crate::config::Qwen4TextConfig;

#[derive(Debug)]
struct FeedForward {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl FeedForward {
    fn apply(&self, input: &[f32]) -> Vec<f32> {
        let mut inner = self.up.apply(input);
        for (value, gate) in inner.iter_mut().zip(self.gate.apply(input)) {
            *value *= silu(gate);
        }
        self.down.apply(&inner)
    }
}

#[derive(Debug)]
pub(super) struct Moe {
    router: Linear,
    experts: Vec<FeedForward>,
    shared: FeedForward,
    shared_gate: Linear,
    experts_per_token: usize,
}

impl Moe {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        config: &Qwen4TextConfig,
    ) -> Result<Self, InferenceError> {
        let hidden = config.hidden_size;
        let moe = &config.moe;
        let (count, width, shared) = (moe.num_experts, moe.expert_width, moe.shared_width);
        // Each expert stores its gate rows, then its up rows.
        let gate_up = loader.linears(
            &format!("{prefix}.experts.gate_up_proj"),
            [count, 2 * width, hidden],
            width,
        )?;
        let down = loader.linears(
            &format!("{prefix}.experts.down_proj"),
            [count, hidden, width],
            hidden,
        )?;
        let mut gate_up = gate_up.into_iter();
        let experts = down
            .into_iter()
            .map_while(|down| {
                Some(FeedForward {
                    gate: gate_up.next()?,
                    up: gate_up.next()?,
                    down,
                })
            })
            .collect();
        let mut shared_matrix = |name: &str, outputs, inputs| {
            loader.linear(
                &format!("{prefix}.shared_expert.{name}_proj.weight"),
                outputs,
                inputs,
            )
        };
        let shared = FeedForward {
            gate: shared_matrix("gate", shared, hidden)?,
            up: shared_matrix("up", shared, hidden)?,
            down: shared_matrix("down", hidden, shared)?,
        };
        Ok(Self {
            router: loader.linear(&format!("{prefix}.gate.weight"), count, hidden)?,
            experts,
            shared,
            shared_gate: loader.linear(
                &format!("{prefix}.shared_expert_gate.weight"),
                1,
                hidden,
            )?,
            experts_per_token: moe.experts_per_token,
        })
    }

    /// The block's output and the chosen experts, highest router weight first.
    pub(super) fn apply(&self, input: &[f32]) -> (Vec<f32>, Vec<usize>) {
        let mut probabilities = self.router.apply(input);
        softmax(&mut probabilities);
        let chosen = top_indices(&probabilities, self.experts_per_token);
        let total: f32 = chosen.iter().map(|&expert| probabilities[expert]).sum();
        let mut output = self.shared.apply(input);
        let shared_weight = sigmoid(self.shared_gate.apply(input)[0]);
        for value in &mut output {
            *value *= shared_weight;
        }
        for &expert in &chosen {
            let weight = probabilities[expert] / total;
            add_scaled(&mut output, &self.experts[expert].apply(input), weight);
        }
        (output, chosen)
    }
}
