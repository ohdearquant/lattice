//! The mixture-of-experts feed-forward block.

use lattice_compute::attention::gdn::sigmoid;
use lattice_compute::forward::cpu::weight_matrix::WeightMatrix;
use lattice_inference_core::InferenceError;

use super::load::Loader;
use super::ops::{Linear, add_scaled, project, silu, softmax, top_indices};
use crate::config::Qwen4TextConfig;

fn activate(up: &mut [f32], gate: &[f32]) {
    for (value, &g) in up.iter_mut().zip(gate) {
        *value *= silu(g);
    }
}

#[derive(Debug)]
pub(super) struct Moe {
    router: Linear,
    gate_up: WeightMatrix,
    down: WeightMatrix,
    scratch: [Vec<f32>; 3],
    shared: [Linear; 3],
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
        let experts = format!("{prefix}.experts");
        let gate_up = loader.matrix(
            &format!("{experts}.gate_up_proj"),
            &[count, 2 * width, hidden],
        )?;
        let down = loader.matrix(&format!("{experts}.down_proj"), &[count, hidden, width])?;
        let base = format!("{prefix}.shared_expert");
        let shared = [
            loader.linear(&format!("{base}.gate_proj.weight"), shared, hidden)?,
            loader.linear(&format!("{base}.up_proj.weight"), shared, hidden)?,
            loader.linear(&format!("{base}.down_proj.weight"), hidden, shared)?,
        ];
        Ok(Self {
            router: loader.linear(&format!("{prefix}.gate.weight"), count, hidden)?,
            gate_up,
            down,
            scratch: [vec![0.0; width], vec![0.0; width], vec![0.0; hidden]],
            shared,
            shared_gate: loader.linear(&format!("{base}_gate.weight"), 1, hidden)?,
            experts_per_token: moe.experts_per_token,
        })
    }

    /// The block's output and the chosen experts, highest score first.
    pub(super) fn apply(&mut self, input: &[f32]) -> (Vec<f32>, Vec<usize>) {
        let chosen = choose(self.router.apply(input), self.experts_per_token);
        let [gate, up, down] = &self.shared;
        let mut inner = up.apply(input);
        activate(&mut inner, &gate.apply(input));
        let mut output = down.apply(&inner);
        let shared_weight = sigmoid(self.shared_gate.apply(input)[0]);
        for value in &mut output {
            *value *= shared_weight;
        }
        let [gate, up, value] = &mut self.scratch;
        for &(expert, weight) in &chosen {
            // Each expert's gate rows precede its up rows in the same tensor.
            project(&self.gate_up, 2 * expert + 1, input, up);
            project(&self.gate_up, 2 * expert, input, gate);
            activate(up, gate);
            project(&self.down, expert, up, value);
            add_scaled(&mut output, value, weight);
        }
        let experts = chosen.into_iter().map(|(expert, _)| expert).collect();
        (output, experts)
    }
}

/// The `count` experts with the highest scores and their weights, best first. A weight is the
/// softmax over all scores, divided by the sum over the chosen experts.
///
/// Experts are ranked by score. The published code ranks the softmax. Both orders agree, except that
/// rounding can make the softmax of two different scores equal, and then the published code does not
/// define an order.
///
/// NaN weighs nothing beside a number. If the best score is infinite, the experts that share it
/// share the weight. If every score is NaN, all experts weigh the same.
fn choose(mut scores: Vec<f32>, count: usize) -> Vec<(usize, f32)> {
    #[cfg(test)]
    super::margins::observe(super::margins::Kind::Experts, &scores, count);
    let chosen = top_indices(&scores, count);
    if let Some(best) = chosen.first().map(|&expert| scores[expert])
        && scores.iter().any(|score| !score.is_finite())
    {
        for score in &mut scores {
            if best.is_nan() || (best.is_infinite() && *score == best) {
                *score = 0.0;
            } else if best.is_infinite() || score.is_nan() {
                *score = f32::NEG_INFINITY;
            }
        }
    }
    softmax(&mut scores);
    let total: f32 = chosen.iter().map(|&expert| scores[expert]).sum();
    let weighted = |expert| (expert, scores[expert] / total);
    chosen.into_iter().map(weighted).collect()
}

#[cfg(test)]
mod tests {
    use super::choose;

    #[test]
    fn experts_are_ranked_by_score_where_their_softmax_is_equal() {
        let near = [0.0, f32::EPSILON / 8.0, 1.0, 1.0, -2.0];
        let [first, second, last] = choose(near.to_vec(), 3)[..] else {
            panic!("three experts");
        };
        assert_eq!([first.0, second.0, last.0], [2, 3, 1]);
        assert_eq!(first.1, second.1);
        assert!((first.1 + second.1 + last.1 - 1.0).abs() < 1e-6);
        assert!((last.1 / first.1 - (-1.0f32).exp()).abs() < 1e-6);
        assert_eq!(choose(vec![120.0, -2.0, -1.0], 2), [(0, 1.0), (2, 0.0)]);
    }

    #[test]
    fn scores_that_are_not_finite_give_finite_weights() {
        let (nan, inf) = (f32::NAN, f32::INFINITY);
        for (scores, expected) in [
            (
                [nan, 1.0, 0.0],
                [(1, 0.731_058_6), (2, 0.268_941_4), (0, 0.0)],
            ),
            ([1.0, nan, -inf], [(0, 1.0), (2, 0.0), (1, 0.0)]),
            ([-2.0, inf, inf], [(1, 0.5), (2, 0.5), (0, 0.0)]),
            ([nan, 3.0, inf], [(2, 1.0), (1, 0.0), (0, 0.0)]),
            ([-inf, nan, -inf], [(0, 0.5), (2, 0.5), (1, 0.0)]),
            ([nan; 3], [(0, 1.0 / 3.0), (1, 1.0 / 3.0), (2, 1.0 / 3.0)]),
        ] {
            for count in 1..=3 {
                let share: f32 = expected[..count].iter().map(|(_, weight)| weight).sum();
                for (chosen, expected) in choose(scores.to_vec(), count).iter().zip(expected) {
                    assert_eq!(chosen.0, expected.0, "{count} of {scores:?}");
                    let difference = (chosen.1 - expected.1 / share).abs();
                    assert!(difference < 1e-6, "{count} of {scores:?}: {chosen:?}");
                }
            }
        }
    }
}
