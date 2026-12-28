//! Sigmoid-routed experts with a selection bias and a softcapped SwiGLU.

use lattice_inference_core::{InferenceError, routing_sigmoid};

use crate::ops::{ROUTE_SUM_OFFSET, sigmoid, softcap};
use crate::tensor::DenseMatrix;
use crate::weights::MoeWeights;

pub(crate) struct MoeParams {
    pub(crate) top_k: usize,
    pub(crate) route_scale: f32,
    pub(crate) gate_cap: f32,
    pub(crate) up_cap: f32,
    pub(crate) intermediate: usize,
}

/// The chosen experts in increasing order with their weights. Experts are chosen by score plus
/// selection bias; the weights use the scores alone, normalized over the chosen experts and
/// multiplied by the route scale.
pub(crate) fn route(
    p: &MoeParams,
    router: &DenseMatrix,
    selection_bias: &[f32],
    x: &[f32],
) -> Vec<(usize, f32)> {
    let mut scores = vec![0.0f32; router.rows()];
    router.matvec(x, &mut scores);
    for score in scores.iter_mut() {
        *score = routing_sigmoid(*score);
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        let left = scores[a] + selection_bias[a];
        let right = scores[b] + selection_bias[b];
        // ADR-053 ranks a NaN below even -infinity. Both signs of zero tie.
        right
            .partial_cmp(&left)
            .unwrap_or_else(|| left.is_nan().cmp(&right.is_nan()))
            .then(a.cmp(&b))
    });
    order.truncate(p.top_k);
    order.sort_unstable();
    let sum: f32 = order.iter().map(|&expert| scores[expert]).sum();
    order
        .into_iter()
        .map(|expert| {
            (
                expert,
                scores[expert] / (sum + ROUTE_SUM_OFFSET) * p.route_scale,
            )
        })
        .collect()
}

/// `softcap(gate) * sigmoid(gate) * softcap(up)`: the sigmoid sees the raw gate.
pub(crate) fn softcapped_swiglu(gate: f32, up: f32, gate_cap: f32, up_cap: f32) -> f32 {
    softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)
}

/// The weighted sum of the chosen experts for one token, accumulated in increasing expert order.
pub(crate) fn moe(
    p: &MoeParams,
    w: &MoeWeights,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), InferenceError> {
    out.fill(0.0);
    let mut gate_up = vec![0.0f32; 2 * p.intermediate];
    let mut activation = vec![0.0f32; p.intermediate];
    let mut down = vec![0.0f32; out.len()];
    let chosen = route(p, &w.router, &w.selection_bias, x);
    #[cfg(all(test, target_os = "macos", feature = "metal-gpu"))]
    crate::probe::record_experts(&chosen);
    for (expert, weight) in chosen {
        w.gate_up.matvec(expert, x, &mut gate_up)?;
        for (a, pair) in activation.iter_mut().zip(gate_up.chunks_exact(2)) {
            *a = softcapped_swiglu(pair[0], pair[1], p.gate_cap, p.up_cap);
        }
        w.down.matvec(expert, &activation, &mut down)?;
        for (o, d) in out.iter_mut().zip(&down) {
            *o += weight * d;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_experts_in_id_order_match_a_wide_sum() {
        use crate::tensor::ExpertBank;
        let p = MoeParams {
            top_k: 3,
            route_scale: 8.0,
            gate_cap: 4.0,
            up_cap: 25.0,
            intermediate: 32,
        };
        let scores = [-0.75_f32, 2.0, 0.25, 1.0];
        let mut x = [0.0; 32];
        x[0] = 1.0;
        let mut weights = vec![0.0; 4 * 32];
        for (row, score) in weights.chunks_exact_mut(32).zip(scores) {
            row[0] = score;
        }
        let raw = scores.map(|s| 1.0 / (1.0 + (-f64::from(s)).exp()));
        let total = raw[0] + raw[2] + raw[3];
        let mut reference = 0.0;
        for id in [0, 2, 3] {
            let gate = [0.25_f64, 0.5, 1.0, 2.0][id];
            let up = gate * 0.5;
            let hidden =
                4.0 * (gate / 4.0).tanh() / (1.0 + (-gate).exp()) * 25.0 * (up / 25.0).tanh();
            let down = if id == 2 { -gate / 4.0 } else { gate / 4.0 };
            reference += raw[id] / total * 8.0 * (32.0 * hidden * down);
        }
        for nv in [false, true] {
            let bank = |first: bool| {
                let rows = if first { 64 } else { 32 };
                let mut codes = Vec::new();
                let mut scales = Vec::new();
                let mut multipliers = Vec::new();
                for id in 0..4 {
                    let power = if first { 125 + id } else { 123 + id };
                    multipliers.push(f32::from_bits(u32::from(power) << 23));
                    for row in 0..rows {
                        let code = if first && row % 2 == 1 {
                            [0x30_u8, 0x11]
                        } else if !first && id == 2 {
                            [0xb8, 0xaa]
                        } else {
                            [0x38, 0x22]
                        };
                        if nv {
                            codes.extend([code[1]; 16]);
                            scales.extend([56, 56]);
                        } else {
                            codes.extend([code[0]; 32]);
                            scales.push(power);
                        }
                    }
                }
                if nv {
                    ExpertBank::nvfp4(4, rows, 32, codes, scales, multipliers).unwrap()
                } else {
                    ExpertBank::mxfp8(4, rows, 32, codes, scales).unwrap()
                }
            };
            let w = MoeWeights {
                router: DenseMatrix::from_f32(4, 32, weights.clone()).unwrap(),
                selection_bias: vec![1.0, -3.0, 0.0, 2.0],
                gate_up: bank(true),
                down: bank(false),
            };
            let chosen = route(&p, &w.router, &w.selection_bias, &x);
            assert_eq!(chosen.iter().map(|c| c.0).collect::<Vec<_>>(), [0, 2, 3]);
            let mut output = [f32::NAN; 32];
            moe(&p, &w, &x, &mut output).unwrap();
            for value in output {
                assert!((f64::from(value) - reference).abs() <= 1e-4 * reference.abs());
            }
        }
    }

    #[test]
    fn selection_nan_ranks_last_and_raw_weights_use_the_shared_score() {
        let params = MoeParams {
            top_k: 1,
            route_scale: 8.0,
            gate_cap: 4.0,
            up_cap: 25.0,
            intermediate: 1,
        };
        let router = DenseMatrix::from_f32(3, 1, vec![1.0, -100.0, 0.0]).unwrap();
        let nan = f32::from_bits(0x7fc0_1234);
        let chosen = route(&params, &router, &[nan, f32::NEG_INFINITY, -nan], &[1.0]);
        let raw = f32::from_bits(0x05bf_ecba);
        assert_eq!(chosen, [(1, raw / (raw + 1e-20) * 8.0)]);
        let tied = route(&params, &router, &[-nan, nan, nan], &[1.0]);
        assert_eq!(tied[0].0, 0);
    }
}
