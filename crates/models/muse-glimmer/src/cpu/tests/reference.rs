//! Independent batch calculation. Keep every projected row and mask by absolute index.
//! The only shared inputs are the fixture's dimensions, parameters and token ids.

use super::{D, FULL, H, HEADS, KV, VOCAB, WINDOW, values};

pub(super) type Rows = Vec<Vec<f64>>;

fn weights(name: &str, n: usize) -> Vec<f64> {
    values(name, n).into_iter().map(f64::from).collect()
}

fn rms(x: &[f64]) -> Vec<f64> {
    let scale = (x.iter().map(|v| v.powi(2)).sum::<f64>() / x.len() as f64 + 1e-5).sqrt();
    x.iter().map(|&v| v / scale).collect()
}

pub(super) fn norm(name: &str, x: &[f64], post: bool, centered: bool) -> Vec<f64> {
    let eps = if post { 1e-8 } else { 1e-5 };
    let denom = (eps + x.iter().map(|v| v * v).sum::<f64>() / H as f64).sqrt();
    let weights = weights(name, H);
    (0..H)
        .map(|j| {
            x[j] / denom
                * if centered {
                    1. + weights[j]
                } else {
                    weights[j]
                }
        })
        .collect()
}

fn linear(name: &str, x: &[f64], n: usize) -> Vec<f64> {
    let w = weights(name, n * x.len());
    (0..n)
        .map(|i| (0..x.len()).map(|j| w[i * x.len() + j] * x[j]).sum())
        .collect()
}

fn heads(name: &str, x: &[f64], count: usize, pos: usize, local: bool, scale: f64) -> Rows {
    linear(name, x, count * D)
        .chunks_exact(D)
        .map(|head| {
            let mut y = rms(head);
            if local {
                for j in 0..D / 2 {
                    let angle = pos as f64 / 500_000f64.powf(2. * j as f64 / D as f64);
                    let (a, b) = (y[j], y[j + D / 2]);
                    y[j] = a * angle.cos() - b * angle.sin();
                    y[j + D / 2] = b * angle.cos() + a * angle.sin();
                }
            }
            y.into_iter().map(|v| v * scale).collect()
        })
        .collect()
}

fn attention(prefix: &str, inputs: &Rows, full: bool) -> Rows {
    let mut keys = Vec::new();
    let mut vals = Vec::new();
    for (p, x) in inputs.iter().enumerate() {
        keys.push(heads(
            &format!("{prefix}.k_proj.weight"),
            x,
            KV,
            p,
            !full,
            1.,
        ));
        vals.push(linear(&format!("{prefix}.v_proj.weight"), x, KV * D));
    }
    inputs
        .iter()
        .enumerate()
        .map(|(p, x)| {
            let query = heads(&format!("{prefix}.q_proj.weight"), x, HEADS, p, !full, 3.87);
            let gate = linear(&format!("{prefix}.gate_proj.weight"), x, HEADS * D);
            let mut context = vec![0.; HEADS * D];
            for h in 0..HEADS {
                let kv = h * KV / HEADS;
                let scores: Vec<f64> = (0..=p)
                    .map(|j| {
                        if !full && p - j >= WINDOW {
                            return f64::NEG_INFINITY;
                        }
                        (0..D).map(|k| query[h][k] * keys[j][kv][k]).sum::<f64>()
                            / (D as f64).sqrt()
                    })
                    .collect();
                let high = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let z = scores.iter().map(|s| (s - high).exp()).sum::<f64>();
                for j in 0..=p {
                    let prob = (scores[j] - high).exp() / z;
                    for k in 0..D {
                        context[h * D + k] += prob * vals[j][kv * D + k];
                    }
                }
            }
            for (v, g) in context.iter_mut().zip(gate) {
                *v /= 1. + (-g).exp();
            }
            linear(&format!("{prefix}.o_proj.weight"), &context, H)
        })
        .collect()
}

fn residual(x: &[f64], change: Vec<f64>) -> Vec<f64> {
    x.iter().zip(change).map(|(a, b)| a + b).collect()
}

pub(super) fn trace(ids: &[u32]) -> (Vec<Rows>, Rows) {
    let table = weights("model.language_model.embed_tokens.weight", VOCAB * H);
    let mut hidden: Rows = ids
        .iter()
        .map(|&id| {
            let start = id as usize * H;
            rms(&table[start..start + H])
        })
        .collect();
    let mut layers = Vec::new();
    for (i, full) in FULL.into_iter().enumerate() {
        let p = format!("model.language_model.layers.{i}");
        let inputs = hidden
            .iter()
            .map(|x| norm(&format!("{p}.input_layernorm.weight"), x, false, true))
            .collect();
        let changes = attention(&format!("{p}.self_attn"), &inputs, full);
        for (row, attn) in hidden.iter_mut().zip(changes) {
            let after = residual(
                row,
                norm(
                    &format!("{p}.post_attention_layernorm.weight"),
                    &attn,
                    true,
                    true,
                ),
            );
            let input = norm(
                &format!("{p}.pre_feedforward_layernorm.weight"),
                &after,
                false,
                true,
            );
            let gate = linear(&format!("{p}.mlp.gate_proj.weight"), &input, super::FF);
            let up = linear(&format!("{p}.mlp.up_proj.weight"), &input, super::FF);
            let mixed: Vec<_> = gate
                .into_iter()
                .zip(up)
                .map(|(a, b)| a * b / (1. + (-a).exp()))
                .collect();
            let down = linear(&format!("{p}.mlp.down_proj.weight"), &mixed, H);
            *row = residual(
                &after,
                norm(
                    &format!("{p}.post_feedforward_layernorm.weight"),
                    &down,
                    true,
                    true,
                ),
            );
        }
        layers.push(hidden.clone());
    }
    let logits = hidden
        .iter()
        .map(|row| {
            let output = norm("model.language_model.norm.weight", row, false, false);
            linear("lm_head.weight", &output, VOCAB)
                .into_iter()
                .map(|v| 20. * (v * 0.196_116_135_138_184_04 / 20.).tanh())
                .collect()
        })
        .collect();
    (layers, logits)
}
