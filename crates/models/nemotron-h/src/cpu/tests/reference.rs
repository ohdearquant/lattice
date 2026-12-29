//! Independent f64 calculation for the tiny six-layer fixture. Layers see the
//! entire prompt. Convolutions read original rows, and attention recomputes
//! the causal triangle without a KV cache.

use super::values;

type Row = Vec<f64>;

fn w(name: &str, len: usize) -> Row {
    values(name, len).into_iter().map(f64::from).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn linear(name: &str, n: usize, x: &[f64]) -> Row {
    w(&format!("{name}.weight"), n * x.len())
        .chunks_exact(x.len())
        .map(|row| dot(row, x))
        .collect()
}

fn normalized(x: &[f64], gain: &[f64]) -> Row {
    let rms = (dot(x, x) / x.len() as f64 + 1e-5).sqrt();
    x.iter().zip(gain).map(|(v, g)| v * g / rms).collect()
}

fn swish(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn mamba(p: &str, rows: &[Row]) -> Vec<Row> {
    let proj: Vec<_> = rows
        .iter()
        .map(|x| linear(&format!("{p}.in_proj"), 32, x))
        .collect();
    let filter = w(&format!("{p}.conv1d.weight"), 80);
    let bias = w(&format!("{p}.conv1d.bias"), 20);
    let dt = w(&format!("{p}.dt_bias"), 4);
    let log_a = w(&format!("{p}.A_log"), 4);
    let d = w(&format!("{p}.D"), 4);
    let scale = w(&format!("{p}.norm.weight"), 8);
    let mut previous = [[[0.0; 3]; 2]; 4];
    let mut output = Vec::new();
    for (t, row) in proj.iter().enumerate() {
        let conv: Row = (0..20)
            .map(|i| {
                let sum: f64 = (0..=t.min(3))
                    .map(|lag| proj[t - lag][8 + i] * filter[4 * i + 3 - lag])
                    .sum();
                swish(bias[i] + sum)
            })
            .collect();
        let mut result = Vec::new();
        for group in 0..2 {
            let mut gated = Vec::new();
            let j = group * 3;
            for h in 2 * group..2 * group + 2 {
                let step = (1.0 + (row[28 + h] + dt[h]).exp()).ln();
                let factor = (-log_a[h].exp() * step).exp();
                for lane in 0..2 {
                    let i = 2 * h + lane;
                    let next: [f64; 3] = std::array::from_fn(|n| {
                        previous[h][lane][n] * factor + conv[i] * conv[8 + j + n] * step
                    });
                    let response = dot(&next, &conv[14 + j..17 + j]) + d[h] * conv[i];
                    gated.push(swish(row[i]) * response);
                    previous[h][lane] = next;
                }
            }
            result.extend(normalized(&gated, &scale[group * 4..group * 4 + 4]));
        }
        output.push(linear(&format!("{p}.out_proj"), 6, &result));
    }
    output
}

fn attention(p: &str, rows: &[Row]) -> Vec<Row> {
    let keys: Vec<_> = rows
        .iter()
        .map(|x| linear(&format!("{p}.k_proj"), 4, x))
        .collect();
    let vals: Vec<_> = rows
        .iter()
        .map(|x| linear(&format!("{p}.v_proj"), 4, x))
        .collect();
    rows.iter()
        .enumerate()
        .map(|(t, x)| {
            let queries = linear(&format!("{p}.q_proj"), 8, x);
            let mut context = Vec::new();
            for (head, q) in queries.chunks_exact(2).enumerate() {
                let start = head / 2 * 2;
                let unscaled: Row = keys[..=t]
                    .iter()
                    .map(|k| (dot(q, &k[start..start + 2]) / 2f64.sqrt()).exp())
                    .collect();
                let total: f64 = unscaled.iter().sum();
                for d in start..start + 2 {
                    context.push(
                        unscaled
                            .iter()
                            .zip(&vals)
                            .map(|(s, v)| s * v[d])
                            .sum::<f64>()
                            / total,
                    );
                }
            }
            linear(&format!("{p}.o_proj"), 6, &context)
        })
        .collect()
}

fn expert(p: &str, width: usize, x: &[f64]) -> Row {
    let hidden: Row = linear(&format!("{p}.up_proj"), width, x)
        .into_iter()
        .map(|u| u.max(0.0).powi(2))
        .collect();
    linear(&format!("{p}.down_proj"), 6, &hidden)
}

fn experts(p: &str, x: &[f64], ids: &mut Vec<u32>) -> Row {
    let score: Row = linear(&format!("{p}.gate"), 9, x)
        .into_iter()
        .map(|v| 1.0 / (1.0 + (-v).exp()))
        .collect();
    let bias = w(&format!("{p}.gate.e_score_correction_bias"), 9);
    let corrected: Row = score.iter().zip(bias).map(|(s, b)| s + b).collect();
    let group_value = |i: usize| {
        let mut block = corrected[3 * i..3 * i + 3].to_vec();
        block.sort_by(f64::total_cmp);
        block[1] + block[2]
    };
    let mut groups = [0, 1, 2];
    groups.sort_by(|&a, &b| group_value(b).total_cmp(&group_value(a)));
    let mut eligible: Vec<usize> = (0..9).filter(|i| i / 3 != groups[2]).collect();
    eligible.sort_by(|&a, &b| corrected[b].total_cmp(&corrected[a]));
    let total = eligible[..3].iter().map(|&i| score[i]).sum::<f64>() + 1e-20;
    let mut out = expert(&format!("{p}.shared_experts"), 7, x);
    for &id in &eligible[..3] {
        ids.push(id as u32);
        for (v, y) in out
            .iter_mut()
            .zip(expert(&format!("{p}.experts.{id}"), 5, x))
        {
            *v += 2.5 * y * score[id] / total;
        }
    }
    out
}

pub(super) struct Prompt {
    pub layers: Vec<Vec<Row>>,
    pub choices: Vec<Vec<Vec<u32>>>,
    pub logits: Vec<Row>,
}

pub(super) fn prompt(tokens: &[u32]) -> Prompt {
    let embedding = w("backbone.embeddings.weight", 16 * 6);
    let mut hidden: Vec<_> = tokens
        .iter()
        .map(|&token| {
            let start = token as usize * 6;
            embedding[start..start + 6].to_vec()
        })
        .collect();
    let mut layers = Vec::new();
    let mut choices = vec![vec![Vec::new(); tokens.len()]; 6];
    for (i, &kind) in b"ME*ME*".iter().enumerate() {
        let prefix = format!("backbone.layers.{i}");
        let gain = w(&format!("{prefix}.norm.weight"), 6);
        let normalized_rows: Vec<_> = hidden.iter().map(|x| normalized(x, &gain)).collect();
        let p = format!("{prefix}.mixer");
        let result = match kind {
            b'M' => mamba(&p, &normalized_rows),
            b'*' => attention(&p, &normalized_rows),
            b'E' => normalized_rows
                .iter()
                .zip(&mut choices[i])
                .map(|(x, ids)| experts(&p, x, ids))
                .collect(),
            _ => unreachable!(),
        };
        for (row, delta) in hidden.iter_mut().zip(result) {
            for (v, d) in row.iter_mut().zip(delta) {
                *v += d;
            }
        }
        layers.push(hidden.clone());
    }
    let gain = w("backbone.norm_f.weight", 6);
    let logits = hidden
        .iter()
        .map(|x| linear("lm_head", 16, &normalized(x, &gain)))
        .collect();
    Prompt {
        layers,
        choices,
        logits,
    }
}
