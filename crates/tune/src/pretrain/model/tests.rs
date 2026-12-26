use super::*;
use crate::pretrain::adamw::{AdamWConfig, FlatAdamW, clip_grad_norm};
use crate::pretrain::grad::GradAccumulator;
use crate::pretrain::init::init_tensor;

pub(in crate::pretrain) const fn shape(vocab: usize, context: usize) -> ModelShape {
    ModelShape {
        vocab,
        layers: 1,
        block: BlockShape {
            dim: 8,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 4,
            rope_dim: 2,
            ffn: 12,
            eps: 1e-6,
        },
        context,
        theta: 1e4,
    }
}

const TINY: ModelShape = ModelShape {
    layers: 2,
    ..shape(11, 6)
};
const IDS: [u32; 5] = [3, 7, 1, 7, 9];
const TARGETS: [u32; 5] = [7, 1, 7, 9, 4];
const MASK: [bool; 5] = [true, false, true, true, true];
const TILE: Tile = Tile { rows: 2, cols: 3 };

pub(in crate::pretrain) const A1: ModelShape = ModelShape {
    vocab: 260,
    layers: 2,
    block: BlockShape {
        dim: 128,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 32,
        rope_dim: 8,
        ffn: 384,
        eps: 1e-6,
    },
    context: 128,
    theta: 1e7,
};

fn values(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn widen(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn close(got: f64, reference: f64) -> bool {
    (got - reference).abs() <= 1e-5 + 1e-3 * reference.abs()
}

fn tiny() -> (PretrainModel, Vec<f32>) {
    let model = PretrainModel::new(TINY).expect("model");
    let params = values(model.layout().scalars(), 21, 0.4);
    (model, params)
}

fn tensor64<'p>(layout: &ParamLayout, p: &'p [f64], name: &str) -> &'p [f64] {
    let slot = layout
        .tensors()
        .iter()
        .find(|slot| slot.name == name)
        .expect("tensor");
    &p[slot.offset..slot.offset + slot.len]
}

fn norm64(x: &[f64], gamma: &[f64]) -> Vec<f64> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (mean_sq + f64::from(TINY.block.eps)).sqrt();
    x.iter()
        .zip(gamma)
        .map(|(v, g)| v * inv * (1.0 + g))
        .collect()
}

fn matvec64(w: &[f64], x: &[f64], d_out: usize) -> Vec<f64> {
    (0..d_out)
        .map(|o| (0..x.len()).map(|k| w[o * x.len() + k] * x[k]).sum())
        .collect()
}

fn sig64(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

fn rope64(v: &mut [f64], heads: usize, position: usize) {
    let b = TINY.block;
    let half = b.rope_dim / 2;
    for i in 0..half {
        let angle = position as f64 * TINY.theta.powf(-((2 * i) as f64) / b.rope_dim as f64);
        let (c, s) = (angle.cos(), angle.sin());
        for h in 0..heads {
            let (a, z) = (v[h * b.head_dim + i], v[h * b.head_dim + half + i]);
            v[h * b.head_dim + i] = a * c - z * s;
            v[h * b.head_dim + half + i] = a * s + z * c;
        }
    }
}

/// An f64 decoder written from the layer description, independent of the f32 code.
fn hidden64(layout: &ParamLayout, p: &[f64], ids: &[u32]) -> Vec<f64> {
    let b = TINY.block;
    let (d, hd, nq, nkv, ff) = (b.dim, b.head_dim, b.q_heads, b.kv_heads, b.ffn);
    let rows = ids.len();
    let table = tensor64(layout, p, EMBED);
    let mut x: Vec<Vec<f64>> = ids
        .iter()
        .map(|&id| table[id as usize * d..(id as usize + 1) * d].to_vec())
        .collect();
    for layer in 0..TINY.layers {
        let w = |i: usize| tensor64(layout, p, &block_name(layer, BLOCK_TENSORS[i]));
        let (mut qs, mut ks, mut vs, mut zs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (t, row) in x.iter().enumerate() {
            let n = norm64(row, w(0));
            let qg = matvec64(w(1), &n, 2 * nq * hd);
            let (mut q, mut z) = (Vec::new(), Vec::new());
            for h in 0..nq {
                q.extend(norm64(&qg[h * 2 * hd..h * 2 * hd + hd], w(5)));
                z.extend_from_slice(&qg[h * 2 * hd + hd..(h + 1) * 2 * hd]);
            }
            let k_raw = matvec64(w(2), &n, nkv * hd);
            let mut k = Vec::new();
            for h in 0..nkv {
                k.extend(norm64(&k_raw[h * hd..(h + 1) * hd], w(6)));
            }
            rope64(&mut q, nq, t);
            rope64(&mut k, nkv, t);
            qs.push(q);
            ks.push(k);
            vs.push(matvec64(w(3), &n, nkv * hd));
            zs.push(z);
        }
        let mut next = Vec::with_capacity(rows);
        for t in 0..rows {
            let mut gated = vec![0.0f64; nq * hd];
            for h in 0..nq {
                let kvh = h / (nq / nkv);
                let scores: Vec<f64> = (0..=t)
                    .map(|s| {
                        (0..hd)
                            .map(|j| qs[t][h * hd + j] * ks[s][kvh * hd + j])
                            .sum::<f64>()
                            / (hd as f64).sqrt()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = scores.iter().map(|v| (v - max).exp()).sum();
                for j in 0..hd {
                    let ctx: f64 = (0..=t)
                        .map(|s| (scores[s] - max).exp() / total * vs[s][kvh * hd + j])
                        .sum();
                    gated[h * hd + j] = ctx * sig64(zs[t][h * hd + j]);
                }
            }
            let o = matvec64(w(4), &gated, d);
            let x1: Vec<f64> = (0..d).map(|i| x[t][i] + o[i]).collect();
            let n2 = norm64(&x1, w(7));
            let g = matvec64(w(8), &n2, ff);
            let u = matvec64(w(9), &n2, ff);
            let a: Vec<f64> = (0..ff).map(|i| g[i] * sig64(g[i]) * u[i]).collect();
            let down = matvec64(w(10), &a, d);
            next.push((0..d).map(|i| x1[i] + down[i]).collect());
        }
        x = next;
    }
    let scale = tensor64(layout, p, FINAL_NORM);
    x.iter().flat_map(|row| norm64(row, scale)).collect()
}

fn loss64(layout: &ParamLayout, p: &[f64]) -> f64 {
    let d = TINY.block.dim;
    let h = hidden64(layout, p, &IDS);
    let table = tensor64(layout, p, EMBED);
    let mut total = 0.0;
    for r in 0..IDS.len() {
        if !MASK[r] {
            continue;
        }
        let logits: Vec<f64> = (0..TINY.vocab)
            .map(|v| (0..d).map(|j| h[r * d + j] * table[v * d + j]).sum())
            .collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = max + logits.iter().map(|l| (l - max).exp()).sum::<f64>().ln();
        total += lse - logits[TARGETS[r] as usize];
    }
    total
}

#[test]
fn the_adr112_model_holds_10131968_parameters() {
    let model = PretrainModel::new(ModelShape::ADR112).expect("model");
    let layout = model.layout();
    assert_eq!(layout.scalars(), 10_131_968);
    assert_eq!(layout.tensors().len(), 2 + 10 * BLOCK_TENSORS.len());
    let embed = layout
        .tensors()
        .iter()
        .find(|slot| slot.name == EMBED)
        .expect("table");
    assert_eq!(embed.shape, vec![8192, 256]);
    for slot in layout.tensors() {
        assert_eq!(
            slot.decay == DecayGroup::NoDecay,
            slot.name.ends_with("norm.weight"),
            "{}",
            slot.name
        );
    }
    let a1 = PretrainModel::new(A1).expect("fixture");
    assert_eq!(a1.layout().scalars(), 460_032);
}

#[test]
fn the_final_hidden_matches_an_f64_reference() {
    let (model, params) = tiny();
    let got = model.final_hidden(&params, &IDS).expect("forward");
    let want = hidden64(model.layout(), &widen(&params), &IDS);
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(close(f64::from(*g), *w), "h[{i}]: {g} against {w}");
    }
}

#[test]
fn the_gradient_matches_directional_and_coordinate_differences() {
    let (model, params) = tiny();
    let layout = model.layout();
    let out = model
        .loss_and_grad(&params, &IDS, &TARGETS, &MASK, TILE)
        .expect("loss");
    assert_eq!(out.valid, 4);
    let p64 = widen(&params);
    let reference = loss64(layout, &p64);
    assert!(
        close(f64::from(out.nll_sum), reference),
        "loss {} against {reference}",
        out.nll_sum
    );

    let step = 1e-5;
    let direction = widen(&values(params.len(), 77, 1.0));
    let shifted = |sign: f64| -> Vec<f64> {
        p64.iter()
            .zip(&direction)
            .map(|(p, d)| p + sign * step * d)
            .collect()
    };
    let fd = (loss64(layout, &shifted(1.0)) - loss64(layout, &shifted(-1.0))) / (2.0 * step);
    let analytic: f64 = out
        .grad
        .iter()
        .zip(&direction)
        .map(|(g, d)| f64::from(*g) * d)
        .sum();
    assert!(close(analytic, fd), "directional {analytic} against {fd}");

    let d = TINY.block.dim;
    let mut failures = Vec::new();
    for slot in layout.tensors() {
        let mut coords = vec![0, slot.len / 2, slot.len - 1];
        if slot.name == EMBED {
            coords.extend([3 * d + 1, 4 * d + 2, 10 * d + 5]);
        }
        for i in coords {
            let at = slot.offset + i;
            let (mut up, mut down) = (p64.clone(), p64.clone());
            up[at] += step;
            down[at] -= step;
            let want = (loss64(layout, &up) - loss64(layout, &down)) / (2.0 * step);
            if !close(f64::from(out.grad[at]), want) {
                failures.push(format!(
                    "{}[{i}]: {} against {want}",
                    slot.name, out.grad[at]
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn a_rerun_and_every_tile_give_the_same_bits() {
    let (model, params) = tiny();
    let first = model
        .loss_and_grad(&params, &IDS, &TARGETS, &MASK, TILE)
        .expect("loss");
    for tile in [TILE, Tile { rows: 1, cols: 1 }, Tile { rows: 5, cols: 11 }] {
        let again = model
            .loss_and_grad(&params, &IDS, &TARGETS, &MASK, tile)
            .expect("loss");
        assert_eq!(again.nll_sum.to_bits(), first.nll_sum.to_bits(), "{tile:?}");
        assert_eq!(bits(&again.grad), bits(&first.grad), "{tile:?}");
    }
}

#[test]
fn bad_windows_and_planes_are_refused() {
    let (model, params) = tiny();
    let run = |p: &[f32], ids: &[u32], targets: &[u32], mask: &[bool]| {
        model.loss_and_grad(p, ids, targets, mask, TILE).err()
    };
    assert_eq!(
        run(&params, &[3, 11], &[1, 2], &[true, true]),
        Some(ModelError::Token {
            position: 1,
            id: 11,
            vocab: 11
        })
    );
    assert_eq!(
        run(&params, &[], &[], &[]),
        Some(ModelError::Window {
            rows: 0,
            context: 6
        })
    );
    assert_eq!(
        run(&params, &[1; 7], &[1; 7], &[true; 7]),
        Some(ModelError::Window {
            rows: 7,
            context: 6
        })
    );
    let n = params.len();
    assert_eq!(
        run(&params[1..], &IDS, &TARGETS, &MASK),
        Some(ModelError::Optim(OptimError::PlaneLength {
            expected: n,
            found: n - 1
        }))
    );
    assert_eq!(
        run(&params, &IDS, &TARGETS[1..], &MASK),
        Some(ModelError::Seq(SeqError::Length {
            what: "targets",
            expected: 5,
            found: 4
        }))
    );
    assert_eq!(
        run(&params, &IDS, &[7, 1, 7, 9, 11], &MASK),
        Some(ModelError::Seq(SeqError::Target {
            row: 4,
            id: 11,
            vocab: 11
        }))
    );
    assert!(matches!(
        PretrainModel::new(ModelShape { vocab: 0, ..TINY }),
        Err(ModelError::Shape(_))
    ));
}

#[test]
fn init_is_seeded_and_scales_the_residual_projections() {
    let model = PretrainModel::new(TINY).expect("model");
    let first = model.init(7, 0.02).expect("init");
    assert_eq!(bits(&first), bits(&model.init(7, 0.02).expect("init")));
    for slot in model.layout().tensors() {
        let got = &first[slot.offset..slot.offset + slot.len];
        let want = if slot.decay == DecayGroup::NoDecay {
            vec![0.0; slot.len]
        } else if slot.name.ends_with("o_proj.weight") || slot.name.ends_with("down_proj.weight") {
            init_tensor(&slot.name, 7, slot.len, 0.02 / 2.0).expect("draw")
        } else {
            init_tensor(&slot.name, 7, slot.len, 0.02).expect("draw")
        };
        assert_eq!(bits(got), bits(&want), "{}", slot.name);
    }
}

/// The A1 qualification run: the whole step on 460,032 parameters learns the
/// repeating tokens 4 to 131 to a mean NLL under 0.1 within 500 updates.
#[test]
#[ignore = "trains for up to 500 updates; run with --release -- --ignored"]
fn a1_learns_a_repeating_sequence_within_500_updates() {
    let model = PretrainModel::new(A1).expect("model");
    let params = model.init(7, 0.02).expect("init");
    let mut optimizer = FlatAdamW::new(model.layout().clone(), params).expect("optimizer");
    let config = AdamWConfig {
        lr: 0.001,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.0,
    };
    let cycle: Vec<u32> = (4..=131).collect();
    let window = 64;
    let mask = vec![true; window];
    let mut reached = None;
    for update in 0..500usize {
        let start = (update * 37) % cycle.len();
        let tokens: Vec<u32> = (0..=window)
            .map(|i| cycle[(start + i) % cycle.len()])
            .collect();
        let out = model
            .loss_and_grad(
                optimizer.params(),
                &tokens[..window],
                &tokens[1..],
                &mask,
                Tile {
                    rows: 64,
                    cols: 260,
                },
            )
            .expect("loss");
        let mut accumulator = GradAccumulator::new(optimizer.params().len());
        accumulator
            .add(0, &out.grad, out.nll_sum, out.valid)
            .expect("add");
        let mut mean = accumulator.finish().expect("mean");
        if mean.loss < 0.1 {
            reached = Some((update, mean.loss));
            break;
        }
        clip_grad_norm(&mut mean.grad, 1.0).expect("clip");
        optimizer.step(&mean.grad, &config).expect("step");
    }
    let (update, loss) = reached.expect("the mean NLL stayed at or above 0.1 for 500 updates");
    eprintln!("A1 reached a mean NLL of {loss} at update {update}");
}
