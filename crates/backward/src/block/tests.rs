use super::*;
use crate::attention_gqa::gqa_forward_with_cache;

const T: usize = 5;
const D: usize = 8;
const NQ: usize = 4;
const NKV: usize = 2;
const HD: usize = 4;
const ROPE: usize = 2;
const FF: usize = 12;
const EPS: f32 = 1e-6;
const THETA: f64 = 10_000.0;
const SHAPE: BlockShape = BlockShape {
    dim: D,
    q_heads: NQ,
    kv_heads: NKV,
    head_dim: HD,
    rope_dim: ROPE,
    ffn: FF,
    eps: EPS,
};
const NAMES: [&str; 11] = [
    "attn_norm",
    "q_gate",
    "k",
    "v",
    "o",
    "q_norm",
    "k_norm",
    "ffn_norm",
    "gate",
    "up",
    "down",
];
const LENS: [usize; 11] = [
    D,
    2 * NQ * HD * D,
    NKV * HD * D,
    NKV * HD * D,
    D * NQ * HD,
    HD,
    HD,
    D,
    FF * D,
    FF * D,
    D * FF,
];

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

fn params() -> Vec<Vec<f32>> {
    LENS.iter()
        .enumerate()
        .map(|(i, &len)| {
            let scale = if matches!(i, 0 | 5 | 6 | 7) { 0.3 } else { 0.5 };
            values(len, 10 + i as u64, scale)
        })
        .collect()
}

fn weights(p: &[Vec<f32>]) -> BlockWeights<'_> {
    BlockWeights {
        attn_norm: &p[0],
        q_gate: &p[1],
        k: &p[2],
        v: &p[3],
        o: &p[4],
        q_norm: &p[5],
        k_norm: &p[6],
        ffn_norm: &p[7],
        gate: &p[8],
        up: &p[9],
        down: &p[10],
    }
}

fn grad_list(g: &BlockGrads) -> [&Vec<f32>; 11] {
    [
        &g.attn_norm,
        &g.q_gate,
        &g.k,
        &g.v,
        &g.o,
        &g.q_norm,
        &g.k_norm,
        &g.ffn_norm,
        &g.gate,
        &g.up,
        &g.down,
    ]
}

fn norm64(x: &[f64], gamma: &[f64]) -> Vec<f64> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (mean_sq + f64::from(EPS)).sqrt();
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

fn rope64(v: &mut [f64], heads: usize, cos: &[f64], sin: &[f64]) {
    let half = ROPE / 2;
    for h in 0..heads {
        for i in 0..half {
            let (a, b) = (v[h * HD + i], v[h * HD + half + i]);
            v[h * HD + i] = a * cos[i] - b * sin[i];
            v[h * HD + half + i] = a * sin[i] + b * cos[i];
        }
    }
}

fn forward64(x: &[f64], p: &[Vec<f64>], cos: &[f64], sin: &[f64]) -> Vec<f64> {
    let half = ROPE / 2;
    let (mut qs, mut ks, mut vs, mut zs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for t in 0..T {
        let n = norm64(&x[t * D..(t + 1) * D], &p[0]);
        let qg = matvec64(&p[1], &n, 2 * NQ * HD);
        let mut q = Vec::new();
        let mut z = Vec::new();
        for h in 0..NQ {
            q.extend(norm64(&qg[h * 2 * HD..h * 2 * HD + HD], &p[5]));
            z.extend_from_slice(&qg[h * 2 * HD + HD..(h + 1) * 2 * HD]);
        }
        let k_raw = matvec64(&p[2], &n, NKV * HD);
        let mut k = Vec::new();
        for h in 0..NKV {
            k.extend(norm64(&k_raw[h * HD..(h + 1) * HD], &p[6]));
        }
        let c = &cos[t * half..(t + 1) * half];
        let s = &sin[t * half..(t + 1) * half];
        rope64(&mut q, NQ, c, s);
        rope64(&mut k, NKV, c, s);
        qs.push(q);
        ks.push(k);
        vs.push(matvec64(&p[3], &n, NKV * HD));
        zs.push(z);
    }
    let mut y = Vec::with_capacity(T * D);
    for t in 0..T {
        let mut gated = vec![0.0f64; NQ * HD];
        for h in 0..NQ {
            let kvh = h / (NQ / NKV);
            let scores: Vec<f64> = (0..=t)
                .map(|s| {
                    (0..HD)
                        .map(|j| qs[t][h * HD + j] * ks[s][kvh * HD + j])
                        .sum::<f64>()
                        / (HD as f64).sqrt()
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = scores.iter().map(|v| (v - max).exp()).sum();
            for j in 0..HD {
                let ctx: f64 = (0..=t)
                    .map(|s| (scores[s] - max).exp() / total * vs[s][kvh * HD + j])
                    .sum();
                gated[h * HD + j] = ctx * sig64(zs[t][h * HD + j]);
            }
        }
        let o = matvec64(&p[4], &gated, D);
        let x1: Vec<f64> = (0..D).map(|i| x[t * D + i] + o[i]).collect();
        let n2 = norm64(&x1, &p[7]);
        let g = matvec64(&p[8], &n2, FF);
        let u = matvec64(&p[9], &n2, FF);
        let a: Vec<f64> = (0..FF).map(|i| g[i] * sig64(g[i]) * u[i]).collect();
        let down = matvec64(&p[10], &a, D);
        y.extend((0..D).map(|i| x1[i] + down[i]));
    }
    y
}

fn rope() -> RopeTable {
    RopeTable::new(ROPE, T, THETA).expect("table")
}

#[test]
fn the_forward_matches_an_f64_reference() {
    let x = values(T * D, 1, 1.0);
    let p = params();
    let table = rope();
    let (y, cache) = block_forward(&x, T, &SHAPE, &weights(&p), &table).expect("forward");
    assert_eq!(cache.rows(), T);
    let p64: Vec<Vec<f64>> = p.iter().map(|t| widen(t)).collect();
    let reference = forward64(&widen(&x), &p64, &widen(table.cos()), &widen(table.sin()));
    for (i, (got, want)) in y.iter().zip(&reference).enumerate() {
        assert!(
            close(f64::from(*got), *want),
            "y[{i}]: {got} against {want}"
        );
    }
}

#[test]
fn every_gradient_matches_central_differences() {
    let x = values(T * D, 1, 1.0);
    let p = params();
    let table = rope();
    let dy = values(T * D, 99, 1.0);
    let (_, cache) = block_forward(&x, T, &SHAPE, &weights(&p), &table).expect("forward");
    let (dx, grads) = block_backward(&dy, &cache, &SHAPE, &weights(&p), &table).expect("backward");
    let (cos, sin) = (widen(table.cos()), widen(table.sin()));
    let c = widen(&dy);
    let loss = |x: &[f64], p: &[Vec<f64>]| -> f64 {
        forward64(x, p, &cos, &sin)
            .iter()
            .zip(&c)
            .map(|(y, c)| y * c)
            .sum()
    };
    let step = 1e-5;
    let x64 = widen(&x);
    let p64: Vec<Vec<f64>> = p.iter().map(|t| widen(t)).collect();
    let mut failures = Vec::new();
    for i in 0..x.len() {
        let (mut up, mut down) = (x64.clone(), x64.clone());
        up[i] += step;
        down[i] -= step;
        let reference = (loss(&up, &p64) - loss(&down, &p64)) / (2.0 * step);
        if !close(f64::from(dx[i]), reference) {
            failures.push(format!("x[{i}]: {} against {reference}", dx[i]));
        }
    }
    for (tensor, got) in grad_list(&grads).iter().enumerate() {
        assert_eq!(got.len(), LENS[tensor], "{}", NAMES[tensor]);
        for i in 0..LENS[tensor] {
            let (mut up, mut down) = (p64.clone(), p64.clone());
            up[tensor][i] += step;
            down[tensor][i] -= step;
            let reference = (loss(&x64, &up) - loss(&x64, &down)) / (2.0 * step);
            if !close(f64::from(got[i]), reference) {
                failures.push(format!(
                    "{}[{i}]: {} against {reference}",
                    NAMES[tensor], got[i]
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} mismatches: {:?}",
        failures.len(),
        &failures[..failures.len().min(8)]
    );
}

#[test]
fn the_attention_half_matches_the_adapter_forward() {
    let x = values(T * D, 1, 1.0);
    let mut p = params();
    p[10] = vec![0.0; D * FF];
    let table = rope();
    let (y, _) = block_forward(&x, T, &SHAPE, &weights(&p), &table).expect("forward");
    let mut n1 = vec![0.0f32; T * D];
    for t in 0..T {
        let row = &x[t * D..(t + 1) * D];
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / D as f32;
        let inv = 1.0 / (mean_sq + EPS).sqrt();
        for j in 0..D {
            n1[t * D + j] = row[j] * ((1.0 + p[0][j]) * inv);
        }
    }
    let (out, _) = gqa_forward_with_cache(
        &n1,
        &p[1],
        &p[2],
        &p[3],
        &p[4],
        &p[5],
        &p[6],
        None,
        None,
        None,
        None,
        0,
        0.0,
        T,
        D,
        NQ,
        NKV,
        HD,
        ROPE,
        table.cos(),
        table.sin(),
        EPS,
    );
    for i in 0..T * D {
        let attention = f64::from(y[i]) - f64::from(x[i]);
        assert!(
            close(attention, f64::from(out[i])),
            "o[{i}]: {attention} against {}",
            out[i]
        );
    }
}

#[test]
fn the_public_norm_matches_central_differences() {
    let rows = 3;
    let x = values(rows * D, 5, 1.0);
    let gamma = values(D, 6, 0.3);
    let dy = values(rows * D, 7, 1.0);
    let (y, inv) = rms_norm_forward(&x, &gamma, rows, D, EPS).expect("forward");
    let forward = |x: &[f64], g: &[f64]| -> Vec<f64> {
        (0..rows)
            .flat_map(|r| norm64(&x[r * D..(r + 1) * D], g))
            .collect()
    };
    let (x64, g64, c) = (widen(&x), widen(&gamma), widen(&dy));
    for (i, (got, want)) in y.iter().zip(forward(&x64, &g64)).enumerate() {
        assert!(close(f64::from(*got), want), "y[{i}]: {got} against {want}");
    }
    let (dx, dgamma) = rms_norm_backward(&x, &gamma, &inv, &dy, D).expect("backward");
    let loss =
        |x: &[f64], g: &[f64]| -> f64 { forward(x, g).iter().zip(&c).map(|(y, c)| y * c).sum() };
    let step = 1e-5;
    for i in 0..x.len() {
        let (mut up, mut down) = (x64.clone(), x64.clone());
        up[i] += step;
        down[i] -= step;
        let reference = (loss(&up, &g64) - loss(&down, &g64)) / (2.0 * step);
        assert!(
            close(f64::from(dx[i]), reference),
            "x[{i}]: {} against {reference}",
            dx[i]
        );
    }
    for j in 0..D {
        let (mut up, mut down) = (g64.clone(), g64.clone());
        up[j] += step;
        down[j] -= step;
        let reference = (loss(&x64, &up) - loss(&x64, &down)) / (2.0 * step);
        assert!(
            close(f64::from(dgamma[j]), reference),
            "gamma[{j}]: {} against {reference}",
            dgamma[j]
        );
    }
    assert_eq!(
        rms_norm_forward(&x[1..], &gamma, rows, D, EPS).err(),
        Some(SeqError::Length {
            what: "x",
            expected: rows * D,
            found: rows * D - 1
        })
    );
    assert_eq!(
        rms_norm_forward(&x, &gamma, rows, D, 0.0).err(),
        Some(SeqError::Shape("the norm epsilon is not positive"))
    );
    assert_eq!(
        rms_norm_backward(&x, &gamma, &inv, &dy[1..], D).err(),
        Some(SeqError::Length {
            what: "dy",
            expected: rows * D,
            found: rows * D - 1
        })
    );
}

#[test]
fn the_public_norm_keeps_a_row_whose_squares_overflow() {
    let x = [1e20f32, -1e20, 2e20, 0.0];
    let gamma = [0.0f32; 4];
    let (y, inv) = rms_norm_forward(&x, &gamma, 1, 4, EPS).expect("forward");
    let rms = 1e20f64 * 1.5f64.sqrt();
    assert!(
        (f64::from(inv[0]) * rms - 1.0).abs() < 1e-5,
        "inv {}",
        inv[0]
    );
    for (got, value) in y.iter().zip(x) {
        let want = f64::from(value) / rms;
        assert!(
            (f64::from(*got) - want).abs() < 1e-5,
            "{got} against {want}"
        );
    }
}

#[test]
fn a_rerun_is_bitwise() {
    let x = values(T * D, 1, 1.0);
    let p = params();
    let table = rope();
    let dy = values(T * D, 99, 1.0);
    let run = || {
        let (y, cache) = block_forward(&x, T, &SHAPE, &weights(&p), &table).expect("forward");
        let (dx, grads) =
            block_backward(&dy, &cache, &SHAPE, &weights(&p), &table).expect("backward");
        (y, dx, grads)
    };
    let (y1, dx1, g1) = run();
    let (y2, dx2, g2) = run();
    assert_eq!(bits(&y1), bits(&y2));
    assert_eq!(bits(&dx1), bits(&dx2));
    for (a, b) in grad_list(&g1).iter().zip(grad_list(&g2)) {
        assert_eq!(bits(a), bits(b));
    }
}

#[test]
fn the_rotary_table_uses_the_given_base() {
    let table = RopeTable::new(4, 3, THETA).expect("table");
    assert_eq!(table.positions(), 3);
    assert_eq!(table.cos().len(), 6);
    assert_eq!(table.sin()[0], 0.0);
    assert_eq!(table.cos()[0], 1.0);
    assert_eq!(
        table.cos()[2 * 2 + 1],
        (2.0 * THETA.powf(-0.5)).cos() as f32
    );
    assert_eq!(table.sin()[2 * 2], 2.0f64.sin() as f32);
    assert_eq!(
        RopeTable::new(3, 3, THETA).err(),
        Some(SeqError::Shape("the rotary width is odd"))
    );
    assert_eq!(
        RopeTable::new(64, 2, 1e-320).err(),
        Some(SeqError::Shape("a rotary angle is not finite"))
    );
}

#[test]
fn the_backward_refuses_a_rotary_table_other_than_the_forward_one() {
    let shape = BlockShape {
        rope_dim: 4,
        ..SHAPE
    };
    let x = values(T * D, 1, 1.0);
    let dy = values(T * D, 99, 1.0);
    let p = params();
    let table = RopeTable::new(4, T, THETA).expect("table");
    let (_, cache) = block_forward(&x, T, &shape, &weights(&p), &table).expect("forward");
    let other = RopeTable::new(4, T, 500.0).expect("table");
    assert_ne!(table.cos(), other.cos());
    assert_eq!(
        block_backward(&dy, &cache, &shape, &weights(&p), &other).err(),
        Some(SeqError::Shape(
            "the rotary table differs from the forward pass"
        ))
    );
    let (dx, grads) = block_backward(&dy, &cache, &shape, &weights(&p), &table).expect("backward");
    let longer = RopeTable::new(4, T + 3, THETA).expect("table");
    let (dx_longer, grads_longer) =
        block_backward(&dy, &cache, &shape, &weights(&p), &longer).expect("backward");
    assert_eq!(bits(&dx), bits(&dx_longer));
    for (a, b) in grad_list(&grads).iter().zip(grad_list(&grads_longer)) {
        assert_eq!(bits(a), bits(b));
    }
}

#[test]
fn bad_shapes_and_lengths_are_refused() {
    let x = values(T * D, 1, 1.0);
    let p = params();
    let table = rope();
    let forward = |shape: &BlockShape, p: &[Vec<f32>], table: &RopeTable| {
        block_forward(&x, T, shape, &weights(p), table).err()
    };
    assert_eq!(
        forward(
            &BlockShape {
                kv_heads: 3,
                ..SHAPE
            },
            &p,
            &table
        ),
        Some(SeqError::Shape(
            "the query heads are not a multiple of the key and value heads"
        ))
    );
    assert_eq!(
        forward(&BlockShape { ffn: 0, ..SHAPE }, &p, &table),
        Some(SeqError::Shape("a block dimension is zero"))
    );
    assert_eq!(
        forward(
            &BlockShape {
                rope_dim: 6,
                ..SHAPE
            },
            &p,
            &table
        ),
        Some(SeqError::Shape(
            "the rotary width is odd or wider than a head"
        ))
    );
    let mut short = p.clone();
    short[1].pop();
    assert_eq!(
        forward(&SHAPE, &short, &table),
        Some(SeqError::Length {
            what: "q_gate",
            expected: 2 * NQ * HD * D,
            found: 2 * NQ * HD * D - 1
        })
    );
    assert_eq!(
        forward(
            &SHAPE,
            &p,
            &RopeTable::new(ROPE, T - 1, THETA).expect("table")
        ),
        Some(SeqError::Shape("the rotary table is shorter than the rows"))
    );
    assert_eq!(
        forward(&SHAPE, &p, &RopeTable::new(4, T, THETA).expect("table")),
        Some(SeqError::Shape(
            "the rotary table width differs from the block"
        ))
    );
    let (_, cache) = block_forward(&x, T, &SHAPE, &weights(&p), &table).expect("forward");
    assert_eq!(
        block_backward(&x[1..], &cache, &SHAPE, &weights(&p), &table).err(),
        Some(SeqError::Length {
            what: "dy",
            expected: T * D,
            found: T * D - 1
        })
    );
    assert_eq!(
        block_backward(
            &x,
            &cache,
            &BlockShape { eps: 1e-5, ..SHAPE },
            &weights(&p),
            &table
        )
        .err(),
        Some(SeqError::Shape(
            "the cache was made with another block shape"
        ))
    );
}
