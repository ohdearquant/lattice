use super::*;
use crate::ops::{cross_entropy_backward, linear_vjp};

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

fn central(point: &[f64], i: usize, f: impl Fn(&[f64]) -> f64) -> f64 {
    let step = 1e-5;
    let mut up = point.to_vec();
    up[i] += step;
    let mut down = point.to_vec();
    down[i] -= step;
    (f(&up) - f(&down)) / (2.0 * step)
}

const ROWS: usize = 5;
const DIM: usize = 3;
const VOCAB: usize = 7;
const TARGETS: [u32; ROWS] = [1, 6, 4, 5, 2];
const MASK: [bool; ROWS] = [true, false, true, true, false];

fn logits64(h: &[f64], w: &[f64], r: usize) -> Vec<f64> {
    (0..VOCAB)
        .map(|v| (0..DIM).map(|k| h[r * DIM + k] * w[v * DIM + k]).sum())
        .collect()
}

fn softmax64(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = logits.iter().map(|l| (l - max).exp()).sum();
    logits.iter().map(|l| (l - max).exp() / total).collect()
}

fn nll64(h: &[f64], w: &[f64]) -> f64 {
    let mut total = 0.0;
    for r in (0..ROWS).filter(|&r| MASK[r]) {
        let logits = logits64(h, w, r);
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = max + logits.iter().map(|l| (l - max).exp()).sum::<f64>().ln();
        total += lse - logits[TARGETS[r] as usize];
    }
    total
}

fn run(h: &[f32], w: &[f32], tile: Tile) -> CrossEntropyGrads {
    chunked_cross_entropy(h, w, &TARGETS, &MASK, ROWS, DIM, VOCAB, tile).expect("fixture")
}

#[test]
fn the_head_gradients_match_central_differences() {
    let h = values(ROWS * DIM, 1, 1.0);
    let w = values(VOCAB * DIM, 2, 1.0);
    let grads = run(&h, &w, Tile { rows: 2, cols: 3 });
    assert_eq!(grads.valid, 3);
    assert_eq!(grads.live_bytes, 2 * 4 * 2 * 3);
    let (h64, w64) = (widen(&h), widen(&w));
    assert!(close(f64::from(grads.nll_sum), nll64(&h64, &w64)));
    for i in 0..h.len() {
        let reference = central(&h64, i, |p| nll64(p, &w64));
        if !MASK[i / DIM] {
            assert_eq!(grads.d_h[i], 0.0);
        }
        assert!(
            close(f64::from(grads.d_h[i]), reference),
            "dH[{i}]: {} against {reference}",
            grads.d_h[i]
        );
    }
    for i in 0..w.len() {
        let reference = central(&w64, i, |p| nll64(&h64, p));
        assert!(
            close(f64::from(grads.d_w[i]), reference),
            "dW[{i}]: {} against {reference}",
            grads.d_w[i]
        );
    }
}

#[test]
fn compact_rows_match_cross_entropy_backward() {
    let h = values(ROWS * DIM, 1, 1.0);
    let w = values(VOCAB * DIM, 2, 1.0);
    let grads = run(&h, &w, Tile { rows: 2, cols: 3 });
    let rows: Vec<usize> = (0..ROWS).filter(|&r| MASK[r]).collect();
    let mut logits = Vec::new();
    for &r in &rows {
        for v in 0..VOCAB {
            let mut acc = 0.0f32;
            for k in 0..DIM {
                acc += h[r * DIM + k] * w[v * DIM + k];
            }
            logits.push(acc);
        }
    }
    let targets: Vec<u32> = rows.iter().map(|&r| TARGETS[r]).collect();
    let dl = cross_entropy_backward(&logits, &targets, rows.len(), VOCAB, 0);
    let count = rows.len() as f64;
    for (i, &r) in rows.iter().enumerate() {
        for k in 0..DIM {
            let reference: f64 = (0..VOCAB)
                .map(|v| f64::from(dl[i * VOCAB + v]) * f64::from(w[v * DIM + k]))
                .sum();
            assert!(close(f64::from(grads.d_h[r * DIM + k]) / count, reference));
        }
    }
    for v in 0..VOCAB {
        for k in 0..DIM {
            let reference: f64 = rows
                .iter()
                .enumerate()
                .map(|(i, &r)| f64::from(dl[i * VOCAB + v]) * f64::from(h[r * DIM + k]))
                .sum();
            assert!(close(f64::from(grads.d_w[v * DIM + k]) / count, reference));
        }
    }
}

#[test]
fn every_tile_shape_agrees_and_a_rerun_is_bitwise() {
    let h = values(ROWS * DIM, 1, 1.0);
    let w = values(VOCAB * DIM, 2, 1.0);
    let whole = run(
        &h,
        &w,
        Tile {
            rows: ROWS,
            cols: VOCAB,
        },
    );
    for rows in [1, 2, ROWS, 64] {
        for cols in [1, 3, VOCAB, 64] {
            let tiled = run(&h, &w, Tile { rows, cols });
            assert!(close(f64::from(tiled.nll_sum), f64::from(whole.nll_sum)));
            for (a, b) in tiled.d_h.iter().zip(&whole.d_h) {
                assert!(close(f64::from(*a), f64::from(*b)), "{rows}x{cols}");
            }
            for (a, b) in tiled.d_w.iter().zip(&whole.d_w) {
                assert!(close(f64::from(*a), f64::from(*b)), "{rows}x{cols}");
            }
            let again = run(&h, &w, Tile { rows, cols });
            assert_eq!(again.nll_sum.to_bits(), tiled.nll_sum.to_bits());
            assert_eq!(bits(&again.d_h), bits(&tiled.d_h));
            assert_eq!(bits(&again.d_w), bits(&tiled.d_w));
        }
    }
}

#[test]
fn extreme_logits_stay_finite_and_match_the_reference() {
    let h = values(ROWS * DIM, 3, 20.0);
    let w = values(VOCAB * DIM, 4, 5.0);
    let grads = run(&h, &w, Tile { rows: 2, cols: 3 });
    assert!(grads.nll_sum.is_finite());
    assert!(grads.d_h.iter().chain(&grads.d_w).all(|v| v.is_finite()));
    let (h64, w64) = (widen(&h), widen(&w));
    let mut largest = 0.0f64;
    let mut d_w = vec![0.0f64; VOCAB * DIM];
    for r in (0..ROWS).filter(|&r| MASK[r]) {
        let logits = logits64(&h64, &w64, r);
        largest = logits.iter().fold(largest, |m, l| m.max(l.abs()));
        let mut dl = softmax64(&logits);
        dl[TARGETS[r] as usize] -= 1.0;
        for k in 0..DIM {
            let reference: f64 = (0..VOCAB).map(|v| dl[v] * w64[v * DIM + k]).sum();
            assert!(close(f64::from(grads.d_h[r * DIM + k]), reference));
        }
        for v in 0..VOCAB {
            for k in 0..DIM {
                d_w[v * DIM + k] += dl[v] * h64[r * DIM + k];
            }
        }
    }
    assert!(largest > 100.0, "the fixture's largest logit is {largest}");
    for (got, reference) in grads.d_w.iter().zip(&d_w) {
        assert!(close(f64::from(*got), *reference));
    }
}

#[test]
fn rows_outside_the_mask_take_no_work() {
    let h = values(ROWS * DIM, 1, 1.0);
    let w = values(VOCAB * DIM, 2, 1.0);
    let targets = [99u32; ROWS];
    let none = chunked_cross_entropy(
        &h,
        &w,
        &targets,
        &[false; ROWS],
        ROWS,
        DIM,
        VOCAB,
        Tile { rows: 2, cols: 3 },
    )
    .expect("nothing scored");
    assert_eq!(none.valid, 0);
    assert_eq!(none.nll_sum, 0.0);
    assert_eq!(none.live_bytes, 0);
    assert!(none.d_h.iter().chain(&none.d_w).all(|&v| v == 0.0));
}

#[test]
fn bad_inputs_and_oversized_tiles_are_refused() {
    let h = values(ROWS * DIM, 1, 1.0);
    let w = values(VOCAB * DIM, 2, 1.0);
    let call = |h: &[f32], targets: &[u32], tile: Tile| {
        chunked_cross_entropy(h, &w, targets, &MASK, ROWS, DIM, VOCAB, tile).err()
    };
    let small = Tile { rows: 2, cols: 3 };
    assert_eq!(
        Tile {
            rows: 1024,
            cols: 256
        }
        .live_bytes(),
        Ok(TILE_BYTE_CAP)
    );
    assert_eq!(
        call(
            &h,
            &TARGETS,
            Tile {
                rows: 1024,
                cols: 256
            }
        ),
        None
    );
    assert_eq!(
        call(
            &h,
            &TARGETS,
            Tile {
                rows: 1024,
                cols: 257
            }
        ),
        Some(SeqError::TileTooLarge {
            bytes: 2_105_344,
            cap: 2_097_152
        })
    );
    assert_eq!(
        call(&h, &TARGETS, Tile { rows: 0, cols: 3 }),
        Some(SeqError::EmptyTile)
    );
    assert_eq!(
        call(
            &h,
            &TARGETS,
            Tile {
                rows: usize::MAX,
                cols: 2
            }
        ),
        Some(SeqError::Overflow)
    );
    let mut targets = TARGETS;
    targets[1] = 99;
    assert_eq!(call(&h, &targets, small), None);
    targets[2] = 7;
    assert_eq!(
        call(&h, &targets, small),
        Some(SeqError::Target {
            row: 2,
            id: 7,
            vocab: VOCAB
        })
    );
    let mut nan = h.clone();
    nan[0] = f32::NAN;
    assert_eq!(
        call(&nan, &TARGETS, small),
        Some(SeqError::NonFinite("a hidden state"))
    );
    assert_eq!(
        call(&h[1..], &TARGETS, small),
        Some(SeqError::Length {
            what: "h",
            expected: 15,
            found: 14
        })
    );
}

#[test]
fn scored_rows_match_the_training_fold_and_the_dense_head() {
    let h = values(ROWS * DIM, 1, 1.0);
    let w = values(VOCAB * DIM, 2, 1.0);
    let (h64, w64) = (widen(&h), widen(&w));
    for rows in [1, 2, ROWS] {
        for cols in [1, 3, VOCAB, 64] {
            let tile = Tile { rows, cols };
            let losses = chunked_row_nll(&h, &w, &TARGETS, &MASK, ROWS, DIM, VOCAB, tile)
                .expect("scored rows");
            assert!(losses.iter().map(|&(r, _)| r).eq([0, 2, 3]));
            let mut total = 0.0f32;
            for (row, loss) in losses {
                let p = softmax64(&logits64(&h64, &w64, row))[TARGETS[row] as usize];
                assert!((f64::from(loss) + p.ln()).abs() < 1e-5);
                total += loss;
            }
            assert_eq!(total.to_bits(), run(&h, &w, tile).nll_sum.to_bits());
        }
    }
}

#[test]
fn row_losses_need_neither_gradients_nor_a_finite_f32_total() {
    let tile = Tile { rows: 4, cols: 2 };
    let score = |x, w: &[f32]| chunked_row_nll(&[x; 4], w, &[0; 4], &[true; 4], 4, 1, 2, tile);
    assert_eq!(score(2.0e38, &[0., 0.]).expect("finite rows").len(), 4);
    let losses = score(1.0e38, &[-1., 1.]).expect("finite rows");
    assert!(losses.iter().all(|&(_, loss)| loss == 2.0e38));
    assert!(matches!(
        score(2.0e38, &[-1., 1.]),
        Err(SeqError::NonFinite(_))
    ));
    assert!(score(f32::NAN, &[0., 0.]).is_err());
    let masked = |tile| chunked_row_nll(&[1.], &[1.], &[99], &[false], 1, 1, 1, tile);
    assert_eq!(masked(tile), Ok(Vec::new()));
    assert!(matches!(
        masked(Tile {
            rows: 1024,
            cols: 257
        }),
        Err(SeqError::TileTooLarge { .. })
    ));
}

#[test]
fn finite_inputs_whose_gradient_overflows_are_refused() {
    let h = [2.0e38f32; 4];
    let w = [0.0f32; 2];
    let tile = Tile { rows: 4, cols: 2 };
    let result = chunked_cross_entropy(&h, &w, &[0; 4], &[true; 4], 4, 1, 2, tile);
    assert_eq!(result, Err(SeqError::NonFinite("a head gradient")));

    let small = [2.0e37f32; 4];
    let grads =
        chunked_cross_entropy(&small, &w, &[0; 4], &[true; 4], 4, 1, 2, tile).expect("finite");
    assert!(grads.d_h.iter().chain(&grads.d_w).all(|v| v.is_finite()));
}

#[test]
fn a_large_logit_keeps_its_normalization_term() {
    let h = [1.0e8f32];
    let w = [1.0f32, 1.0];
    let grads = chunked_cross_entropy(&h, &w, &[0], &[true], 1, 1, 2, Tile { rows: 1, cols: 1 })
        .expect("finite");
    let ln2 = std::f32::consts::LN_2;
    assert!(
        (grads.nll_sum - ln2).abs() <= 1e-6,
        "loss {}",
        grads.nll_sum
    );
    assert!(grads.d_h[0].abs() <= 1e-6, "d_h {}", grads.d_h[0]);
    for (got, want) in grads.d_w.iter().zip([-5.0e7f32, 5.0e7]) {
        assert!(
            (got - want).abs() <= 5.0e7 * 1e-6,
            "d_w {got} against {want}"
        );
    }
}

const R: usize = 4;
const D_IN: usize = 5;
const D_OUT: usize = 6;

fn linear_fixture() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    (
        values(R * D_IN, 5, 1.0),
        values(D_OUT * D_IN, 6, 1.0),
        values(R * D_OUT, 7, 1.0),
    )
}

fn linear_loss(x: &[f64], w: &[f64], g: &[f64]) -> f64 {
    let mut total = 0.0;
    for r in 0..R {
        for o in 0..D_OUT {
            let y: f64 = (0..D_IN).map(|j| x[r * D_IN + j] * w[o * D_IN + j]).sum();
            total += g[r * D_OUT + o] * y;
        }
    }
    total
}

#[test]
fn input_gradients_match_linear_vjp_within_the_regrouping_bound() {
    let (x, w, g) = linear_fixture();
    let grads = linear_backward_seq(&x, &w, &g, R, D_IN, D_OUT).expect("fixture");
    let mu = D_OUT as f64 * 2f64.powi(-24);
    for r in 0..R {
        let row = linear_vjp(&w, &g[r * D_OUT..(r + 1) * D_OUT], D_IN, D_OUT);
        for j in 0..D_IN {
            let magnitude: f64 = (0..D_OUT)
                .map(|o| (f64::from(g[r * D_OUT + o]) * f64::from(w[o * D_IN + j])).abs())
                .sum();
            let bound = 2.0 * mu / (1.0 - mu) * magnitude;
            let diff = (f64::from(grads.d_x[r * D_IN + j]) - f64::from(row[j])).abs();
            assert!(
                diff <= bound,
                "dX[{r},{j}] differs by {diff}, bound {bound}"
            );
        }
    }
}

#[test]
fn linear_gradients_match_central_differences() {
    let (x, w, g) = linear_fixture();
    let grads = linear_backward_seq(&x, &w, &g, R, D_IN, D_OUT).expect("fixture");
    let (x64, w64, g64) = (widen(&x), widen(&w), widen(&g));
    for i in 0..x.len() {
        let reference = central(&x64, i, |p| linear_loss(p, &w64, &g64));
        assert!(close(f64::from(grads.d_x[i]), reference), "dX[{i}]");
    }
    for i in 0..w.len() {
        let reference = central(&w64, i, |p| linear_loss(&x64, p, &g64));
        assert!(close(f64::from(grads.d_w[i]), reference), "dW[{i}]");
    }
}

#[test]
fn linear_reruns_are_bitwise_and_bad_lengths_are_refused() {
    let (x, w, g) = linear_fixture();
    let first = linear_backward_seq(&x, &w, &g, R, D_IN, D_OUT).expect("fixture");
    let second = linear_backward_seq(&x, &w, &g, R, D_IN, D_OUT).expect("fixture");
    assert_eq!(bits(&first.d_x), bits(&second.d_x));
    assert_eq!(bits(&first.d_w), bits(&second.d_w));

    let empty = linear_backward_seq(&[], &w, &[], 0, D_IN, D_OUT).expect("no rows");
    assert!(empty.d_x.is_empty());
    assert!(empty.d_w.iter().all(|&v| v == 0.0));

    assert_eq!(
        linear_backward_seq(&x[1..], &w, &g, R, D_IN, D_OUT).err(),
        Some(SeqError::Length {
            what: "x",
            expected: 20,
            found: 19
        })
    );
    assert_eq!(
        linear_backward_seq(&x, &w[1..], &g, R, D_IN, D_OUT).err(),
        Some(SeqError::Length {
            what: "w",
            expected: 30,
            found: 29
        })
    );
    assert_eq!(
        linear_backward_seq(&x, &w, &g[1..], R, D_IN, D_OUT).err(),
        Some(SeqError::Length {
            what: "g",
            expected: 24,
            found: 23
        })
    );
    assert_eq!(
        linear_backward_seq(&[], &[], &[], usize::MAX, 2, 0).err(),
        Some(SeqError::Overflow)
    );
}
