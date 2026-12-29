use super::*;

const LAST: f32 = f32::from_bits(0x3f7f_ffff);

fn config(top_p: f32) -> SamplingConfig {
    SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p,
        min_p: 0.0,
        repetition_penalty: 1.0,
    }
}

fn row() -> Vec<f32> {
    let mut row = vec![-std::f32::consts::LN_2; 11];
    row[0] = 0.0;
    row.extend([-20.0, -25.0, -25.0, -103.0, -128.0, f32::NEG_INFINITY]);
    row
}

#[test]
fn min_p_subnormal_threshold_preserves_the_last_positive_weight() {
    let draw = uniform_f32_from_u64(u64::MAX);
    for (bits, tail) in [(1, -103.5), (2, -102.75), (3, -102.25)] {
        let min_p = f32::from_bits(bits);
        let logits = [0.0, -2.703125, tail, -130.0];
        let mut full = CandidateSet::from_full_logits(&logits);
        let mut fast = CandidateSet::from_full_logits(&logits);
        let (mut expected, mut actual) = (Vec::new(), Vec::new());
        let want = sample_min_p_top_p_reference(&mut full, min_p, 1.0, draw, &mut expected);
        let got = fast.sample_min_p_top_p_with_scratch(min_p, 1.0, draw, &mut actual);
        assert_eq!(got, want, "MIN_P_SUBNORMAL_DRAW {bits}");
        assert_eq!(
            fast.candidates, full.candidates,
            "MIN_P_SUBNORMAL_SET {bits}"
        );
        assert_eq!(actual, expected, "MIN_P_SUBNORMAL_PROBS {bits}");
    }
}

#[test]
fn dense_draw_uses_only_the_ordered_prefix() {
    let mut scratch = FullLogitScratch::default();
    let mut x = vec![-32.0; 4096];
    x[4093] = 0.0;
    x[3] = -std::f32::consts::LN_2;
    assert_eq!(scratch.sample(&x, &config(1.0), &[], 0.0, || 0.5), 4093);
    assert_eq!(scratch.prob_scratch.len(), 2, "DENSE_PREFIX");
    assert_eq!(scratch.prob_scratch, [2.0 / 3.0, 1.0 / 3.0]);
    assert_eq!(scratch.candidate_scratch[0].token_id, 4093);
    assert_eq!(
        scratch.sample(&x, &config(1.0), &[], 0.0, || 2.0 / 3.0),
        3,
        "DENSE_BOUNDARY"
    );
    let mut warm = config(1.0);
    warm.temperature = 0.5;
    x[4093] = 4.0;
    x[3] = 3.5;
    assert_eq!(scratch.sample(&x, &warm, &[], 0.0, || 0.0), 4093);
    assert_eq!(scratch.prob_scratch.len(), 2, "DENSE_SCALED");
    // Later public draws can still reach the last positive weight.
    let mut set = CandidateSet::from_full_logits(&row());
    assert_eq!(set.sample_top_p(1.0, 0.0), 0);
    assert_eq!(set.sample_top_p(1.0, LAST), 13, "DENSE_PUBLIC");
}

#[test]
fn dense_tail_stays_available_to_both_cdf_passes() {
    let mut scratch = FullLogitScratch::default();
    let x = row();
    // One sixth and ten twelfths sum to 0x3f7ffffe. The two lowest
    // positive probabilities tie. The next weight rounds to zero after division.
    for (top_p, r, id, retained) in [
        (1.0, LAST, 13, 17),
        (LAST, LAST, 10, 17),
        (f32::from_bits(0x3f7f_fffe), LAST, 10, 11),
        (0.9, 0.5, 4, 10),
        (0.0, LAST, 0, 1),
    ] {
        let mut draws = 0;
        let token = scratch.sample(&x, &config(top_p), &[], 0.0, || {
            draws += 1;
            r
        });
        assert_eq!((token, draws), (id, 1), "DENSE_CDF {top_p:?}");
        assert_eq!(
            scratch.prob_scratch.len(),
            retained,
            "DENSE_CUTOFF {top_p:?}"
        );
    }
}

#[test]
fn dense_first_sum_keeps_a_weight_above_half_an_ulp() {
    let mut scratch = FullLogitScratch::default();
    let id = scratch.sample(&[0.0, -16.0, -32.0], &config(1.0), &[], 0.0, || LAST);
    assert_eq!(id, 1, "DENSE_WEIGHT");
}

#[test]
fn dense_poison_never_consumes_a_draw() {
    let mut scratch = FullLogitScratch::default();
    for bad in [f32::NAN, f32::INFINITY] {
        let x = [-36.0, 1.0, 0.75, bad];
        let id = scratch.sample(&x, &config(1.0), &[], 0.0, || panic!("DENSE_POISON"));
        assert_eq!(id, if bad.is_nan() { 1 } else { 3 });
    }
}

#[test]
fn dense_exceptional_maxima_use_the_original_path() {
    let mut scratch = FullLogitScratch::default();
    for (temperature, a, b) in [
        (1.0, 1.0, 1.0),
        (0.5, -0.0, -2.0),
        (2.0, -f32::from_bits(1), -2.0),
        (2.0, f32::from_bits(1), 0.0),
    ] {
        let mut cfg = config(1.0);
        cfg.temperature = temperature;
        let x = [-64.0, a, b, -65.0];
        assert_eq!(scratch.sample(&x, &cfg, &[], 0.0, || 0.0), 1);
        assert_eq!(scratch.prob_scratch.len(), x.len(), "DENSE_MAX {x:?}");
    }
    let mut cfg = config(1.0);
    cfg.temperature = f32::from_bits(1);
    assert_eq!(
        scratch.sample(&[0.0, 2.0], &cfg, &[], 0.0, || panic!("DENSE_TINY")),
        1
    );
}

#[test]
fn dense_collection_reuses_only_the_space_it_needs() {
    let mut scratch = FullLogitScratch::default();
    let cfg = config(1.0);
    let mut x = vec![-100.0; 8193];
    x[8191] = 0.0;
    x[2] = -1.0;
    for _ in 0..2 {
        assert_eq!(scratch.sample(&x, &cfg, &[], 0.0, || 0.0), 8191);
        assert!(
            scratch.candidate_scratch.capacity() < x.len(),
            "COLLECT_SPARSE"
        );
    }

    // Force a capacity above half the vocabulary, both expanding and retrying.
    for late_tie in [false, true] {
        scratch.candidate_scratch = Vec::with_capacity(5000);
        x.fill(-1.0);
        x[0] = 0.0;
        x[5000] = if late_tie { 0.0 } else { -1.0 };
        assert_eq!(scratch.sample(&x, &cfg, &[], 0.0, || 0.0), 0);
        assert_eq!(scratch.candidate_scratch.len(), x.len());
        assert!(
            scratch.candidate_scratch.capacity() <= x.len(),
            "COLLECT_WIDE {late_tie}"
        );
    }
}

#[test]
fn dense_collection_keeps_the_scaled_boundary_and_original_ids() {
    let mut scratch = FullLogitScratch::default();
    let mut cfg = config(1.0);
    for (temp, x, expected) in [
        (
            0.5,
            [-40.0, 0.875, 0.874999, 10.0, 9.0],
            [0.0f32, -2.0, -18.25],
        ),
        (
            2.0,
            [-40.0, -26.5, -26.50001, 10.0, 6.0],
            [5.0, 3.0, -13.25],
        ),
    ] {
        cfg.temperature = temp;
        assert_eq!(scratch.sample(&x, &cfg, &[], 0.0, || 0.0), 3, "COLLECT_ID");
        assert_eq!(scratch.candidate_scratch.len(), 3, "COLLECT_EDGE");
        for ((i, logit), actual) in [3, 4, 1]
            .into_iter()
            .zip(expected)
            .zip(&scratch.candidate_scratch)
        {
            assert_eq!(
                (actual.token_id, actual.logit.to_bits()),
                (i, logit.to_bits()),
                "COLLECT_LOGIT"
            );
        }
    }
}

#[test]
fn dense_collection_rebuilds_the_masked_penalized_row_once() {
    let mut cfg = config(1.0);
    cfg.repetition_penalty = 2.0;
    let mut x = row();
    x[12] = -12.5;
    x[13] = -24.0;
    let mut scratch = FullLogitScratch::default();
    for (sigma, count) in [(0.0, 17), (1.5, 14)] {
        let mut draws = 0;
        let id = scratch.sample(&x, &cfg, &[12, 12, u32::MAX], sigma, || {
            draws += 1;
            LAST
        });
        assert_eq!((id, draws), (12, 1), "COLLECT_RETRY");
        assert_eq!(scratch.candidate_scratch.len(), count, "COLLECT_MASK");
        assert_eq!(
            scratch.candidate_scratch[13],
            Candidate {
                token_id: 12,
                logit: -25.0
            }
        );
    }
}

#[test]
fn dense_collection_respects_top_k_and_min_p() {
    let mut scratch = FullLogitScratch::default();
    let x = [-90.0, -0.25, 0.0, -0.5];
    let mut cfg = config(1.0);
    for (k, p, expected, count) in [(2, 0.0, 1, 2), (0, 0.9, 2, 1), (0, 0.0, 3, 3)] {
        cfg.top_k = k;
        cfg.min_p = p;
        assert_eq!(
            scratch.sample(&x, &cfg, &[], 0.0, || 0.95),
            expected,
            "COLLECT_GATE {k} {p}"
        );
        assert_eq!(scratch.candidate_scratch.len(), count);
    }
}
