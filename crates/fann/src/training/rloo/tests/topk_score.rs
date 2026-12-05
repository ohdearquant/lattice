//! The score of a Gumbel-top-`k` draw in `rloo_step`.

use super::*;

/// Every ordered draw of `k` distinct outputs with its Plackett-Luce probability.
fn ordered_draws(probs: &[f64], k: usize) -> Vec<(Vec<usize>, f64)> {
    let mut draws = vec![(Vec::new(), 1.0_f64)];
    for _ in 0..k {
        let mut longer = Vec::new();
        for (order, probability) in &draws {
            let open: Vec<usize> = (0..probs.len()).filter(|i| !order.contains(i)).collect();
            let remaining: f64 = open.iter().map(|&i| probs[i]).sum();
            for &i in &open {
                let mut next = order.clone();
                next.push(i);
                longer.push((next, probability * probs[i] / remaining));
            }
        }
        draws = longer;
    }
    draws
}

fn softmax_f64(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&s| (s - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.iter().map(|&e| e / sum).collect()
}

/// `Σ_order P(order) · reward(order) · score(order)` over every ordered draw.
fn estimator_mean(logits: &[f64], k: usize, reward: impl Fn(&[usize]) -> f64) -> Vec<f64> {
    let probs = softmax_f64(logits);
    let probs32: Vec<f32> = probs.iter().map(|&p| p as f32).collect();
    let mut mean = vec![0.0_f64; logits.len()];
    for (order, probability) in ordered_draws(&probs, k) {
        let score = plackett_luce_score(&order, &probs32);
        for (m, &s) in mean.iter_mut().zip(&score) {
            *m += probability * reward(&order) * f64::from(s);
        }
    }
    mean
}

/// At `k = 1` the score is `1[j = i] − p[j]` bit for bit, as the
/// with-replacement form gave, even when the probabilities' f32 sum is not 1.
#[test]
fn topk_score_at_k1_is_the_plain_score_bit_for_bit() {
    let fixtures: [&[f32]; 6] = [
        &[0.3, -1.7, 2.2, 0.05, -0.4],
        &[0.1, 0.2, 0.3],
        &[1.3, -0.7, 0.45, 2.9],
        &[-0.33, 0.71, 1.12, -2.4, 0.05, 0.6, -0.9],
        &[0.017, -0.29, 0.83, 1.61, -1.07, 0.44],
        &[2.7, 0.9, -0.15, 0.36, -1.8, 1.25, 0.08, -0.62, 0.5, 1.9],
    ];
    let mut off_one = 0;
    for logits in fixtures {
        let probs = softmax(logits);
        if probs.iter().sum::<f32>() != 1.0 {
            off_one += 1;
        }
        for picked in 0..probs.len() {
            let score = plackett_luce_score(&[picked], &probs);
            for (j, (&s, &p)) in score.iter().zip(&probs).enumerate() {
                let indicator = if j == picked { 1.0_f32 } else { 0.0 };
                let plain = indicator - p;
                assert_eq!(
                    s.to_bits(),
                    plain.to_bits(),
                    "{logits:?}, picked {picked}, output {j}: {s} against {plain}"
                );
            }
        }
    }
    assert!(
        off_one > 0,
        "no fixture has an f32 probability sum other than 1, so none tests the case"
    );
}

/// With two outputs and `k = 2` every draw selects both, so the reward does
/// not depend on the logits and its gradient is zero. The with-replacement
/// score `count(j) − k · p[j]` is `[−0.5, 0.5]` on every draw here.
#[test]
fn topk_score_has_zero_mean_when_every_draw_selects_every_output() {
    let logits = [3.0_f64.ln(), 0.0];
    let probs = softmax_f64(&logits);
    assert!((probs[0] - 0.75).abs() < 1e-12, "{probs:?}");
    let mean = estimator_mean(&logits, 2, |_| 1.0);
    assert!(
        mean.iter().all(|m| m.abs() < 1e-6),
        "the expected score must be zero: {mean:?}"
    );
}

/// The estimator's mean, taken exactly over every ordered draw, equals a
/// central finite difference of the expected reward, for `k = 2` on three
/// outputs with `rloo_step`'s reward of `+1` when the preferred output is in
/// the subset and `−1` otherwise.
#[test]
fn topk_estimator_mean_matches_a_finite_difference_of_the_expected_reward() {
    let logits = [0.3_f64, -0.2, 0.9];
    let preferred = 1usize;
    let k = 2;
    let reward = |order: &[usize]| {
        if order.contains(&preferred) {
            1.0
        } else {
            -1.0
        }
    };
    let expected_reward = |logits: &[f64]| -> f64 {
        ordered_draws(&softmax_f64(logits), k)
            .iter()
            .map(|(order, probability)| probability * reward(order))
            .sum()
    };

    let mean = estimator_mean(&logits, k, reward);
    let step = 1e-5;
    let mut largest = 0.0_f64;
    for j in 0..logits.len() {
        let mut up = logits;
        up[j] += step;
        let mut down = logits;
        down[j] -= step;
        let finite_difference = (expected_reward(&up) - expected_reward(&down)) / (2.0 * step);
        largest = largest.max(finite_difference.abs());
        assert!(
            (mean[j] - finite_difference).abs() < 1e-4,
            "output {j}: estimator mean {} against finite difference {finite_difference}",
            mean[j]
        );
    }
    assert!(
        largest > 0.05,
        "the reward gradient must not be trivially zero: {largest}"
    );
}

/// The same zero-gradient case through `rloo_step` itself: a two-output
/// Linear gate at `p = [0.75, 0.25]`, `k = 2`, one sample per step, so the
/// leave-one-out baseline is zero and every step applies its sample's score.
/// The mean applied delta over many steps must be zero; the with-replacement
/// score applies `[0.5, −0.5]` on every step.
#[test]
fn rloo_step_topk_update_has_zero_mean_when_every_draw_selects_every_output() {
    let learning_rate = 0.01;
    let config = RlooConfig {
        learning_rate,
        aux_loss_coeff: 0.0,
        z_loss_coeff: 0.0,
    };
    let mut base = NetworkBuilder::new()
        .input(4)
        .output(2, Activation::Linear)
        .build_with_seed(3)
        .unwrap();
    {
        let output = base.layers_mut().last_mut().expect("output layer");
        output.weights_mut().fill(0.0);
        output.biases_mut().copy_from_slice(&[3.0_f32.ln(), 0.0]);
    }
    let probs = softmax(base.forward(&CTX).unwrap());
    assert!((probs[0] - 0.75).abs() < 1e-6, "{probs:?}");

    let mut trainer = RlooTrainer::with_seed(config, 7);
    let steps = 2000;
    let mut mean = [0.0_f32; 2];
    for _ in 0..steps {
        let mut gate = base.clone();
        let before = gate.forward(&CTX).unwrap().to_vec();
        trainer.rloo_step(&mut gate, &CTX, 0, 2, 1).unwrap();
        let after = gate.forward(&CTX).unwrap().to_vec();
        for (m, d) in mean
            .iter_mut()
            .zip(applied_delta(&before, &after, learning_rate))
        {
            *m += d / steps as f32;
        }
    }
    assert!(
        mean.iter().all(|m| m.abs() < 0.05),
        "the mean applied delta must be zero: {mean:?}"
    );
}
