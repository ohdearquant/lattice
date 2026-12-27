//! The products, norms and selections the decoder is built from.

use std::cmp::Ordering;

use lattice_compute::attention::gdn::sigmoid;
use lattice_compute::forward::cpu::bf16_matmul::{Bf16MatmulScratch, matmul_bt_bf16};
use lattice_compute::forward::cpu::matmul_bt;
use lattice_compute::forward::cpu::weight_matrix::WeightMatrix;

use super::adapter::Update;

/// A dense matrix applied to one vector.
#[derive(Debug)]
pub(super) struct Linear {
    weight: WeightMatrix,
    pub(super) update: Update,
    outputs: usize,
    inputs: usize,
}

impl Linear {
    /// `weight` holds `outputs` rows of `inputs` values.
    pub(super) fn new(weight: WeightMatrix, outputs: usize, inputs: usize) -> Self {
        debug_assert_eq!(weight.len(), outputs * inputs);
        Self {
            weight,
            update: Update::default(),
            outputs,
            inputs,
        }
    }

    pub(super) fn apply(&self, input: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0; self.outputs];
        self.apply_into(input, &mut output);
        output
    }

    pub(super) fn apply_into(&self, input: &[f32], output: &mut [f32]) {
        self.weight.matmul_bt(
            input,
            output,
            1,
            self.inputs,
            self.outputs,
            &mut Bf16MatmulScratch::default(),
        );
        self.update.apply(input, output);
    }
}

/// Apply one matrix from a stack without making a separate copy for each expert.
pub(super) fn project(weight: &WeightMatrix, index: usize, input: &[f32], output: &mut [f32]) {
    let (n, k) = (output.len(), input.len());
    let len = n * k;
    let span = index * len..(index + 1) * len;
    match weight {
        WeightMatrix::F32(w) => matmul_bt(input, &w[span], output, 1, k, n),
        WeightMatrix::Bf16(w) => {
            matmul_bt_bf16(input, &w[span], output, 1, k, n, &mut Default::default())
        }
    }
}

/// RMS norm over consecutive groups of values. The stored weight is the scale minus one.
#[derive(Debug)]
pub(super) struct RmsNorm {
    weight: Vec<f32>,
    group: usize,
    epsilon: f32,
}

impl RmsNorm {
    pub(super) fn new(weight: Vec<f32>, group: usize, epsilon: f32) -> Self {
        debug_assert!(weight.len().is_multiple_of(group));
        Self {
            weight,
            group,
            epsilon,
        }
    }

    pub(super) fn normalize(&self, values: &mut [f32]) {
        debug_assert_eq!(values.len(), self.weight.len());
        let groups = values.chunks_exact_mut(self.group);
        for (values, weight) in groups.zip(self.weight.chunks_exact(self.group)) {
            let mean_square = dot(values, values) / self.group as f32;
            let inverse = 1.0 / (mean_square + self.epsilon).sqrt();
            for (value, weight) in values.iter_mut().zip(weight) {
                *value *= inverse * (1.0 + weight);
            }
        }
    }
}

pub(super) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(super) fn add_scaled(target: &mut [f32], values: &[f32], scale: f32) {
    for (target, value) in target.iter_mut().zip(values) {
        *target += value * scale;
    }
}

pub(super) fn softmax(values: &mut [f32]) {
    let largest = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for value in values.iter_mut() {
        *value = (*value - largest).exp();
        sum += *value;
    }
    for value in values {
        *value /= sum;
    }
}

fn by_score(scores: &[f32]) -> impl Fn(&usize, &usize) -> Ordering {
    move |&i: &usize, &j: &usize| {
        let (a, b) = (scores[i], scores[j]);
        a.is_nan()
            .cmp(&b.is_nan())
            .then(b.partial_cmp(&a).unwrap_or(Ordering::Equal))
            .then(i.cmp(&j))
    }
}

/// Fill `indices` with the best `count` indices, in unspecified order.
pub(super) fn select_top(scores: &[f32], count: usize, indices: &mut Vec<usize>) {
    indices.clear();
    indices.extend(0..scores.len());
    if count < indices.len() {
        indices.select_nth_unstable_by(count, by_score(scores));
        indices.truncate(count);
    }
}

/// Indices of the `count` largest scores, largest first. NaN ranks below every number. Returns every
/// index if there are fewer than `count`.
///
/// Equal scores keep the lower index first. That is a choice made here: the published model code
/// does not define an order for them. Token groups do tie, because a group that no index query points
/// towards scores exactly zero.
pub(super) fn top_indices(scores: &[f32], count: usize) -> Vec<usize> {
    let mut indices = Vec::new();
    select_top(scores, count, &mut indices);
    indices.sort_unstable_by(by_score(scores));
    indices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_expert_projection_matches_its_own_matrix_bit_for_bit() {
        let (n, k) = (17, 35);
        let len = n * k;
        let input: Vec<_> = (0..k).map(|i| (i as f32 - 15.0) / 64.0).collect();
        // Dyadic values keep the sum exact even if a borrowed row is less aligned.
        let values: Vec<_> = (0..len * 6)
            .map(|i| ((i * 73 % 863) as f32 - 401.0) / 256.0)
            .collect();
        let bits: Vec<_> = values.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let mut out = vec![f32::NAN; n];
        for stack in [WeightMatrix::F32(values), WeightMatrix::Bf16(bits)] {
            for i in [5, 1, 2, 0, 4, 3, 5] {
                let values = match &stack {
                    WeightMatrix::F32(w) => {
                        WeightMatrix::F32(w.chunks_exact(len).nth(i).unwrap().to_vec())
                    }
                    WeightMatrix::Bf16(w) => {
                        WeightMatrix::Bf16(w.chunks_exact(len).nth(i).unwrap().to_vec())
                    }
                };
                let expected = Linear::new(values, n, k).apply(&input);
                project(&stack, i, &input, &mut out);
                for (a, b) in out.iter().zip(expected) {
                    assert!(a.is_finite());
                    assert_eq!(a.to_bits(), b.to_bits(), "matrix {i}");
                }
            }
        }
    }

    #[test]
    fn the_norm_scales_each_group_on_its_own_and_adds_one_to_the_weight() {
        let norm = RmsNorm::new(vec![0.0, 1.0, -1.0, 0.5], 2, 0.0);
        let mut values = [3.0, 4.0, 10.0, 0.0];
        norm.normalize(&mut values);
        // Root mean squares: sqrt(25 / 2) and sqrt(100 / 2).
        let first = 12.5f32.sqrt();
        let expected = [3.0 / first, 2.0 * 4.0 / first, 0.0, 0.0];
        for (value, expected) in values.iter().zip(expected) {
            assert!((value - expected).abs() < 1e-6, "{values:?}");
        }
    }

    #[test]
    fn top_indices_break_ties_by_index_and_rank_nan_last() {
        let scores = [0.0, 2.0, f32::NAN, 2.0, -0.0, f32::NEG_INFINITY];
        assert_eq!(top_indices(&scores, 3), [1, 3, 0]);
        assert_eq!(top_indices(&scores, 9), [1, 3, 0, 4, 5, 2]);
        assert_eq!(top_indices(&[0.0; 5], 2), [0, 1]);
    }
}
