//! Grouped sigmoid routing and ungated squared-ReLU experts.

use std::cmp::Ordering;

use lattice_compute::forward::cpu::weight_matrix::WeightMatrix;
use lattice_inference_core::routing_sigmoid;

use super::{Raw, project};

pub(super) struct Expert {
    pub up: WeightMatrix,
    pub down: WeightMatrix,
}

pub(super) struct Moe {
    pub gate: WeightMatrix,
    pub correction: Vec<f32>,
    pub shared: Expert,
    pub routed: Vec<Expert>,
}

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Choice {
    pub id: u32,
    pub score: f32,
}

fn priority(a: &Choice, b: &Choice) -> Ordering {
    let order = match b.score.partial_cmp(&a.score) {
        Some(order) => order,
        None => a.score.is_nan().cmp(&b.score.is_nan()),
    };
    order.then_with(|| a.id.cmp(&b.id))
}

pub(super) fn route<'a>(
    c: &Raw,
    scores: &mut [f32],
    correction: &[f32],
    scratch: &'a mut [Choice],
) -> &'a [Choice] {
    let (entries, groups) = scratch.split_at_mut(scores.len());
    for v in scores.iter_mut() {
        *v = routing_sigmoid(*v);
    }
    let width = scores.len() / c.n_group;
    let fill = |row: &mut [Choice], group: usize| {
        for (i, entry) in row.iter_mut().enumerate() {
            let id = group * width + i;
            *entry = Choice {
                id: id as u32,
                score: scores[id] + correction[id],
            };
        }
    };
    for (id, group) in groups.iter_mut().enumerate() {
        group.id = id as u32;
        if c.topk_group < c.n_group {
            let row = &mut entries[..width];
            fill(row, id);
            row.select_nth_unstable_by(1, priority);
            group.score = row[0].score + row[1].score;
        }
    }
    if c.topk_group < c.n_group {
        groups.select_nth_unstable_by(c.topk_group, priority);
    }
    let eligible = &mut entries[..width * c.topk_group];
    for (row, group) in eligible.chunks_exact_mut(width).zip(groups.iter()) {
        fill(row, group.id as usize);
    }
    let k = c.num_experts_per_tok;
    if k < eligible.len() {
        eligible.select_nth_unstable_by(k, priority);
    }
    let picks = &mut eligible[..k];
    picks.sort_unstable_by(priority);
    // The bias chooses experts but must never change their mixture coefficients.
    let total = picks.iter().map(|e| scores[e.id as usize]).sum::<f32>() + 1e-20;
    for e in picks.iter_mut() {
        e.score = scores[e.id as usize] / total * c.routed_scaling_factor;
    }
    picks
}

impl Expert {
    fn apply(&self, input: &[f32], out: &mut [f32], work: &mut [f32]) {
        let mid = &mut work[..self.up.len() / input.len()];
        project(&self.up, input, mid);
        for x in mid.iter_mut() {
            *x = if *x < 0.0 { 0.0 } else { *x * *x };
        }
        project(&self.down, mid, out);
    }
}

impl Moe {
    pub(super) fn apply<'a>(
        &self,
        c: &Raw,
        input: &[f32],
        out: &mut [f32],
        work: &mut [f32],
        choices: &'a mut [Choice],
    ) -> &'a [Choice] {
        let (scores, work) = work.split_at_mut(c.n_routed_experts);
        let (contribution, work) = work.split_at_mut(out.len());
        project(&self.gate, input, scores);
        let picks = route(c, scores, &self.correction, choices);
        self.shared.apply(input, out, work);
        for pick in picks {
            self.routed[pick.id as usize].apply(input, contribution, work);
            for (value, &x) in out.iter_mut().zip(contribution.iter()) {
                *value += pick.score * x;
            }
        }
        picks
    }
}
