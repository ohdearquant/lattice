//! Qwen3.5 MoE FFN step, router probabilities, top-k selection, selected-weight renormalization, routed expert accumulation, and shared expert application.
use super::cache::ForwardScratch;
use super::weights::MoeLayerWeights;
use lattice_compute::forward::cpu::{elementwise_mul, matmul_bt, silu_inplace};

/// MoE forward step — free function so it can be unit-tested directly.
pub(crate) fn moe_ffn_step(moe: &MoeLayerWeights, scratch: &mut ForwardScratch, hidden: usize) {
    let inter = moe.experts.intermediate_size;
    let shared_inter = moe.shared_expert.intermediate_size;
    let num_experts = moe.router.num_experts;
    let top_k = moe.router.num_experts_per_tok;
    debug_assert_eq!(moe.router.hidden_size, hidden);
    debug_assert_eq!(moe.experts.num_experts, num_experts);
    debug_assert_eq!(moe.experts.hidden_size, hidden);
    debug_assert_eq!(moe.shared_expert.hidden_size, hidden);

    scratch.input_tmp[..hidden].copy_from_slice(&scratch.ffn_out[..hidden]);

    if scratch.router_logits.len() < num_experts {
        scratch.router_logits.resize(num_experts, 0.0);
    }
    if scratch.router_selected.len() < top_k {
        scratch.router_selected.resize(top_k, (usize::MAX, 0.0));
    }

    compute_router_probs(moe, scratch, hidden, num_experts);

    select_top_k(scratch, num_experts, top_k);

    renormalize_selected(scratch, top_k);

    accumulate_routed_experts(moe, scratch, hidden, inter, top_k);

    apply_shared_expert(moe, scratch, hidden, shared_inter);

    scratch.ffn_out[..hidden].copy_from_slice(&scratch.expert_out[..hidden]);
}

pub(crate) fn compute_router_probs(
    moe: &MoeLayerWeights,
    scratch: &mut ForwardScratch,
    hidden: usize,
    num_experts: usize,
) {
    let gate = &moe.router.gate;
    let input = &scratch.input_tmp[..hidden];
    let logits = &mut scratch.router_logits[..num_experts];
    matmul_bt(input, gate, logits, 1, hidden, num_experts);
    router_softmax(&mut scratch.router_logits[..num_experts]);
}

/// The router probabilities of one token, in place over its router logits.
pub(crate) fn router_softmax(logits: &mut [f32]) {
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() {
        // Fail closed on a degenerate (all non-finite) router row, mirroring the
        // attention softmax guard (lattice-compute attention/gqa.rs) and the sampler fallback
        // (qwen35/sampling.rs). A non-finite max means every logit is NaN/±inf
        // (corrupt router gate weight or an upstream activation overflow); the
        // exp below would otherwise leave NaN/zero pseudo-probabilities that
        // poison top-k selection (`NaN > x` is always false → no expert is
        // selected → a `usize::MAX` sentinel slot reaches expert slicing) or
        // silently zero the routed contribution. Zeroing the probabilities drops
        // the routed-expert path for this token (the always-on shared expert
        // still runs) instead of panicking or fabricating routing mass.
        logits.fill(0.0);
        return;
    }
    let mut denom = 0.0f32;
    for v in logits.iter_mut() {
        *v = (*v - max_logit).exp();
        denom += *v;
    }
    if denom > 0.0 {
        for v in logits.iter_mut() {
            *v /= denom;
        }
    } else {
        // Fail closed on a non-finite denom, mirroring the shared attention
        // row-finalizer's zero-row contract. The early
        // `max_logit` check only catches an all-non-finite row; a row with a
        // FINITE max but a NaN/±inf in another lane keeps `max_logit` finite
        // (Rust `f32::max` ignores a single NaN), so the NaN propagates through
        // `exp` into `denom` (NaN) here and `denom > 0.0` is false. Without this
        // else the routed logits would stay un-normalized (raw `exp` values that
        // do not sum to 1), mixing experts with wrong weights. Zeroing drops the
        // routed-expert path (the shared expert still runs) rather than routing
        // on garbage.
        logits.fill(0.0);
    }
}

pub(crate) fn select_top_k(scratch: &mut ForwardScratch, num_experts: usize, top_k: usize) {
    select_top_k_of(
        &scratch.router_logits[..num_experts],
        &mut scratch.router_selected[..top_k],
    );
}

/// The `selected.len()` most probable experts of `probs`, most probable first.
/// A rank no probability fills keeps the `(usize::MAX, _)` sentinel.
pub(crate) fn select_top_k_of(probs: &[f32], selected: &mut [(usize, f32)]) {
    let top_k = selected.len();
    for slot in selected.iter_mut() {
        *slot = (usize::MAX, f32::NEG_INFINITY);
    }
    for (expert_id, prob) in probs.iter().copied().enumerate() {
        for rank in 0..top_k {
            if prob > selected[rank].1 {
                for shift in (rank + 1..top_k).rev() {
                    selected[shift] = selected[shift - 1];
                }
                selected[rank] = (expert_id, prob);
                break;
            }
        }
    }
}

pub(crate) fn renormalize_selected(scratch: &mut ForwardScratch, top_k: usize) {
    renormalize(&mut scratch.router_selected[..top_k]);
}

/// Scale the selected experts' probabilities to sum to one.
pub(crate) fn renormalize(selected: &mut [(usize, f32)]) {
    let top_sum: f32 = selected.iter().map(|(_, p)| *p).sum();
    if top_sum > 0.0 {
        for (_, prob) in selected.iter_mut() {
            *prob /= top_sum;
        }
    }
}

/// The gate, up and down projections of routed expert `expert_id`.
///
/// HF Qwen MoE stores each expert gate_up_proj as [2 * intermediate, hidden]
/// and splits F.linear(...).chunk(2, dim=-1): first half is gate, second is up.
/// See transformers modeling_qwen3_moe.py:L222 and L244.
pub(crate) fn expert_weights(moe: &MoeLayerWeights, expert_id: usize) -> (&[f32], &[f32], &[f32]) {
    let hidden = moe.experts.hidden_size;
    let inter = moe.experts.intermediate_size;
    let gate_up_start = expert_id * 2 * inter * hidden;
    let down_start = expert_id * hidden * inter;
    let gate_up = &moe.experts.gate_up_proj[gate_up_start..gate_up_start + 2 * inter * hidden];
    let (gate, up) = gate_up.split_at(inter * hidden);
    (
        gate,
        up,
        &moe.experts.down_proj[down_start..down_start + hidden * inter],
    )
}

/// The sigmoid gate of the shared expert for one token.
pub(crate) fn shared_expert_gate(input: &[f32], gate: &[f32]) -> f32 {
    let gate_logit: f32 = input.iter().zip(gate.iter()).map(|(x, g)| x * g).sum();
    1.0 / (1.0 + (-gate_logit).exp())
}

fn accumulate_routed_experts(
    moe: &MoeLayerWeights,
    scratch: &mut ForwardScratch,
    hidden: usize,
    inter: usize,
    top_k: usize,
) {
    scratch.expert_out[..hidden].fill(0.0);

    for idx in 0..top_k {
        let (expert_id, weight) = scratch.router_selected[idx];
        // Defense in depth: never index expert weights with an unfilled sentinel
        // slot. select_top_k leaves `(usize::MAX, _)` for any rank it could not
        // fill (e.g. a degenerate router row where no probability compares
        // greater than the NEG_INFINITY seed); slicing at `usize::MAX * stride`
        // would overflow/panic. compute_router_probs already fails such rows
        // closed, but this keeps accumulation panic-free regardless of upstream
        // router state. A route with no weight adds nothing and is skipped too,
        // so a fail-closed router row cannot carry a non-finite expert output
        // into the token as 0 × NaN.
        if expert_id >= moe.experts.num_experts || weight == 0.0 {
            continue;
        }
        let (gate_w, up_w, down_w) = expert_weights(moe, expert_id);

        matmul_bt(
            &scratch.input_tmp[..hidden],
            gate_w,
            &mut scratch.gate_buf[..inter],
            1,
            hidden,
            inter,
        );
        matmul_bt(
            &scratch.input_tmp[..hidden],
            up_w,
            &mut scratch.up_buf[..inter],
            1,
            hidden,
            inter,
        );

        silu_inplace(&mut scratch.gate_buf[..inter]);
        elementwise_mul(&mut scratch.gate_buf[..inter], &scratch.up_buf[..inter]);

        scratch.down_input[..inter].copy_from_slice(&scratch.gate_buf[..inter]);
        matmul_bt(
            &scratch.down_input[..inter],
            down_w,
            &mut scratch.ffn_out[..hidden],
            1,
            inter,
            hidden,
        );

        for i in 0..hidden {
            scratch.expert_out[i] += weight * scratch.ffn_out[i];
        }
    }
}

fn apply_shared_expert(
    moe: &MoeLayerWeights,
    scratch: &mut ForwardScratch,
    hidden: usize,
    shared_inter: usize,
) {
    let shared = &moe.shared_expert;

    let shared_gate = shared_expert_gate(&scratch.input_tmp[..hidden], &shared.shared_expert_gate);

    matmul_bt(
        &scratch.input_tmp[..hidden],
        &shared.gate_proj,
        &mut scratch.gate_buf[..shared_inter],
        1,
        hidden,
        shared_inter,
    );
    matmul_bt(
        &scratch.input_tmp[..hidden],
        &shared.up_proj,
        &mut scratch.up_buf[..shared_inter],
        1,
        hidden,
        shared_inter,
    );

    silu_inplace(&mut scratch.gate_buf[..shared_inter]);
    elementwise_mul(
        &mut scratch.gate_buf[..shared_inter],
        &scratch.up_buf[..shared_inter],
    );

    scratch.down_input[..shared_inter].copy_from_slice(&scratch.gate_buf[..shared_inter]);
    matmul_bt(
        &scratch.down_input[..shared_inter],
        &shared.down_proj,
        &mut scratch.ffn_out[..hidden],
        1,
        shared_inter,
        hidden,
    );

    for i in 0..hidden {
        scratch.expert_out[i] += shared_gate * scratch.ffn_out[i];
    }
}

#[cfg(test)]
mod tests;
