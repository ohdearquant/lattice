use super::*;

/// A NaN reaching the f16 MoE router (corrupt f16 router gate weight or an
/// upstream activation overflow) makes every router logit NaN. Before the
/// fail-closed guards `moe_ffn_step_f16` left NaN probabilities (the
/// `denom > 0.0` path was skipped), top-k selected nothing (`NaN > NEG_INF`
/// is false), and the routed-expert loop indexed expert weights at
/// `usize::MAX * stride` → overflow/OOB panic on the (bench-only public)
/// `generate_f16` path. This is the f16 sibling of the f32 fix in
/// qwen35/moe.rs (#410). The router must fail closed and no `usize::MAX`
/// sentinel may reach accumulation.
#[test]
fn test_moe_ffn_step_f16_nan_router_fails_closed_no_panic() {
    use crate::weights::f16_weights::{
        F16, F16MoeLayerWeights, F16MoeRouter, F16RoutedExperts, F16SharedExpert,
    };
    let num_experts = 4usize;
    let hidden = 4usize;
    let inter = 2usize;
    let shared_inter = 2usize;
    let top_k = 2usize;

    let nan16 = F16::from_f32(f32::NAN).0;
    let zeros = |n: usize| vec![F16::from_f32(0.0).0; n];

    // Every router gate weight is NaN → every router logit is NaN.
    let router = F16MoeRouter::new(
        vec![nan16; num_experts * hidden],
        num_experts,
        top_k,
        hidden,
    )
    .unwrap();
    let experts = F16RoutedExperts::new(
        zeros(num_experts * 2 * inter * hidden),
        zeros(num_experts * hidden * inter),
        num_experts,
        hidden,
        inter,
    )
    .unwrap();
    let shared = F16SharedExpert::new(
        zeros(shared_inter * hidden),
        zeros(shared_inter * hidden),
        zeros(hidden * shared_inter),
        zeros(hidden),
        hidden,
        shared_inter,
    )
    .unwrap();
    let moe = F16MoeLayerWeights {
        router,
        experts,
        shared_expert: shared,
    };

    let mut scratch = ForwardScratch::new();
    let buf = inter.max(shared_inter);
    scratch.ffn_out.resize(hidden, 1.0);
    scratch.input_tmp.resize(hidden, 0.0);
    scratch.expert_out.resize(hidden, 0.0);
    scratch.gate_buf.resize(buf, 0.0);
    scratch.up_buf.resize(buf, 0.0);
    scratch.down_input.resize(buf, 0.0);
    scratch.router_logits.resize(num_experts, 0.0);
    scratch.router_selected.resize(top_k, (usize::MAX, 0.0));

    // Must not panic (was: usize::MAX expert_id → OOB slice / overflow).
    moe_ffn_step_f16(&moe, &mut scratch, hidden);

    assert!(
        scratch.router_selected[..top_k]
            .iter()
            .all(|(id, _)| *id < num_experts),
        "degenerate f16 router must not leave a usize::MAX sentinel selected"
    );
}

/// A fail-closed f16 router row gives every selected route zero weight, and
/// such a route must be skipped: a non-finite routed expert behind it leaves
/// the token's output exactly as finite experts do. f16 analogue of
/// qwen35/moe.rs `test_zero_weight_route_skips_a_non_finite_expert`.
#[test]
fn test_moe_ffn_step_f16_zero_weight_route_skips_a_non_finite_expert() {
    use crate::weights::f16_weights::{
        F16, F16MoeLayerWeights, F16MoeRouter, F16RoutedExperts, F16SharedExpert,
    };
    let num_experts = 4usize;
    let hidden = 4usize;
    let inter = 2usize;
    let top_k = 2usize;
    let filled = |n: usize, value: f32| vec![F16::from_f32(value).0; n];

    let run = |expert_value: f32| -> Vec<f32> {
        let router = F16MoeRouter::new(
            filled(num_experts * hidden, f32::NAN),
            num_experts,
            top_k,
            hidden,
        )
        .unwrap();
        let experts = F16RoutedExperts::new(
            filled(num_experts * 2 * inter * hidden, expert_value),
            filled(num_experts * hidden * inter, expert_value),
            num_experts,
            hidden,
            inter,
        )
        .unwrap();
        let shared = F16SharedExpert::new(
            filled(inter * hidden, 0.5),
            filled(inter * hidden, 0.25),
            filled(hidden * inter, 0.125),
            filled(hidden, 0.0),
            hidden,
            inter,
        )
        .unwrap();
        let moe = F16MoeLayerWeights {
            router,
            experts,
            shared_expert: shared,
        };
        let mut scratch = ForwardScratch::new();
        scratch.ffn_out.resize(hidden, 1.0);
        scratch.input_tmp.resize(hidden, 0.0);
        scratch.expert_out.resize(hidden, 0.0);
        scratch.gate_buf.resize(inter, 0.0);
        scratch.up_buf.resize(inter, 0.0);
        scratch.down_input.resize(inter, 0.0);
        scratch.router_logits.resize(num_experts, 0.0);
        scratch.router_selected.resize(top_k, (usize::MAX, 0.0));
        moe_ffn_step_f16(&moe, &mut scratch, hidden);
        assert!(
            scratch.router_selected[..top_k]
                .iter()
                .all(|&(id, weight)| id < num_experts && weight == 0.0),
            "the fixture must route through zero-weight ranks, got {:?}",
            &scratch.router_selected[..top_k]
        );
        scratch.ffn_out[..hidden].to_vec()
    };

    let expected = run(0.0);
    assert!(expected.iter().all(|v| v.is_finite() && *v != 0.0));
    for poison in [f32::NAN, f32::INFINITY] {
        assert_eq!(run(poison), expected, "experts filled with {poison}");
    }
}

/// The non-obvious case the denom-else (not a max-only guard) is meant to
/// catch: ONE router row is NaN while the rest are finite, so `max_logit`
/// stays finite (Rust `f32::max` ignores a single NaN) but the NaN still
/// lands in `denom`. A max-only guard (`if !max_logit.is_finite()`) would
/// pass this and leave un-normalized raw `exp` mass; the denom-else fills
/// the row with 0.0. f16 analogue of qwen35/moe.rs
/// `test_moe_router_finite_max_nan_tail_fails_closed`.
#[test]
fn test_moe_ffn_step_f16_finite_max_nan_tail_fails_closed() {
    use crate::weights::f16_weights::{
        F16, F16MoeLayerWeights, F16MoeRouter, F16RoutedExperts, F16SharedExpert,
    };
    let num_experts = 4usize;
    let hidden = 4usize;
    let inter = 2usize;
    let shared_inter = 2usize;
    let top_k = 2usize;

    let nan16 = F16::from_f32(f32::NAN).0;
    let zeros = |n: usize| vec![F16::from_f32(0.0).0; n];

    // Only expert 0's gate row is NaN → logit[0] = NaN, logit[1..] finite,
    // so `max_logit` is finite but `denom` is NaN.
    let mut gate = zeros(num_experts * hidden);
    for w in &mut gate[..hidden] {
        *w = nan16;
    }
    let router = F16MoeRouter::new(gate, num_experts, top_k, hidden).unwrap();
    let experts = F16RoutedExperts::new(
        zeros(num_experts * 2 * inter * hidden),
        zeros(num_experts * hidden * inter),
        num_experts,
        hidden,
        inter,
    )
    .unwrap();
    let shared = F16SharedExpert::new(
        zeros(shared_inter * hidden),
        zeros(shared_inter * hidden),
        zeros(hidden * shared_inter),
        zeros(hidden),
        hidden,
        shared_inter,
    )
    .unwrap();
    let moe = F16MoeLayerWeights {
        router,
        experts,
        shared_expert: shared,
    };

    let mut scratch = ForwardScratch::new();
    let buf = inter.max(shared_inter);
    scratch.ffn_out.resize(hidden, 1.0);
    scratch.input_tmp.resize(hidden, 0.0);
    scratch.expert_out.resize(hidden, 0.0);
    scratch.gate_buf.resize(buf, 0.0);
    scratch.up_buf.resize(buf, 0.0);
    scratch.down_input.resize(buf, 0.0);
    scratch.router_logits.resize(num_experts, 0.0);
    scratch.router_selected.resize(top_k, (usize::MAX, 0.0));

    moe_ffn_step_f16(&moe, &mut scratch, hidden);

    assert!(
        scratch.router_logits[..num_experts]
            .iter()
            .all(|p| *p == 0.0),
        "finite-max + NaN-tail router row must fail closed to all-zero probs \
             (a max-only guard would miss this)"
    );
}

// NOTE: the storage-bound guard (`expert_id >= moe.experts.num_experts`) is
// release-only defense-in-depth — in debug the `debug_assert_eq!(moe.experts
// .num_experts, num_experts)` at the top of `moe_ffn_step_f16` fires first on
// a router/expert count mismatch, so the guard cannot be exercised by a debug
// unit test. It mirrors the f32 sibling guard (qwen35/moe.rs) and costs one
// comparison; it hardens the bench-only public `generate_f16` path against a
// manually constructed f16 weight set whose router declares more experts than
// the routed-expert storage holds.
