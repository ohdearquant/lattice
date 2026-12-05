//! A LoRA adapter on a converted base against the same adapter on the unconverted
//! base, for every input-side module class (ADR-045 Amendment 1, acceptance 1 and 2).

use super::*;
use crate::quarot::lora::{
    LoraLayerMut, rotate_adapter_for_quarot, rotate_adapter_for_quarot_with_prefusion_norms,
};
use crate::quarot::prefusion::{PrefusionNormKind, PrefusionNorms};

struct InputSideCase {
    module: &'static str,
    weight_path: &'static str,
    norm: PrefusionNormKind,
}

const CASES: [InputSideCase; 5] = [
    InputSideCase {
        module: "q_proj",
        weight_path: "self_attn.q_proj",
        norm: PrefusionNormKind::InputLayernorm,
    },
    InputSideCase {
        module: "in_proj_qkv",
        weight_path: "linear_attn.in_proj_qkv",
        norm: PrefusionNormKind::InputLayernorm,
    },
    InputSideCase {
        module: "in_proj_z",
        weight_path: "linear_attn.in_proj_z",
        norm: PrefusionNormKind::InputLayernorm,
    },
    InputSideCase {
        module: "gate_proj",
        weight_path: "mlp.gate_proj",
        norm: PrefusionNormKind::PostAttentionLayernorm,
    },
    InputSideCase {
        module: "up_proj",
        weight_path: "mlp.up_proj",
        norm: PrefusionNormKind::PostAttentionLayernorm,
    },
];

/// The adapter sits on layer 1 of a two-layer model, so a lookup of the wrong layer
/// or the wrong norm reads a decoy weight and diverges.
const LAYER: usize = 1;
const HIDDEN: usize = 16;
const OUT: usize = 32;
const RANK: usize = 4;
const SEED: u64 = 0x5EED;

struct Deltas {
    base: f64,
    adapter: f64,
    magnitude: f64,
}

fn to_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

fn to_f64(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&v| f64::from(v)).collect()
}

/// The pre-fusion norms a converter records when `gamma` is the weight of the norm
/// that feeds `case.module` on [`LAYER`]: every other norm carries a decoy.
fn recorded_norms(case: &InputSideCase, gamma: &[f64]) -> PrefusionNorms {
    let decoy = |seed: u64| to_f32(&synthetic_f64(HIDDEN, seed));
    let mut input = vec![decoy(31), decoy(32)];
    let mut post = vec![decoy(33), decoy(34)];
    match case.norm {
        PrefusionNormKind::InputLayernorm => input[LAYER] = to_f32(gamma),
        PrefusionNormKind::PostAttentionLayernorm => post[LAYER] = to_f32(gamma),
    }
    PrefusionNorms::new(HIDDEN, input, post).unwrap()
}

fn converted_adapter_deltas(case: &InputSideCase, gamma_scale: f64) -> Deltas {
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();
    let r = RandomizedHadamard::new(SEED, HIDDEN).unwrap();
    let w_name = format!(
        "model.language_model.layers.{LAYER}.{}.weight",
        case.weight_path
    );
    let n_name = format!(
        "model.language_model.layers.{LAYER}.{}.weight",
        case.norm.as_str()
    );

    let w_orig = synthetic_f64(OUT * HIDDEN, 21);
    let g_orig: Vec<f64> = synthetic_f64(HIDDEN, 22)
        .into_iter()
        .map(|g| g * gamma_scale)
        .collect();
    let x_normalized = synthetic_f64(HIDDEN, 23);
    let a_orig = to_f32(&synthetic_f64(RANK * HIDDEN, 24));
    let b_orig = to_f32(&synthetic_f64(OUT * RANK, 25));

    // Unconverted model: base and adapter both read (1 + g) ⊙ normalize(h).
    let pre: Vec<f64> = x_normalized
        .iter()
        .zip(&g_orig)
        .map(|(x, g)| x * (1.0 + g))
        .collect();
    let base_ref = matvec_f64(&w_orig, OUT, HIDDEN, &pre);
    let adapter_ref = matvec_f64(
        &to_f64(&b_orig),
        OUT,
        RANK,
        &matvec_f64(&to_f64(&a_orig), RANK, HIDDEN, &pre),
    );

    // Converted model: fused and rotated base, norm neutralized, input R · normalize(h).
    let mut tensors = HashMap::new();
    insert_tensor(&mut tensors, &n_name, vec![HIDDEN], g_orig.clone());
    insert_tensor(&mut tensors, &w_name, vec![OUT, HIDDEN], w_orig);
    let fusion_plan = vec![RmsNormFusionTarget {
        norm_tensor: n_name.clone(),
        downstream_weights: vec![w_name.clone()],
    }];
    fuse_rmsnorms(&mut tensors, &fusion_plan).unwrap();
    absorb_rotations(&mut tensors, &plan, &r).unwrap();
    assert!(tensors[&n_name].data.iter().all(|&g| g == 0.0));

    let mut x_rot = x_normalized;
    r.apply_f64(&mut x_rot).unwrap();
    let base_conv = matvec_f64(&tensors[&w_name].data, OUT, HIDDEN, &x_rot);

    let norms = recorded_norms(case, &g_orig);
    let mut a_conv = a_orig;
    let mut b_conv = b_orig;
    rotate_adapter_for_quarot_with_prefusion_norms(
        vec![LoraLayerMut {
            layer_idx: LAYER,
            module: case.module,
            a: &mut a_conv,
            b: &mut b_conv,
            rank: RANK,
            d_in: HIDDEN,
            d_out: OUT,
        }],
        SEED,
        HIDDEN,
        &plan,
        &norms,
    )
    .unwrap();
    let adapter_conv = matvec_f64(
        &to_f64(&b_conv),
        OUT,
        RANK,
        &matvec_f64(&to_f64(&a_conv), RANK, HIDDEN, &x_rot),
    );

    Deltas {
        base: max_abs_diff_f64(&base_ref, &base_conv),
        adapter: max_abs_diff_f64(&adapter_ref, &adapter_conv),
        magnitude: adapter_ref.iter().fold(0.0_f64, |m, v| m.max(v.abs())),
    }
}

fn assert_matches(gamma_scale: f64) {
    for case in &CASES {
        let d = converted_adapter_deltas(case, gamma_scale);
        eprintln!(
            "[quarot_adapter {} gamma_scale={gamma_scale}] base delta {:.3e}, adapter delta {:.3e}, adapter max |y| {:.3e}",
            case.module, d.base, d.adapter, d.magnitude
        );
        assert!(
            d.base < 1e-12,
            "{}: base term diverged: {}",
            case.module,
            d.base
        );
        assert!(
            d.magnitude > 1e-2,
            "{}: adapter term too small to compare",
            case.module
        );
        assert!(
            d.adapter < 1e-5,
            "{}: adapter term on a converted base lost the fused (1 + gamma) scale: delta {:.3e} against max |y| {:.3e}",
            case.module,
            d.adapter,
            d.magnitude
        );
    }
}

#[test]
fn rotated_adapter_matches_unrotated_adapter_with_zero_gamma() {
    assert_matches(0.0);
}

#[test]
fn rotated_adapter_matches_unrotated_adapter_with_nonzero_gamma() {
    assert_matches(1.0);
}

#[test]
fn rotation_without_prefusion_norms_refuses_every_input_side_module() {
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();
    for case in &CASES {
        let mut a = to_f32(&synthetic_f64(RANK * HIDDEN, 24));
        let mut b = to_f32(&synthetic_f64(OUT * RANK, 25));
        let err = rotate_adapter_for_quarot(
            vec![LoraLayerMut {
                layer_idx: LAYER,
                module: case.module,
                a: &mut a,
                b: &mut b,
                rank: RANK,
                d_in: HIDDEN,
                d_out: OUT,
            }],
            SEED,
            HIDDEN,
            &plan,
        )
        .unwrap_err();
        assert!(
            matches!(
                &err,
                InferenceError::QuarotPrefusionNormsMissing { layer, module }
                    if *layer == LAYER && module == case.module
            ),
            "{}: {err}",
            case.module
        );
    }
}
