use super::*;

fn synthetic_vector(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (state >> 11) as u32;
            (bits as f32 / u32::MAX as f32) - 0.5
        })
        .collect()
}

/// Pre-fusion norms for a one-layer model with distinct, nonzero weights.
fn one_layer_norms(hidden_dim: usize) -> PrefusionNorms {
    PrefusionNorms::new(
        hidden_dim,
        vec![synthetic_vector(hidden_dim, 900)],
        vec![synthetic_vector(hidden_dim, 901)],
    )
    .unwrap()
}

fn matvec(mat: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), cols);
    (0..rows)
        .map(|r| {
            mat[r * cols..(r + 1) * cols]
                .iter()
                .zip(x.iter())
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

// NaN-honest max|a-b|: a `.fold(0.0, f32::max)` silently drops a NaN/Inf
// operand (IEEE maxNum keeps the non-NaN side), letting a catastrophically
// wrong output read as 0.0 and slip past a `<= tol` gate. Surface it instead.
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    let mut max = 0.0_f32;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if !d.is_finite() {
            return d;
        }
        if d > max {
            max = d;
        }
    }
    max
}

// --- Input-side tests (A counter-rotation) ---

#[test]
fn input_side_counter_rotation_correctness() {
    // B · (A · R^T) · (R · h) == B · A · h
    let d_in = 64;
    let d_out = 32;
    let rank = 8;
    let seed = 0xC0FFEE_u64;

    let r = RandomizedHadamard::new(seed, d_in).unwrap();
    let a = synthetic_vector(rank * d_in, 1);
    let b = synthetic_vector(d_out * rank, 2);
    let h = synthetic_vector(d_in, 3);

    let a_h = matvec(&a, rank, d_in, &h);
    let original = matvec(&b, d_out, rank, &a_h);

    let mut a_cr = a.clone();
    counter_rotate_a(&mut a_cr, rank, d_in, &r).unwrap();
    let mut h_rot = h.clone();
    r.apply(&mut h_rot).unwrap();
    let a_cr_rh = matvec(&a_cr, rank, d_in, &h_rot);
    let counter_rotated = matvec(&b, d_out, rank, &a_cr_rh);

    let delta = max_abs_diff(&original, &counter_rotated);
    assert!(
        delta < 1e-4,
        "B·A_cr·(R·h) should equal B·A·h: max_abs_diff={delta}"
    );
}

#[test]
fn input_side_naive_is_wrong() {
    let d_in = 64;
    let d_out = 16;
    let rank = 4;
    let seed = 42_u64;

    let r = RandomizedHadamard::new(seed, d_in).unwrap();
    let a = synthetic_vector(rank * d_in, 10);
    let b = synthetic_vector(d_out * rank, 11);
    let h = synthetic_vector(d_in, 12);

    let a_h = matvec(&a, rank, d_in, &h);
    let original = matvec(&b, d_out, rank, &a_h);

    let mut h_rot = h.clone();
    r.apply(&mut h_rot).unwrap();
    let a_rh = matvec(&a, rank, d_in, &h_rot);
    let naive = matvec(&b, d_out, rank, &a_rh);

    let delta = max_abs_diff(&original, &naive);
    assert!(
        delta > 0.1,
        "without counter-rotation the error should be large: max_abs_diff={delta}"
    );
}

// --- Output-side tests (B rotation) ---

#[test]
fn output_side_b_rotation_correctness() {
    // For output-side: base does W' = R·W, output is R·(W·x).
    // LoRA delta must also be rotated: (R·B)·A·x = R·(B·A·x) ✓
    let d_out = 64; // hidden_dim (output goes to residual stream)
    let rank = 8;
    let d_in_internal = 32; // internal dimension (not hidden_dim)
    let seed = 0xBEEF_u64;

    let r = RandomizedHadamard::new(seed, d_out).unwrap();
    let a = synthetic_vector(rank * d_in_internal, 50);
    let b = synthetic_vector(d_out * rank, 51);
    let x = synthetic_vector(d_in_internal, 52);

    // Original unrotated delta: B · A · x
    let a_x = matvec(&a, rank, d_in_internal, &x);
    let original_delta = matvec(&b, d_out, rank, &a_x);

    // Expected: R · (B · A · x)
    let mut expected = original_delta.clone();
    r.apply(&mut expected).unwrap();

    // With B_rot = R · B: B_rot · A · x should equal R · (B · A · x)
    let mut b_rot = b.clone();
    rotate_b_output_side(&mut b_rot, d_out, rank, &r).unwrap();
    let b_rot_a_x = matvec(&b_rot, d_out, rank, &a_x);

    let delta = max_abs_diff(&expected, &b_rot_a_x);
    assert!(
        delta < 1e-4,
        "(R·B)·A·x should equal R·(B·A·x): max_abs_diff={delta}"
    );
}

#[test]
fn output_side_naive_skip_is_wrong() {
    // Without B rotation, the delta is in the wrong basis
    let d_out = 64;
    let rank = 4;
    let d_in_internal = 16;
    let seed = 123_u64;

    let r = RandomizedHadamard::new(seed, d_out).unwrap();
    let a = synthetic_vector(rank * d_in_internal, 60);
    let b = synthetic_vector(d_out * rank, 61);
    let x = synthetic_vector(d_in_internal, 62);

    // Unrotated delta
    let a_x = matvec(&a, rank, d_in_internal, &x);
    let unrotated_delta = matvec(&b, d_out, rank, &a_x);

    // Expected rotated delta
    let mut expected = unrotated_delta.clone();
    r.apply(&mut expected).unwrap();

    // The unrotated delta does NOT match the expected rotated delta
    let delta = max_abs_diff(&unrotated_delta, &expected);
    assert!(
        delta > 0.1,
        "skipping B rotation should produce large error: max_abs_diff={delta}"
    );
}

// --- Module lookup tests ---

#[test]
fn needs_counter_rotation_input_side_modules() {
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();
    let input_side = [
        "q_proj",
        "k_proj",
        "v_proj",
        "gate_proj",
        "up_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
    ];
    for module in input_side {
        assert!(
            needs_counter_rotation(&plan, module),
            "{module} should need A counter-rotation (input-side)"
        );
        assert!(
            !needs_b_rotation(&plan, module),
            "{module} should NOT need B rotation"
        );
    }
}

#[test]
fn needs_b_rotation_output_side_modules() {
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();
    let output_side = ["o_proj", "down_proj", "out_proj"];
    for module in output_side {
        assert!(
            needs_b_rotation(&plan, module),
            "{module} should need B rotation (output-side)"
        );
        assert!(
            !needs_counter_rotation(&plan, module),
            "{module} should NOT need A counter-rotation"
        );
    }
}

#[test]
fn unknown_module_needs_neither() {
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();
    assert!(!needs_counter_rotation(&plan, "some_random_proj"));
    assert!(!needs_b_rotation(&plan, "some_random_proj"));
}

// --- Batch API tests ---

#[test]
fn rotate_adapter_batch_applies_both_sides() {
    let hidden_dim = 64;
    let rank = 4;
    let seed = 7_u64;
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();

    let mut a_q = synthetic_vector(rank * hidden_dim, 100);
    let mut b_q = synthetic_vector(hidden_dim * rank, 101); // d_out != hidden for q_proj (2*q_dim), but test uses hidden
    let mut a_o = synthetic_vector(rank * hidden_dim, 102);
    let mut b_o = synthetic_vector(hidden_dim * rank, 103);

    let a_q_orig = a_q.clone();
    let b_q_orig = b_q.clone();
    let a_o_orig = a_o.clone();
    let b_o_orig = b_o.clone();

    let layers = vec![
        LoraLayerMut {
            layer_idx: 0,
            module: "q_proj",
            a: a_q.as_mut_slice(),
            b: b_q.as_mut_slice(),
            rank,
            d_in: hidden_dim,
            d_out: hidden_dim,
        },
        LoraLayerMut {
            layer_idx: 0,
            module: "o_proj",
            a: a_o.as_mut_slice(),
            b: b_o.as_mut_slice(),
            rank,
            d_in: hidden_dim,
            d_out: hidden_dim,
        },
    ];

    let norms = one_layer_norms(hidden_dim);
    let report =
        rotate_adapter_for_quarot_with_prefusion_norms(layers, seed, hidden_dim, &plan, &norms)
            .unwrap();

    assert_eq!(report.num_a_rotated(), 1);
    assert_eq!(report.num_b_rotated(), 1);

    // q_proj: A was modified, B was NOT
    assert_ne!(a_q, a_q_orig);
    assert_eq!(b_q, b_q_orig);
    // o_proj: B was modified, A was NOT
    assert_eq!(a_o, a_o_orig);
    assert_ne!(b_o, b_o_orig);
}

#[test]
fn rotate_adapter_unknown_module_rejected() {
    let hidden_dim = 64;
    let rank = 4;
    let seed = 7_u64;
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();

    let mut a = synthetic_vector(rank * hidden_dim, 200);
    let mut b = synthetic_vector(hidden_dim * rank, 201);

    let layers = vec![LoraLayerMut {
        layer_idx: 0,
        module: "conv1d",
        a: a.as_mut_slice(),
        b: b.as_mut_slice(),
        rank,
        d_in: hidden_dim,
        d_out: hidden_dim,
    }];

    let err = rotate_adapter_for_quarot(layers, seed, hidden_dim, &plan).unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("conv1d") && msg.contains("not in the rotation plan"),
        "should reject unknown module: {msg}"
    );
}

#[test]
fn rotate_adapter_misspelled_target_rejected() {
    let hidden_dim = 64;
    let rank = 4;
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();

    let mut a = synthetic_vector(rank * hidden_dim, 210);
    let mut b = synthetic_vector(hidden_dim * rank, 211);

    let layers = vec![LoraLayerMut {
        layer_idx: 3,
        module: "qproj", // misspelled — should be "q_proj"
        a: a.as_mut_slice(),
        b: b.as_mut_slice(),
        rank,
        d_in: hidden_dim,
        d_out: hidden_dim,
    }];

    let err = rotate_adapter_for_quarot(layers, 7, hidden_dim, &plan).unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("qproj") && msg.contains("not in the rotation plan"),
        "should reject misspelled module: {msg}"
    );
}

#[test]
fn rotate_adapter_input_side_dimension_mismatch_rejected() {
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();
    let mut a = synthetic_vector(4 * 32, 300);
    let mut b = synthetic_vector(64 * 4, 301);

    let layers = vec![LoraLayerMut {
        layer_idx: 0,
        module: "q_proj",
        a: a.as_mut_slice(),
        b: b.as_mut_slice(),
        rank: 4,
        d_in: 32, // mismatch: hidden_dim=64 but d_in=32
        d_out: 64,
    }];

    let norms = one_layer_norms(64);
    let err = rotate_adapter_for_quarot_with_prefusion_norms(layers, 7, 64, &plan, &norms)
        .unwrap_err()
        .to_string();
    assert!(err.contains("d_in=32"), "{err}");
}

#[test]
fn rotate_adapter_output_side_dimension_mismatch_rejected() {
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();
    let mut a = synthetic_vector(4 * 64, 400);
    let mut b = synthetic_vector(32 * 4, 401);

    let layers = vec![LoraLayerMut {
        layer_idx: 0,
        module: "o_proj",
        a: a.as_mut_slice(),
        b: b.as_mut_slice(),
        rank: 4,
        d_in: 64,
        d_out: 32, // mismatch: hidden_dim=64 but d_out=32
    }];

    let result = rotate_adapter_for_quarot(layers, 7, 64, &plan);
    assert!(result.is_err());
}

#[test]
fn counter_rotation_deterministic_across_calls() {
    let d_in = 64;
    let rank = 8;
    let seed = 99_u64;
    let a = synthetic_vector(rank * d_in, 500);

    let r = RandomizedHadamard::new(seed, d_in).unwrap();
    let mut a1 = a.clone();
    let mut a2 = a.clone();
    counter_rotate_a(&mut a1, rank, d_in, &r).unwrap();
    counter_rotate_a(&mut a2, rank, d_in, &r).unwrap();

    assert_eq!(a1, a2, "same seed must produce identical counter-rotation");
}

#[test]
fn b_rotation_deterministic_across_calls() {
    let d_out = 64;
    let rank = 8;
    let seed = 99_u64;
    let b = synthetic_vector(d_out * rank, 600);

    let r = RandomizedHadamard::new(seed, d_out).unwrap();
    let mut b1 = b.clone();
    let mut b2 = b.clone();
    rotate_b_output_side(&mut b1, d_out, rank, &r).unwrap();
    rotate_b_output_side(&mut b2, d_out, rank, &r).unwrap();

    assert_eq!(b1, b2, "same seed must produce identical B rotation");
}

// --- Pre-fusion norms (ADR-045 Amendment 1) ---

#[test]
fn rotate_adapter_without_prefusion_norms_refuses_input_side_before_touching_any_matrix() {
    let hidden_dim = 64;
    let rank = 4;
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();
    let mut a_o = synthetic_vector(rank * hidden_dim, 700);
    let mut b_o = synthetic_vector(hidden_dim * rank, 701);
    let mut a_g = synthetic_vector(rank * hidden_dim, 702);
    let mut b_g = synthetic_vector(hidden_dim * rank, 703);
    let originals = (a_o.clone(), b_o.clone(), a_g.clone(), b_g.clone());

    let layers = vec![
        LoraLayerMut {
            layer_idx: 0,
            module: "o_proj",
            a: a_o.as_mut_slice(),
            b: b_o.as_mut_slice(),
            rank,
            d_in: hidden_dim,
            d_out: hidden_dim,
        },
        LoraLayerMut {
            layer_idx: 2,
            module: "gate_proj",
            a: a_g.as_mut_slice(),
            b: b_g.as_mut_slice(),
            rank,
            d_in: hidden_dim,
            d_out: hidden_dim,
        },
    ];
    let err = rotate_adapter_for_quarot(layers, 7, hidden_dim, &plan).unwrap_err();
    match &err {
        InferenceError::QuarotPrefusionNormsMissing { layer, module } => {
            assert_eq!((*layer, module.as_str()), (2, "gate_proj"));
        }
        other => panic!("expected QuarotPrefusionNormsMissing, got {other}"),
    }
    assert_eq!(
        (a_o, b_o, a_g, b_g),
        originals,
        "a refusal must modify nothing"
    );
}

#[test]
fn rotate_adapter_without_prefusion_norms_still_rotates_an_output_side_only_adapter() {
    let hidden_dim = 64;
    let rank = 4;
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();
    let mut a = synthetic_vector(rank * hidden_dim, 710);
    let mut b = synthetic_vector(hidden_dim * rank, 711);
    let b_orig = b.clone();
    let report = rotate_adapter_for_quarot(
        vec![LoraLayerMut {
            layer_idx: 0,
            module: "down_proj",
            a: a.as_mut_slice(),
            b: b.as_mut_slice(),
            rank,
            d_in: hidden_dim,
            d_out: hidden_dim,
        }],
        7,
        hidden_dim,
        &plan,
    )
    .unwrap();
    assert_eq!(report.num_b_rotated(), 1);
    assert_ne!(b, b_orig);
}

#[test]
fn rotate_adapter_with_prefusion_norms_applies_one_plus_gamma_before_the_rotation() {
    let hidden_dim = 64;
    let rank = 4;
    let seed = 11_u64;
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();
    let norms = one_layer_norms(hidden_dim);
    for (module, kind) in [
        ("v_proj", PrefusionNormKind::InputLayernorm),
        ("up_proj", PrefusionNormKind::PostAttentionLayernorm),
    ] {
        let a = synthetic_vector(rank * hidden_dim, 720);
        let mut rotated = a.clone();
        let mut b = synthetic_vector(hidden_dim * rank, 721);
        rotate_adapter_for_quarot_with_prefusion_norms(
            vec![LoraLayerMut {
                layer_idx: 0,
                module,
                a: rotated.as_mut_slice(),
                b: b.as_mut_slice(),
                rank,
                d_in: hidden_dim,
                d_out: hidden_dim,
            }],
            seed,
            hidden_dim,
            &plan,
            &norms,
        )
        .unwrap();

        let gamma = norms.weight(0, kind).unwrap();
        let mut expected = a.clone();
        for row in expected.chunks_exact_mut(hidden_dim) {
            for (v, g) in row.iter_mut().zip(gamma) {
                *v *= 1.0 + g;
            }
        }
        let r = RandomizedHadamard::new(seed, hidden_dim).unwrap();
        counter_rotate_a(&mut expected, rank, hidden_dim, &r).unwrap();
        assert_eq!(rotated, expected, "{module}");
    }
}

#[test]
fn rotate_adapter_with_prefusion_norms_refuses_another_hidden_dim_and_a_layer_past_them() {
    let rank = 4;
    let plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();
    let mut a = synthetic_vector(rank * 64, 730);
    let mut b = synthetic_vector(64 * rank, 731);
    let err = rotate_adapter_for_quarot_with_prefusion_norms(
        vec![LoraLayerMut {
            layer_idx: 0,
            module: "q_proj",
            a: a.as_mut_slice(),
            b: b.as_mut_slice(),
            rank,
            d_in: 64,
            d_out: 64,
        }],
        7,
        64,
        &plan,
        &one_layer_norms(32),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("hidden_dim 32"), "{err}");

    let err = rotate_adapter_for_quarot_with_prefusion_norms(
        vec![LoraLayerMut {
            layer_idx: 1,
            module: "q_proj",
            a: a.as_mut_slice(),
            b: b.as_mut_slice(),
            rank,
            d_in: 64,
            d_out: 64,
        }],
        7,
        64,
        &plan,
        &one_layer_norms(64),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("past the 1 layers"), "{err}");
}
