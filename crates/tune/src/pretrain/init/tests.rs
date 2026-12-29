use super::*;

#[test]
fn the_mixer_matches_the_reference_sequence() {
    // SplitMix64 seeded with zero: its first three outputs.
    assert_eq!(draw(0, 0), 0xe220_a839_7b1d_cdaf);
    assert_eq!(draw(0, 1), 0x6e78_9e6a_a1b9_65f4);
    assert_eq!(draw(0, 2), 0x06c4_5d18_8009_454f);
    assert_eq!(unit(0), 0.5 / (1u64 << 52) as f64);
    assert!(unit(u64::MAX) < 1.0);
    assert!(unit(0) > 0.0);
}

#[test]
fn seed_seven_gives_reproducible_normal_samples() {
    let n = 65_536usize;
    let std = 0.02f64;
    let first = init_tensor("model.layers.0.mlp.up_proj.weight", 7, n, std).expect("init");
    let again = init_tensor("model.layers.0.mlp.up_proj.weight", 7, n, std).expect("init");
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&first), bits(&again));
    assert_eq!(first.len(), n);

    let mean = first.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
    let variance = first
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / (n - 1) as f64;
    assert!(mean.abs() <= 4.0 * std / (n as f64).sqrt(), "mean {mean}");
    let ratio = variance / (std * std) - 1.0;
    assert!(
        ratio.abs() <= 4.0 * (2.0 / (n - 1) as f64).sqrt(),
        "variance ratio {ratio}"
    );

    let other_name = init_tensor("model.layers.0.mlp.gate_proj.weight", 7, n, std).expect("init");
    let other_seed = init_tensor("model.layers.0.mlp.up_proj.weight", 8, n, std).expect("init");
    assert_ne!(bits(&first), bits(&other_name));
    assert_ne!(bits(&first), bits(&other_seed));
    assert_ne!(
        stream_key(7, "model.layers.0.mlp.up_proj.weight"),
        stream_key(7, "model.layers.0.mlp.gate_proj.weight")
    );
}

#[test]
fn each_pair_is_cosine_then_sine_of_two_draws() {
    let key = stream_key(7, "w");
    let values = init_tensor("w", 7, 4, 1.0).expect("init");
    for pair in 0..2u64 {
        let u1 = ((draw(key, 2 * pair) >> 12) as f64 + 0.5) / 4_503_599_627_370_496.0;
        let u2 = ((draw(key, 2 * pair + 1) >> 12) as f64 + 0.5) / 4_503_599_627_370_496.0;
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = 2.0 * PI * u2;
        let at = 2 * pair as usize;
        assert_eq!(values[at], (radius * angle.cos()) as f32);
        assert_eq!(values[at + 1], (radius * angle.sin()) as f32);
    }
    assert_ne!(values[0], values[1]);
}

#[test]
fn a_shorter_tensor_is_a_prefix_of_a_longer_one() {
    let long = init_tensor("w", 3, 6, 1.0).expect("init");
    for len in 0..6 {
        assert_eq!(
            init_tensor("w", 3, len, 1.0).expect("init"),
            long[..len].to_vec()
        );
    }
    let scaled = init_tensor("w", 3, 6, 0.5).expect("init");
    for (a, b) in scaled.iter().zip(&long) {
        assert!((f64::from(*a) - 0.5 * f64::from(*b)).abs() <= 1e-6);
    }
}

#[test]
fn scales_start_at_their_identity() {
    assert_eq!(init_norm(4, NormParam::OnePlusGamma), vec![0.0; 4]);
    assert_eq!(init_norm(3, NormParam::Direct), vec![1.0; 3]);
    assert_eq!(residual_std(0.02, 10), Ok(0.02 / 20f64.sqrt()));
    assert_eq!(residual_std(0.02, 0), Err(InitError::NoLayers));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::MAX, MAX_STD * 2.0] {
        assert!(init_tensor("w", 1, 4, bad).is_err(), "{bad}");
        assert!(
            matches!(residual_std(bad, 10), Err(InitError::BadStd(_))),
            "{bad}"
        );
    }
    assert_eq!(residual_std(MAX_STD, 1), Ok(MAX_STD / 2f64.sqrt()));
}

#[test]
fn the_largest_accepted_std_gives_finite_samples() {
    let values = init_tensor("w", 1, 4096, MAX_STD).expect("init");
    assert!(values.iter().all(|value| value.is_finite()));
}

#[test]
fn a_model_plan_is_keyed_by_name() {
    let specs = [
        (
            "model.embed_tokens.weight",
            8,
            TensorInit::Normal { std: 0.02 },
        ),
        (
            "model.norm.weight",
            4,
            TensorInit::Norm(NormParam::OnePlusGamma),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            8,
            TensorInit::Normal { std: 0.01 },
        ),
    ];
    let weights = init_tensors(7, &specs).expect("init");
    assert_eq!(weights.len(), 3);
    assert_eq!(weights["model.norm.weight"], vec![0.0; 4]);
    assert_eq!(
        weights["model.embed_tokens.weight"],
        init_tensor("model.embed_tokens.weight", 7, 8, 0.02).expect("init")
    );
    let reversed: Vec<_> = specs.iter().rev().copied().collect();
    assert_eq!(init_tensors(7, &reversed).expect("init"), weights);

    let duplicate = [
        ("w", 2, TensorInit::Normal { std: 1.0 }),
        ("w", 2, TensorInit::Normal { std: 1.0 }),
    ];
    assert_eq!(
        init_tensors(7, &duplicate),
        Err(InitError::DuplicateName("w".to_owned()))
    );
    let duplicate_norm = [
        ("g", 2, TensorInit::Norm(NormParam::Direct)),
        ("g", 2, TensorInit::Norm(NormParam::Direct)),
    ];
    assert_eq!(
        init_tensors(7, &duplicate_norm),
        Err(InitError::DuplicateName("g".to_owned()))
    );
    assert_eq!(
        reject_shared_streams(&[("a", 5), ("b", 6), ("c", 5)]),
        Err(InitError::DuplicateStream {
            first: "a".to_owned(),
            second: "c".to_owned()
        })
    );
}
