//! Offline comparisons with the published Cascade 3 index and all thirteen shard headers.

use lattice_model_nemotron_h::{
    LayerKind, NemotronHConfig, StoredElement, TensorSpec, check_tensor_names, expected_tensors,
    stored_bytes,
};
use serde::Deserialize;
use serde_json::{Value, json};

const CONFIG: &str = include_str!("fixtures/cascade3_config.json");
const LAYOUT: &str = include_str!("fixtures/cascade3_layout.json");

fn checkpoint() -> Vec<TensorSpec> {
    // Every layer number and expert range comes from the file headers, independent of the config.
    #[derive(Deserialize)]
    struct Row(String, Vec<usize>, usize, String, Vec<usize>);
    let mut out = Vec::new();
    for Row(key, layers, count, dtype, shape) in serde_json::from_str::<Vec<Row>>(LAYOUT).unwrap() {
        let element = match dtype.as_str() {
            "BF16" => StoredElement::Bf16,
            "F32" => StoredElement::F32,
            _ => panic!("unexpected dtype {dtype}"),
        };
        for i in layers {
            let layer = key.replace("{layer}", &i.to_string());
            for j in 0..count {
                out.push(TensorSpec {
                    name: layer.replace("{expert}", &j.to_string()),
                    element,
                    shape: shape.clone(),
                });
            }
        }
    }
    out
}

fn names(specs: &[TensorSpec]) -> impl DoubleEndedIterator<Item = &str> {
    specs.iter().map(|s| s.name.as_str())
}

#[test]
fn all_published_names_shapes_and_types_match() {
    let config = NemotronHConfig::from_json(CONFIG).unwrap();
    assert_eq!(config.layers().len(), 52);
    assert_eq!(config.hidden_size(), 2688);
    assert_eq!(config.mamba_width(), 4096);
    assert_eq!(config.max_position_embeddings(), 1_048_576);
    let mut actual = expected_tensors(&config);
    let mut expected = checkpoint();
    assert_eq!(actual.len(), 6243);
    check_tensor_names(&actual, names(&expected).rev()).unwrap();
    actual.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    expected.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    for (spec, published) in actual.iter().zip(&expected) {
        assert_eq!(spec, published);
    }
    let mut parameters = 0u64;
    let mut buffers = 0u64;
    for spec in &actual {
        let count = spec.shape.iter().map(|&d| d as u64).product::<u64>();
        match spec.element {
            StoredElement::Bf16 => parameters += count,
            StoredElement::F32 => buffers += count,
        }
    }
    assert_eq!((parameters, buffers), (31_577_937_344, 2944));
    assert_eq!(stored_bytes(&actual), Some(63_155_886_464));
}

#[test]
fn a_wrong_mixer_at_any_layer_fails_the_index_check() {
    let expected = checkpoint();
    let mut cfg: Value = serde_json::from_str(CONFIG).unwrap();
    let pattern = cfg["hybrid_override_pattern"].as_str().unwrap().to_owned();
    for (i, code) in pattern.bytes().enumerate() {
        let mut wrong = pattern.clone();
        wrong.replace_range(i..i + 1, if code == b'M' { "*" } else { "M" });
        cfg["hybrid_override_pattern"] = json!(wrong);
        let config = NemotronHConfig::from_json(&cfg.to_string()).unwrap();
        let err = check_tensor_names(&expected_tensors(&config), names(&expected)).unwrap_err();
        assert!(err.to_string().contains(&format!("layers.{i}.")), "{err}");
    }
}

#[test]
fn a_missing_expert_projection_or_a_duplicate_cannot_hide_in_other_shards() {
    let specs = expected_tensors(&NemotronHConfig::from_json(CONFIG).unwrap());
    let last = "backbone.layers.51.mixer.experts.127.down_proj.weight";
    let missing = check_tensor_names(&specs, names(&specs).filter(|&n| n != last)).unwrap_err();
    assert!(
        missing
            .to_string()
            .contains(&format!("missing tensor: {last}"))
    );
    for (name, reason) in [(last, "repeated"), ("lm_head.bias", "unknown")] {
        let error = check_tensor_names(&specs, names(&specs).chain([name])).unwrap_err();
        assert!(
            error
                .to_string()
                .contains(&format!("{reason} tensor: {name}"))
        );
    }
    let duplicate = [specs[0].clone(), specs[0].clone()];
    assert!(check_tensor_names(&duplicate, names(&specs[..1])).is_err());
}

#[test]
fn equal_counts_and_bytes_do_not_make_layers_interchangeable() {
    let swapped = CONFIG.replacen("MEMEM*", "M*MEME", 1);
    let specs = expected_tensors(&NemotronHConfig::from_json(&swapped).unwrap());
    let expected = checkpoint();
    assert_eq!(specs.len(), expected.len());
    assert_eq!(stored_bytes(&specs), stored_bytes(&expected));
    assert!(check_tensor_names(&specs, names(&expected)).is_err());
}

#[test]
fn shapes_follow_independent_mamba_router_and_attention_dimensions() {
    let mut cfg: Value = serde_json::from_str(CONFIG).unwrap();
    let changes = json!({
        "num_hidden_layers": 3, "hybrid_override_pattern": "ME*", "hidden_size": 7,
        "mamba_num_heads": 6, "mamba_head_dim": 4, "n_groups": 2, "ssm_state_size": 3,
        "num_attention_heads": 6, "num_key_value_heads": 2, "head_dim": 3,
        "n_routed_experts": 6, "num_experts_per_tok": 4, "n_group": 3, "topk_group": 2,
        "moe_intermediate_size": 5, "moe_shared_expert_intermediate_size": 9
    });
    cfg.as_object_mut()
        .unwrap()
        .extend(changes.as_object().unwrap().clone());
    let config = NemotronHConfig::from_json(&cfg.to_string()).unwrap();
    assert_eq!(
        config.layers(),
        &[LayerKind::Mamba, LayerKind::Moe, LayerKind::Attention]
    );
    let specs = expected_tensors(&config);
    for (suffix, shape) in [
        ("0.mixer.in_proj.weight", [66, 7]),
        ("0.mixer.out_proj.weight", [7, 24]),
        ("1.mixer.experts.5.down_proj.weight", [7, 5]),
        ("1.mixer.shared_experts.up_proj.weight", [9, 7]),
        ("2.mixer.q_proj.weight", [18, 7]),
        ("2.mixer.v_proj.weight", [6, 7]),
    ] {
        let name = format!("backbone.layers.{suffix}");
        let spec = specs.iter().find(|s| s.name == name).unwrap();
        assert_eq!(spec.shape, shape, "{name}");
    }
    cfg["num_experts_per_tok"] = json!(5);
    assert!(NemotronHConfig::from_json(&cfg.to_string()).is_err());
}

#[test]
fn unsupported_or_inconsistent_settings_are_refused() {
    for (key, replacement) in [
        ("model_type", json!("other")),
        ("architectures", json!(["Other"])),
        ("layer_types", json!(["full_attention"])),
        ("tie_word_embeddings", json!(true)),
        ("mlp_hidden_act", json!("silu")),
        ("mamba_hidden_act", json!("relu2")),
        ("mamba_proj_bias", json!(true)),
        ("use_conv_bias", json!(false)),
        ("use_bias", json!(true)),
        ("attention_bias", json!(true)),
        ("mlp_bias", json!(true)),
        ("sliding_window", json!(256)),
        ("residual_in_fp32", json!(true)),
        ("norm_eps", json!(1.0)),
        ("norm_topk_prob", json!(false)),
        ("routed_scaling_factor", json!(0.0)),
        ("num_hidden_layers", json!(51)),
        ("num_key_value_heads", json!(3)),
        ("head_dim", json!(0)),
        ("n_groups", json!(3)),
        ("n_group", json!(3)),
        ("n_group", json!(128)),
        ("topk_group", json!(2)),
        ("num_experts_per_tok", json!(129)),
        ("n_shared_experts", json!(2)),
        ("n_routed_experts", json!(65536)),
        ("hidden_size", json!(u64::MAX)),
        ("vocab_size", json!(11)),
        ("conv_kernel", json!(0)),
        ("max_position_embeddings", json!(0)),
        ("mamba_head_dim", json!(65536)),
        ("ssm_state_size", json!(u64::MAX)),
    ] {
        let mut cfg: Value = serde_json::from_str(CONFIG).unwrap();
        cfg[key] = replacement;
        assert!(
            NemotronHConfig::from_json(&cfg.to_string()).is_err(),
            "{key}"
        );
    }
    let unsupported = CONFIG.replacen("MEMEM*", "MEM-M*", 1);
    assert!(
        NemotronHConfig::from_json(&unsupported)
            .unwrap_err()
            .to_string()
            .contains("layer 3")
    );
    let duplicate = CONFIG.replacen('{', r#"{"n_groups":8,"#, 1);
    assert!(NemotronHConfig::from_json(&duplicate).is_err());
}

#[test]
fn the_in_memory_path_observes_the_same_file_limit() {
    let too_long = format!(
        "{CONFIG}{}",
        " ".repeat(lattice_weights::bounded_config::MAX_CONFIG_JSON_BYTES as usize)
    );
    assert!(
        NemotronHConfig::from_json(&too_long)
            .unwrap_err()
            .to_string()
            .contains("too large")
    );
}

#[test]
fn payload_overflow_is_reported_for_one_tensor_or_the_sum() {
    let half = TensorSpec {
        name: "a".into(),
        shape: vec![1 << 30, 1 << 30, 2],
        element: StoredElement::F32,
    };
    assert_eq!(stored_bytes(std::slice::from_ref(&half)), Some(1 << 63));
    let mut large = half.clone();
    large.shape.push(2);
    assert_eq!(stored_bytes(&[large]), None);
    assert_eq!(stored_bytes(&[half.clone(), half]), None);
}
