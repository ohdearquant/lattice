//! Exact comparison with the main model's shape and dtype records.

use lattice_model_muse_glimmer::{
    Attention, ModelPart, MuseGlimmerConfig, TensorSpec, check_tensor_names, expected_tensors,
    stored_bytes,
};
use serde::Deserialize;
use serde_json::{Value, json};

const CONFIG: &str = include_str!("fixtures/glimmer_config.json");
const LAYOUT: &str = include_str!("fixtures/glimmer_layout.json");

fn config() -> MuseGlimmerConfig {
    MuseGlimmerConfig::from_json(CONFIG).unwrap()
}

fn published() -> Vec<TensorSpec> {
    #[derive(Deserialize)]
    struct Row(String, usize, String, String, Vec<usize>);
    let mut specs = Vec::new();
    for Row(key, count, part, dtype, shape) in serde_json::from_str::<Vec<Row>>(LAYOUT).unwrap() {
        let part = match part.as_str() {
            "text" => ModelPart::Text,
            "vision" => ModelPart::Vision,
            "projector" => ModelPart::Projector,
            _ => panic!("unknown part {part}"),
        };
        assert_eq!(dtype, TensorSpec::DTYPE);
        for i in 0..count {
            specs.push(TensorSpec {
                name: key.replace("{layer}", &i.to_string()),
                part,
                shape: shape.clone(),
            });
        }
    }
    specs
}

#[test]
fn all_published_names_parts_and_shapes_match() {
    let mut actual = expected_tensors(&config());
    let mut expected = published();
    assert_eq!(actual.len(), 1436);
    check_tensor_names(&actual, expected.iter().rev().map(|s| s.name.as_str())).unwrap();
    actual.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    expected.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    for (a, b) in actual.iter().zip(&expected) {
        assert_eq!(a, b);
    }
    assert_eq!(stored_bytes(&actual), Some(59_553_253_376));
    for (part, count, bytes) in [
        (ModelPart::Text, 627, 55_709_561_856),
        (ModelPart::Vision, 806, 3_705_279_488),
        (ModelPart::Projector, 3, 138_412_032),
    ] {
        let part_specs = actual
            .iter()
            .filter(|s| s.part == part)
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(part_specs.len(), count);
        assert_eq!(stored_bytes(&part_specs), Some(bytes));
    }
}

#[test]
fn attention_schedules_and_rotary_bases_match_each_layer() {
    let c = config();
    assert_eq!(c.max_position_embeddings(), 1_048_576);
    assert_eq!(c.sliding_window(), 2048);
    assert_eq!((c.text_layers().len(), c.vision_layers().len()), (52, 50));
    assert_eq!(c.layer_rope_theta().len(), 52);
    for (i, &layer) in c.text_layers().iter().enumerate() {
        let expected = if i % 4 == 3 {
            (Attention::Full, 0.0)
        } else {
            (Attention::Sliding, 500_000.0)
        };
        assert_eq!((layer, c.layer_rope_theta()[i]), expected, "text layer {i}");
    }
    for (i, &layer) in c.vision_layers().iter().enumerate() {
        let expected = if i % 4 == 3 || i == 49 {
            Attention::Full
        } else {
            Attention::Window
        };
        assert_eq!(layer, expected, "vision layer {i}");
    }
}

#[test]
fn geometry_and_layer_order_follow_the_input() {
    let mut cfg: Value = serde_json::from_str(CONFIG).unwrap();
    let t = &mut cfg["text_config"];
    t["hidden_size"] = json!(32);
    t["num_hidden_layers"] = json!(2);
    t["layer_types"] = json!(["full_attention", "sliding_attention"]);
    t["layer_rope_theta"] = json!([0, 500000]);
    t["num_attention_heads"] = json!(6);
    t["num_key_value_heads"] = json!(2);
    t["head_dim"] = json!(4);
    t["intermediate_size"] = json!(45);
    let v = &mut cfg["vision_config"];
    v["hidden_size"] = json!(24);
    v["num_hidden_layers"] = json!(2);
    v["layer_types"] = json!(["full_attention", "window_attention"]);
    v["num_attention_heads"] = json!(3);
    v["intermediate_size"] = json!(56);
    v["patch_size"] = json!(3);
    v["pos_emb_height"] = json!(4);
    v["pos_emb_width"] = json!(4);
    v["max_position_embeddings"] = json!(16);
    cfg["projector_hidden_size"] = json!(17);
    cfg["out_hidden_size"] = json!(96);

    let c = MuseGlimmerConfig::from_json(&cfg.to_string()).unwrap();
    assert_eq!(c.text_layers(), &[Attention::Full, Attention::Sliding]);
    assert_eq!(c.vision_layers(), &[Attention::Full, Attention::Window]);
    let specs = expected_tensors(&c);
    assert_eq!(specs.len(), 68);
    for (name, shape) in [
        (
            "language_model.layers.0.self_attn.gate_proj.weight",
            [24, 32],
        ),
        ("language_model.layers.1.self_attn.k_proj.weight", [8, 32]),
        ("language_model.layers.0.mlp.down_proj.weight", [32, 45]),
        ("vision_tower.layers.1.mlp.fc1.weight", [56, 24]),
        (
            "vision_tower.patch_embedder.patch_embedding.weight",
            [24, 54],
        ),
        (
            "vision_tower.patch_embedder.position_embedding_table.weight",
            [16, 24],
        ),
        ("vision_adapter.fc1.weight", [17, 96]),
        ("vision_projection.weight", [32, 17]),
    ] {
        let key = format!("model.{name}");
        let item = specs.iter().find(|s| s.name == key).unwrap();
        assert_eq!(item.shape, shape, "{key}");
    }
}

#[test]
fn no_vision_component_can_be_dropped_or_replaced() {
    let specs = expected_tensors(&config());
    let names: Vec<_> = specs.iter().map(|s| s.name.as_str()).collect();
    for name in [
        "model.vision_tower.layers.49.attn.proj.bias",
        "model.vision_projection.weight",
    ] {
        let err =
            check_tensor_names(&specs, names.iter().copied().filter(|&n| n != name)).unwrap_err();
        assert!(err.to_string().contains(&format!("missing tensor: {name}")));
    }
    for (key, reason) in [
        ("lm_head.weight", "repeated"),
        ("draft.lm_head.weight", "unknown"),
    ] {
        let err = check_tensor_names(&specs, names.iter().copied().chain([key])).unwrap_err();
        assert!(err.to_string().contains(&format!("{reason} tensor: {key}")));
    }
    let duplicate = [specs[0].clone(), specs[0].clone()];
    assert!(check_tensor_names(&duplicate, [names[0]]).is_err());
}

#[test]
fn rejects_inconsistent_shapes_schedules_and_unsupported_modes() {
    for (path, value) in [
        ("/model_type", json!("other")),
        ("/architectures", json!(["Other"])),
        ("/dtype", json!("float32")),
        ("/out_hidden_size", json!(4096)),
        ("/projector_hidden_size", json!(0)),
        ("/projector_hidden_act", json!("silu")),
        ("/image_token_id", json!(202048)),
        ("/text_config/tie_word_embeddings", json!(true)),
        ("/text_config/num_key_value_heads", json!(3)),
        ("/text_config/head_dim", json!(127)),
        ("/text_config/attention_bias", json!(true)),
        ("/text_config/layer_types/1", json!("window_attention")),
        ("/text_config/layer_types/3", json!("sliding_attention")),
        ("/text_config/layer_rope_theta/0", json!(0)),
        ("/text_config/layer_rope_theta/3", json!(500000)),
        ("/text_config/layer_rope_theta", json!([500000])),
        ("/text_config/num_hidden_layers", json!(51)),
        ("/text_config/sliding_window", json!(0)),
        ("/text_config/rope_parameters/rope_type", json!("other")),
        ("/text_config/qk_scale_factor", json!(0)),
        ("/vision_config/num_attention_heads", json!(0)),
        ("/vision_config/layer_types/0", json!("sliding_attention")),
        ("/vision_config/num_hidden_layers", json!(49)),
        ("/vision_config/patch_size", json!(u64::MAX)),
        ("/vision_config/pos_emb_height", json!(31)),
        ("/vision_config/patch_temporal", json!(0)),
        ("/vision_config/merge_size", json!(0)),
        ("/vision_config/use_ij_pos_encoding", json!(false)),
        ("/vision_config/video_compression_ratio", json!(0)),
    ] {
        let mut cfg: Value = serde_json::from_str(CONFIG).unwrap();
        *cfg.pointer_mut(path).unwrap() = value;
        assert!(
            MuseGlimmerConfig::from_json(&cfg.to_string()).is_err(),
            "{path}"
        );
    }
}

#[test]
fn rejects_unknown_duplicate_and_oversized_input() {
    for key in [
        "",
        "/text_config",
        "/vision_config",
        "/text_config/rope_parameters",
    ] {
        let mut cfg: Value = serde_json::from_str(CONFIG).unwrap();
        cfg.pointer_mut(key).unwrap()["unrecognised"] = json!(true);
        assert!(
            MuseGlimmerConfig::from_json(&cfg.to_string()).is_err(),
            "{key}"
        );
    }
    let duplicate = CONFIG.replacen('{', r#"{"image_token_id":200092,"#, 1);
    assert!(MuseGlimmerConfig::from_json(&duplicate).is_err());
    let mut oversized = CONFIG.to_string();
    oversized
        .push_str(&" ".repeat(lattice_weights::bounded_config::MAX_CONFIG_JSON_BYTES as usize));
    assert!(
        MuseGlimmerConfig::from_json(&oversized)
            .unwrap_err()
            .to_string()
            .contains("too large")
    );
}

#[test]
fn payload_size_checks_multiplication_and_addition() {
    let mut half = TensorSpec {
        name: "x".into(),
        shape: vec![1 << 30, 1 << 30, 4],
        part: ModelPart::Text,
    };
    assert_eq!(stored_bytes(std::slice::from_ref(&half)), Some(1 << 63));
    assert_eq!(stored_bytes(&[half.clone(), half.clone()]), None);
    half.shape.push(2);
    assert_eq!(stored_bytes(&[half]), None);
}
