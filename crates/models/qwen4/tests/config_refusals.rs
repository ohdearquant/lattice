//! Configurations that must be refused, each by a message naming the field.

use lattice_model_qwen4::Qwen4Config;
use serde_json::{Value, json};

const CONFIG: &str = include_str!("fixtures/qwen4_35b_a3b_config.json");

fn published() -> Value {
    serde_json::from_str(CONFIG).unwrap()
}

fn refusal(config: &Value) -> String {
    match Qwen4Config::from_json(&config.to_string()) {
        Ok(_) => String::from("accepted"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn a_changed_field_is_refused_by_name() {
    assert_eq!(refusal(&published()), "accepted");
    for (pointer, value, message) in [
        ("/model_type", json!("qwen3_5_moe"), "model_type"),
        (
            "/architectures",
            json!(["Qwen4MoeForCausalLM"]),
            "architectures",
        ),
        ("/tie_word_embeddings", json!(true), "tie_word_embeddings"),
        ("/language_model_only", json!(true), "language_model_only"),
        ("/image_token_id", json!(248_320), "image_token_id 248320"),
        ("/text_config/hidden_size", json!(0), "hidden_size is 0"),
        ("/text_config/hidden_act", json!("gelu"), "hidden_act"),
        ("/text_config/attention_bias", json!(true), "attention_bias"),
        ("/text_config/rms_norm_eps", json!(0.0), "rms_norm_eps"),
        ("/text_config/num_hidden_layers", json!(39), "layer_types"),
        (
            "/text_config/layer_types/0",
            json!("sliding_attention"),
            "sliding_attention",
        ),
        ("/text_config/eos_token_id", json!([]), "eos_token_id"),
        (
            "/text_config/eos_token_id",
            json!([1, 248_320]),
            "eos_token_id 248320",
        ),
        ("/text_config/hc_count", json!(1), "hc_count"),
        (
            "/text_config/output_gate_type",
            json!("tanh"),
            "unknown variant `tanh`",
        ),
        (
            "/text_config/linear_num_key_heads",
            json!(12),
            "linear_num_key_heads 12",
        ),
        (
            "/text_config/num_key_value_heads",
            json!(3),
            "num_key_value_heads 3",
        ),
        (
            "/text_config/indexer_kv_heads",
            json!(2),
            "indexer_kv_heads",
        ),
        (
            "/text_config/indexer_budget",
            json!(2047),
            "indexer_budget 2047",
        ),
        (
            "/text_config/indexer_head_dim",
            json!(32),
            "indexer_head_dim",
        ),
        (
            "/text_config/num_experts_per_tok",
            json!(257),
            "num_experts_per_tok is 257",
        ),
        (
            "/text_config/partial_rotary_factor",
            json!(0.5),
            "partial_rotary_factor",
        ),
        (
            "/text_config/rope_parameters/mrope_section",
            json!([11, 11, 11]),
            "mrope_section",
        ),
        (
            "/text_config/rope_parameters/rope_type",
            json!("yarn"),
            "rope_type",
        ),
        (
            "/text_config/rope_parameters/mrope_interleaved",
            json!(false),
            "mrope_interleaved",
        ),
        (
            "/text_config/ple_layer_ids",
            json!([4]),
            "not linear attention",
        ),
        (
            "/text_config/ple_layer_ids",
            json!([0]),
            "ple_layer_ids is 0",
        ),
        (
            "/text_config/ple_layer_ids",
            json!([2, 6]),
            "more than one layer",
        ),
        ("/text_config/ple_embed_dim", json!(2047), "ple_embed_dim"),
        ("/text_config/vocab_size", json!(0), "vocab_size is 0"),
        (
            "/text_config/make_ngram_vocab_size_divisible_by",
            json!(0),
            "make_ngram_vocab_size_divisible_by is 0",
        ),
        ("/text_config/ngram_size", json!(1), "n-gram head count"),
        (
            "/text_config/split_ngram_parts",
            json!(127),
            "split_ngram_parts 127",
        ),
        ("/text_config/mtp/hybrid", json!(false), "mtp.hybrid"),
        (
            "/text_config/mtp/rope_theta",
            json!(10_000),
            "mtp.rope_theta",
        ),
        (
            "/text_config/mtp/mtp_use_hidden_state_from_layer",
            json!(3),
            "mtp_use_hidden_state_from_layer",
        ),
        (
            "/text_config/mtp_num_hidden_layers",
            json!(2),
            "mtp_num_hidden_layers",
        ),
        (
            "/text_config/mtp_use_dedicated_embeddings",
            json!(true),
            "mtp_use_dedicated_embeddings",
        ),
        (
            "/vision_config/out_hidden_size",
            json!(4096),
            "out_hidden_size",
        ),
        (
            "/vision_config/deepstack_visual_indexes",
            json!([8]),
            "deepstack_visual_indexes",
        ),
        (
            "/vision_config/num_heads",
            json!(7),
            "vision_config.num_heads 7",
        ),
    ] {
        let mut config = published();
        *config.pointer_mut(pointer).expect(pointer) = value;
        let refusal = refusal(&config);
        assert!(refusal.contains(message), "{pointer}: {refusal}");
    }
}

#[test]
fn an_unknown_or_missing_field_is_refused() {
    for section in [
        "",
        "/text_config",
        "/text_config/rope_parameters",
        "/text_config/mtp",
        "/vision_config",
    ] {
        let mut config = published();
        let fields = config
            .pointer_mut(section)
            .unwrap()
            .as_object_mut()
            .unwrap();
        fields.insert("new_behaviour".into(), json!(1));
        let refusal = refusal(&config);
        assert!(
            refusal.contains("unknown field `new_behaviour`"),
            "{section}: {refusal}"
        );
    }
    let mut config = published();
    config["text_config"]
        .as_object_mut()
        .unwrap()
        .remove("hc_lowrank");
    assert!(refusal(&config).contains("missing field `hc_lowrank`"));
}

#[test]
fn oversized_geometry_is_refused_instead_of_overflowing() {
    for (field, value) in [
        ("hidden_size", json!(u64::MAX)),
        ("hidden_size", json!(1 << 20)),
        ("head_dim", json!(1 << 20)),
        ("linear_value_head_dim", json!(1 << 20)),
        ("heads_per_ngram", json!(usize::MAX)),
        ("ngram_vocab_size_base", json!(1u64 << 40)),
    ] {
        let mut config = published();
        config["text_config"][field] = value;
        assert_ne!(refusal(&config), "accepted", "{field}");
    }
}

#[test]
fn a_model_without_optional_parts_is_accepted() {
    let mut config = published();
    config.as_object_mut().unwrap().remove("vision_config");
    let text = config["text_config"].as_object_mut().unwrap();
    text.insert("ple_layer_ids".into(), json!([]));
    text.remove("mtp");
    text.remove("mtp_num_hidden_layers");
    let config = Qwen4Config::from_json(&config.to_string()).unwrap();
    assert!(config.vision.is_none());
    assert!(config.text.ngram().is_none() && config.text.prediction.is_none());
    let specs = lattice_model_qwen4::expected_tensors(&config);
    assert!(specs.iter().all(|spec| {
        !spec.name.contains(".ple.")
            && !spec.name.starts_with("mtp.")
            && !spec.name.contains("visual")
    }));
}
