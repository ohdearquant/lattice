use super::*;

fn assert_dense_shapes(layers: &[usize], cases: &[(&str, usize, usize)]) {
    let config = Qwen35Config::qwen35_0_8b();
    for &layer in layers {
        for &(module, d_in, d_out) in cases {
            assert_eq!(
                qwen35_projection_shape(&config, layer, module),
                Ok(LoraProjectionShape { d_in, d_out }),
                "unexpected shape for {module} on layer {layer}"
            );
        }
    }
}

#[test]
fn qwen35_projection_shape_covers_full_attention_modules() {
    assert_dense_shapes(
        &[3],
        &[
            ("q_proj", 1024, 4096),
            ("k_proj", 1024, 512),
            ("v_proj", 1024, 512),
            ("o_proj", 2048, 1024),
        ],
    );
}

#[test]
fn qwen35_projection_shape_covers_gdn_modules_including_alpha_and_beta() {
    assert_dense_shapes(
        &[0],
        &[
            ("in_proj_qkv", 1024, 6144),
            ("in_proj_z", 1024, 2048),
            ("in_proj_b", 1024, 16),
            ("in_proj_a", 1024, 16),
            ("out_proj", 2048, 1024),
        ],
    );
}

#[test]
fn qwen35_projection_shape_uses_value_heads_for_gdn_alpha_and_beta() {
    let config = Qwen35Config::qwen36_35b_a3b();
    assert_eq!(config.linear_num_key_heads, 16);
    assert_eq!(config.linear_num_value_heads(), 32);

    for module in ["in_proj_b", "in_proj_a"] {
        assert_eq!(
            qwen35_projection_shape(&config, 0, module),
            Ok(LoraProjectionShape {
                d_in: config.hidden_size,
                d_out: 32,
            }),
            "{module} must use the asymmetric value-head count"
        );
    }
}

#[test]
fn qwen35_projection_shape_accepts_mlp_modules_on_both_layer_types() {
    assert_dense_shapes(
        &[0, 3],
        &[
            ("gate_proj", 1024, 3584),
            ("up_proj", 1024, 3584),
            ("down_proj", 3584, 1024),
        ],
    );
}

#[test]
fn moe_rejects_dense_mlp_lora_on_both_layer_types() {
    let config = Qwen35Config::qwen36_35b_a3b();
    for layer in [0, 3] {
        for module in ["gate_proj", "up_proj", "down_proj"] {
            let error = qwen35_projection_shape(&config, layer, module).unwrap_err();
            assert!(error.contains("MoE") && error.contains(module), "{error}");
        }
    }
}

#[test]
fn qwen35_projection_shape_rejects_wrong_layer_types() {
    let config = Qwen35Config::qwen35_0_8b();

    assert_eq!(
        qwen35_projection_shape(&config, 0, "q_proj"),
        Err("module 'q_proj' is a full-attention projection but layer 0 is GDN".to_string())
    );
    assert_eq!(
        qwen35_projection_shape(&config, 3, "in_proj_qkv"),
        Err("module 'in_proj_qkv' is a GDN projection but layer 3 is full-attention".to_string())
    );
}

#[test]
fn qwen35_projection_shape_rejects_unknown_and_out_of_range_targets() {
    let config = Qwen35Config::qwen35_0_8b();

    assert_eq!(
        qwen35_projection_shape(&config, 3, "q_porj"),
        Err("unknown LoRA module 'q_porj'".to_string())
    );
    assert_eq!(
        qwen35_projection_shape(&config, config.num_hidden_layers, "q_proj"),
        Err("layer 24 is out of range for Qwen3.5 model with 24 layers".to_string())
    );
}

#[test]
fn qwen_geometry_matches_projection_helper_for_both_layer_kinds_and_errors() {
    let modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "query",
        "unknown",
    ];
    for config in [Qwen35Config::qwen35_0_8b(), Qwen35Config::qwen36_35b_a3b()] {
        let geometry = Qwen35LoraGeometry::new(&config);
        assert_eq!(geometry.num_layers(), config.num_hidden_layers);
        let full = (0..config.num_hidden_layers)
            .find(|&layer| config.is_full_attention(layer))
            .unwrap();
        let linear = (0..config.num_hidden_layers)
            .find(|&layer| !config.is_full_attention(layer))
            .unwrap();
        for layer in [full, linear, config.num_hidden_layers] {
            for module in modules {
                assert_eq!(
                    geometry.projection_shape(layer, module),
                    qwen35_projection_shape(&config, layer, module),
                    "layer {layer}, module {module}"
                );
            }
        }
    }
}
