use std::collections::HashMap;

use lattice_lora::LoraLayer;
use lattice_lora::codec::{apply_peft_sidecar, decode_peft_safetensors, parse_peft_sidecar};
use sha2::{Digest, Sha256};

use super::*;
use crate::{Qwen4Config, expected_tensors};

const PUBLISHED: &str = include_str!("../../tests/fixtures/qwen4_35b_a3b_config.json");
const SMALL: &str = include_str!("../../tests/fixtures/metal_decoder/config.json");
const TARGETS: [&str; 10] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
];

#[test]
fn projection_paths_match_the_checkpoint_on_every_layer() {
    for (json, count) in [(PUBLISHED, 250), (SMALL, 26)] {
        let config = Qwen4Config::from_json(json).unwrap();
        let tensors: HashMap<_, _> = expected_tensors(&config)
            .into_iter()
            .map(|t| (t.name, t.shape))
            .collect();
        let layout = config.text.lora_layout();
        assert_eq!(layout.layers, "model.language_model.layers");
        assert_eq!(layout.targets.num_layers(), config.text.layers.len());
        let (mut found, mut parameters) = (0, 0);
        for i in 0..config.text.layers.len() {
            for module in TARGETS {
                let key = format!("model.language_model.layers.{i}.{module}.weight");
                let result = layout.targets.projection_shape(i, module);
                if let Some(dims) = tensors.get(&key) {
                    let shape = result.unwrap();
                    assert_eq!(dims.as_slice(), [shape.d_out, shape.d_in], "{key}");
                    parameters += 16 * (shape.d_in + shape.d_out);
                    found += 1;
                } else {
                    assert!(result.is_err(), "{key}");
                }
            }
            for path in [
                "q_proj",
                "self_attn.in_proj_qkv",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
                "mlp.gate",
                "mlp.shared_expert_gate",
                "mlp.experts.0.gate_proj",
                "mlp.experts.gate_up_proj",
                "mlp.experts.down_proj",
                "linear_attn.in_proj_a",
                "linear_attn.in_proj_b",
                "linear_attn.conv1d",
                "self_attn.indexer.index_qk_proj",
                "self_attn.q_norm",
                "ple.key_proj",
                "mtp.layers.0.self_attn.q_proj",
            ] {
                assert!(
                    layout.targets.projection_shape(i, path).is_err(),
                    "{i}.{path}"
                );
            }
        }
        assert_eq!(found, count);
        assert_eq!(parameters, if count == 250 { 19_169_280 } else { 44_032 });
        assert!(
            config
                .text
                .projection_shape(config.text.layers.len(), TARGETS[7])
                .is_err()
        );
    }
}

pub(crate) fn small_projections(config: &Qwen4TextConfig) -> Vec<(usize, &'static str, LoraLayer)> {
    let layout = config.lora_layout();
    let mut rows = Vec::new();
    for i in 0..4 {
        for module in TARGETS {
            let Ok(LoraProjectionShape { d_in, d_out }) =
                layout.targets.projection_shape(i, module)
            else {
                continue;
            };
            let n = rows.len();
            let a = (0..2 * d_in)
                .map(|k| {
                    let (r, c) = (k / d_in, k % d_in);
                    (((c * 5 + r * 7 + n * 3) % 61) as f32 - 30.) / 1024.
                })
                .collect();
            let b = (0..2 * d_out)
                .map(|k| {
                    let (r, c) = (k / 2, k % 2);
                    (((r * 13 + c * 11 + n * 17 + 1) % 59) as f32 - 29.) / 2048.
                })
                .collect();
            rows.push((
                i,
                module,
                LoraLayer {
                    a,
                    b,
                    d_in,
                    d_out,
                    rank: 2,
                },
            ));
        }
    }
    assert_eq!(rows.len(), 26);
    rows
}

#[test]
fn all_small_projections_round_trip_in_the_original_model_tree() {
    let config = Qwen4Config::from_json(SMALL).unwrap();
    let layout = config.text.lora_layout();
    let rows = small_projections(&config.text);
    let bytes = layout
        .encode(
            rows.iter().map(|(i, path, l)| (*i, *path, l)),
            HashMap::from([("alpha".to_owned(), "4".to_owned())]),
        )
        .unwrap();
    assert!(decode_peft_safetensors(&bytes).is_err());
    let mut decoded = layout.decode(&bytes).unwrap();
    assert_eq!(decoded.layers.len(), 26);
    let mut digest = Sha256::new();
    for (i, module, expected) in rows {
        let actual = &decoded.layers[&(i, module.to_owned())];
        assert_eq!(actual.a, expected.a);
        assert_eq!(actual.b, expected.b);
        for value in actual.a.iter().chain(&actual.b) {
            digest.update(value.to_le_bytes());
        }
        let name = format!("base_model.model.model.language_model.layers.{i}.{module}");
        for suffix in [".lora_A.weight", ".lora_B.weight"] {
            let key = format!("{name}{suffix}");
            assert!(
                bytes.windows(key.len()).any(|w| w == key.as_bytes()),
                "{key}"
            );
        }
    }
    // Digest of the 5,504 independently generated rank-two coefficients in layer/target order.
    assert_eq!(
        lattice_inference_core::hex_lower(&digest.finalize()),
        "f8a37a5f1c959c3f038c99d1a60660d475b8f446016747915f24457b8d37beb8"
    );
    let targets = serde_json::json!({"r":2,"lora_alpha":4,"target_modules":TARGETS});
    let sidecar = parse_peft_sidecar(targets.to_string().as_bytes()).unwrap();
    apply_peft_sidecar(&mut decoded, &sidecar).unwrap();
    assert_eq!(decoded.alpha, 4.);
}

#[test]
fn a_plausible_shape_does_not_authorize_a_different_target() {
    let config = Qwen4Config::from_json(SMALL).unwrap();
    let layout = config.text.lora_layout();
    let l = LoraLayer {
        a: vec![1.; 32],
        b: vec![-1.; 32],
        rank: 1,
        d_in: 32,
        d_out: 32,
    };
    for (i, path) in [
        (0, "self_attn.k_proj"),
        (0, "mlp.gate_proj"),
        (3, "mlp.shared_expert_gate"),
        (3, "mlp.experts.0.down_proj"),
        (0, "linear_attn.in_proj_a"),
        (4, TARGETS[7]),
    ] {
        let name = format!("base_model.model.model.language_model.layers.{i}.{path}.lora_A.weight");
        let error = layout
            .encode([(0, TARGETS[7], &l), (i, path, &l)], HashMap::new())
            .unwrap_err();
        assert!(error.message().contains(&name), "{error}");
    }
    let bytes = layout
        .encode([(0, TARGETS[7], &l)], HashMap::new())
        .unwrap();
    let other = b"mlp.shared_expert.fake_proj";
    let mut edited = bytes;
    let start = edited
        .windows(other.len())
        .position(|s| s == TARGETS[7].as_bytes())
        .unwrap();
    edited[start..start + other.len()].copy_from_slice(other);
    let error = layout.decode(&edited).unwrap_err();
    assert!(error.message().contains("base_model.model.model.language_model.layers.0.mlp.shared_expert.fake_proj.lora_A.weight"),"{error}");
}

#[test]
fn invalid_widths_are_errors_even_after_configuration_changes() {
    let mut text = Qwen4Config::from_json(SMALL).unwrap().text;
    text.sparse_attention.head_dim = usize::MAX;
    text.linear_attention.num_value_heads = usize::MAX;
    text.moe.shared_width = 0;
    for module in TARGETS {
        let i = if module.starts_with("self_attn.") {
            2
        } else {
            0
        };
        assert!(text.projection_shape(i, module).is_err(), "{module}");
    }
    text.linear_attention.num_value_heads = 1;
    text.linear_attention.key_head_dim = usize::MAX / 4;
    assert!(text.projection_shape(0, "linear_attn.in_proj_qkv").is_err());
}
