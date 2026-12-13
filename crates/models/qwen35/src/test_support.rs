//! Unsupported Qwen3.5 fixtures for version-coupled consumers.

/// The existing scoring witness, without duplicating its private fixture factory.
pub fn reference_scoring_fixture() -> (
    lattice_arch::qwen35_config::Qwen35Config,
    crate::model::qwen35::ModelWeights,
) {
    crate::reference_scoring_fixture::option_scoring_fixture()
}

use std::path::Path;

fn tiny_vlm_checkpoint_shapes() -> Vec<(String, Vec<usize>)> {
    let hidden = 8usize;
    let mut shapes = vec![
        (
            "model.language_model.embed_tokens.weight".to_string(),
            vec![16, hidden],
        ),
        ("model.language_model.norm.weight".to_string(), vec![hidden]),
        (
            "model.language_model.layers.0.input_layernorm.weight".to_string(),
            vec![hidden],
        ),
        (
            "model.language_model.layers.0.post_attention_layernorm.weight".to_string(),
            vec![hidden],
        ),
        (
            "model.language_model.layers.0.mlp.gate_proj.weight".to_string(),
            vec![4, hidden],
        ),
        (
            "model.language_model.layers.0.mlp.up_proj.weight".to_string(),
            vec![4, hidden],
        ),
        (
            "model.language_model.layers.0.mlp.down_proj.weight".to_string(),
            vec![hidden, 4],
        ),
        (
            "model.language_model.layers.0.self_attn.q_proj.weight".to_string(),
            vec![16, hidden],
        ),
        (
            "model.language_model.layers.0.self_attn.k_proj.weight".to_string(),
            vec![hidden, hidden],
        ),
        (
            "model.language_model.layers.0.self_attn.v_proj.weight".to_string(),
            vec![hidden, hidden],
        ),
        (
            "model.language_model.layers.0.self_attn.o_proj.weight".to_string(),
            vec![hidden, hidden],
        ),
        (
            "model.language_model.layers.0.self_attn.q_norm.weight".to_string(),
            vec![hidden],
        ),
        (
            "model.language_model.layers.0.self_attn.k_norm.weight".to_string(),
            vec![hidden],
        ),
        (
            "model.visual.patch_embed.proj.weight".to_string(),
            vec![hidden, 3, 1, 2, 2],
        ),
        (
            "model.visual.patch_embed.proj.bias".to_string(),
            vec![hidden],
        ),
        (
            "model.visual.pos_embed.weight".to_string(),
            vec![16, hidden],
        ),
        (
            "model.visual.merger.linear_fc1.weight".to_string(),
            vec![32, 32],
        ),
        ("model.visual.merger.linear_fc1.bias".to_string(), vec![32]),
        (
            "model.visual.merger.linear_fc2.weight".to_string(),
            vec![hidden, 32],
        ),
        (
            "model.visual.merger.linear_fc2.bias".to_string(),
            vec![hidden],
        ),
        ("model.visual.merger.norm.weight".to_string(), vec![hidden]),
        ("model.visual.merger.norm.bias".to_string(), vec![hidden]),
    ];
    for (suffix, shape) in [
        ("attn.qkv.weight", vec![24, hidden]),
        ("attn.qkv.bias", vec![24]),
        ("attn.proj.weight", vec![hidden, hidden]),
        ("attn.proj.bias", vec![hidden]),
        ("mlp.linear_fc1.weight", vec![32, hidden]),
        ("mlp.linear_fc1.bias", vec![32]),
        ("mlp.linear_fc2.weight", vec![hidden, 32]),
        ("mlp.linear_fc2.bias", vec![hidden]),
        ("norm1.weight", vec![hidden]),
        ("norm1.bias", vec![hidden]),
        ("norm2.weight", vec![hidden]),
        ("norm2.bias", vec![hidden]),
    ] {
        shapes.push((format!("model.visual.blocks.0.{suffix}"), shape));
    }
    shapes
}

/// Write one deterministic checkpoint file, offsetting all payload values for replacement tests.
#[doc(hidden)]
pub fn write_tiny_vlm_weights(path: &Path, offset: f32) -> std::io::Result<()> {
    let shapes = tiny_vlm_checkpoint_shapes();
    let mut header_parts = Vec::with_capacity(shapes.len());
    let mut data = Vec::new();
    for (i, (name, shape)) in shapes.iter().enumerate() {
        let start = data.len();
        let numel: usize = shape.iter().product();
        for _ in 0..numel {
            data.extend_from_slice(&(offset + (i + 1) as f32 / 100.0).to_le_bytes());
        }
        let end = data.len();
        let shape = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header_parts.push(format!(
            r#""{name}":{{"dtype":"F32","shape":[{shape}],"data_offsets":[{start},{end}]}}"#
        ));
    }
    let header = format!("{{{}}}", header_parts.join(","));
    let mut bytes = Vec::with_capacity(8 + header.len() + data.len());
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&data);
    std::fs::write(path, bytes)
}

/// A 16-entry byte vocabulary for the tiny model.
#[doc(hidden)]
pub fn write_tiny_tokenizer_json(dir: &Path) -> std::io::Result<()> {
    let tokenizer = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "a": 0, "b": 1, "c": 2, "d": 3,
                    "e": 4, "f": 5, "g": 6, "h": 7,
                    "i": 8, "j": 9, "k": 10, "l": 11,
                    "m": 12, "n": 13, "o": 14, "p": 15
                },
                "merges": []
            }
        }"#;
    std::fs::write(dir.join("tokenizer.json"), tokenizer)
}

/// Write an indexed or direct checkpoint with a caller-selected decoder window.
#[doc(hidden)]
pub fn write_tiny_vlm_checkpoint(
    dir: &Path,
    indexed: bool,
    max_position_embeddings: usize,
) -> std::io::Result<()> {
    let config = format!(
        r#"{{
            "text_config": {{
                "hidden_size": 8,
                "num_hidden_layers": 1,
                "vocab_size": 16,
                "intermediate_size": 4,
                "rms_norm_eps": 0.000001,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 1.0,
                "rope_parameters": {{
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 1.0,
                    "mrope_section": [2, 1, 1],
                    "mrope_interleaved": true
                }},
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 4,
                "tie_word_embeddings": true,
                "full_attention_interval": 1,
                "layer_types": ["full_attention"],
                "layer_mask": [true],
                "eos_token_id": 15,
                "max_position_embeddings": {max_position_embeddings}
            }},
            "vision_config": {{
                "depth": 1,
                "hidden_size": 8,
                "num_heads": 2,
                "patch_size": 2,
                "spatial_merge_size": 2,
                "out_hidden_size": 8,
                "temporal_patch_size": 1,
                "num_position_embeddings": 16,
                "in_channels": 3,
                "deepstack_visual_indexes": []
            }},
            "image_token_id": 9,
            "vision_start_token_id": 10,
            "vision_end_token_id": 11,
            "tie_word_embeddings": true
        }}"#
    );
    std::fs::write(dir.join("config.json"), &config)?;
    write_tiny_tokenizer_json(dir)?;

    let shard_name = if indexed {
        "model-00001-of-00001.safetensors"
    } else {
        "model.safetensors"
    };
    write_tiny_vlm_weights(&dir.join(shard_name), 0.0)?;
    if indexed {
        let weight_map = tiny_vlm_checkpoint_shapes()
            .iter()
            .map(|(name, _)| format!(r#""{name}":"{shard_name}""#))
            .collect::<Vec<_>>()
            .join(",");
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            format!(r#"{{"weight_map":{{{weight_map}}}}}"#),
        )?;
    }
    Ok(())
}
