//! A randomly initialised checkpoint at the shape of the first pre-trained model: 10 full
//! attention layers, width 256, head size 64, an 8,192-entry tied vocabulary and a
//! 1,024-token context. It loads through the safetensors path and decodes on the CPU.

use std::path::Path;

const HIDDEN: usize = 256;
const LAYERS: usize = 10;
const VOCAB: usize = 8192;
const INTERMEDIATE: usize = 704;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
pub(crate) const HEAD_DIM: usize = 64;
const CONTEXT: usize = 1024;
const PARAMETERS: usize = 10_131_968;
const NEW_TOKENS: usize = 6;

fn first_model_shapes() -> Vec<(String, Vec<usize>)> {
    let q_dim = HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    let mut shapes = vec![
        (
            "model.language_model.embed_tokens.weight".to_string(),
            vec![VOCAB, HIDDEN],
        ),
        ("model.language_model.norm.weight".to_string(), vec![HIDDEN]),
    ];
    for layer in 0..LAYERS {
        for (suffix, shape) in [
            ("input_layernorm.weight", vec![HIDDEN]),
            ("post_attention_layernorm.weight", vec![HIDDEN]),
            ("mlp.gate_proj.weight", vec![INTERMEDIATE, HIDDEN]),
            ("mlp.up_proj.weight", vec![INTERMEDIATE, HIDDEN]),
            ("mlp.down_proj.weight", vec![HIDDEN, INTERMEDIATE]),
            ("self_attn.q_proj.weight", vec![2 * q_dim, HIDDEN]),
            ("self_attn.k_proj.weight", vec![kv_dim, HIDDEN]),
            ("self_attn.v_proj.weight", vec![kv_dim, HIDDEN]),
            ("self_attn.o_proj.weight", vec![HIDDEN, q_dim]),
            ("self_attn.q_norm.weight", vec![HEAD_DIM]),
            ("self_attn.k_norm.weight", vec![HEAD_DIM]),
        ] {
            shapes.push((
                format!("model.language_model.layers.{layer}.{suffix}"),
                shape,
            ));
        }
    }
    shapes
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Writes config, vocabulary and F32 weights; returns the number of parameters written.
pub(crate) fn write_first_model_checkpoint(dir: &Path) -> std::io::Result<usize> {
    write_first_model_checkpoint_with(dir, &|_| {})
}

/// As [`write_first_model_checkpoint`], with `round` applied to every matrix (not to the
/// norm scales) before it is written, so a test can hand the CPU forward the weight values a
/// quantized backend computes with.
pub(crate) fn write_first_model_checkpoint_with(
    dir: &Path,
    round: &dyn Fn(&mut [f32]),
) -> std::io::Result<usize> {
    let layer_types = ["\"full_attention\""; LAYERS].join(",");
    let layer_mask = ["true"; LAYERS].join(",");
    let config = format!(
        r#"{{
            "text_config": {{
                "hidden_size": {HIDDEN},
                "num_hidden_layers": {LAYERS},
                "vocab_size": {VOCAB},
                "intermediate_size": {INTERMEDIATE},
                "rms_norm_eps": 0.000001,
                "num_attention_heads": {HEADS},
                "num_key_value_heads": {KV_HEADS},
                "head_dim": {HEAD_DIM},
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "rope_parameters": {{
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [3, 3, 2],
                    "mrope_interleaved": true
                }},
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 4,
                "tie_word_embeddings": true,
                "full_attention_interval": 1,
                "layer_types": [{layer_types}],
                "layer_mask": [{layer_mask}],
                "eos_token_id": 0,
                "max_position_embeddings": {CONTEXT}
            }},
            "tie_word_embeddings": true
        }}"#
    );
    std::fs::write(dir.join("config.json"), config)?;

    let vocab = (0..VOCAB)
        .map(|id| format!(r#""t{id}": {id}"#))
        .collect::<Vec<_>>()
        .join(",");
    std::fs::write(
        dir.join("tokenizer.json"),
        format!(r#"{{"model": {{"type": "BPE", "vocab": {{{vocab}}}, "merges": []}}}}"#),
    )?;

    let shapes = first_model_shapes();
    let mut header_parts = Vec::with_capacity(shapes.len());
    let mut data = Vec::with_capacity(PARAMETERS * 4);
    let mut rng = 0x5EED_u64;
    // Uniform on [-a, a) with standard deviation 0.02.
    let half_width = 0.02f32 * 3f32.sqrt();
    let mut parameters = 0;
    for (name, shape) in &shapes {
        let numel: usize = shape.iter().product();
        parameters += numel;
        let start = data.len();
        let is_norm = name.ends_with("norm.weight");
        let mut values: Vec<f32> = (0..numel)
            .map(|_| {
                if is_norm {
                    1.0f32
                } else {
                    let unit = (splitmix64(&mut rng) >> 40) as f32 / (1u64 << 24) as f32;
                    (2.0 * unit - 1.0) * half_width
                }
            })
            .collect();
        if !is_norm {
            round(&mut values);
        }
        for value in values {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let end = data.len();
        let dims = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header_parts.push(format!(
            r#""{name}":{{"dtype":"F32","shape":[{dims}],"data_offsets":[{start},{end}]}}"#
        ));
    }
    let header = format!("{{{}}}", header_parts.join(","));
    let mut bytes = Vec::with_capacity(8 + header.len() + data.len());
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), bytes)?;
    Ok(parameters)
}

#[test]
fn first_model_shape_loads_and_decodes_on_cpu() {
    let dir = tempfile::tempdir().expect("tempdir");
    let parameters = write_first_model_checkpoint(dir.path()).expect("write checkpoint");
    assert_eq!(parameters, PARAMETERS);

    let mut model =
        super::Qwen35Model::from_safetensors(dir.path()).expect("the first-model checkpoint loads");
    assert_eq!(model.config().num_hidden_layers, LAYERS);
    assert_eq!(model.config().num_active_linear_attention_layers(), 0);
    assert_eq!(model.max_context(), CONTEXT);
    model.set_eos_token_id(u32::MAX);

    let prompt: Vec<u32> = vec![17, 4093, 256, 8191, 1024];
    let mut greedy = lattice_arch::generation::GenerateConfig::default();
    greedy.max_new_tokens = NEW_TOKENS;
    greedy.temperature = 0.0;
    greedy.top_k = 1;
    greedy.top_p = 1.0;
    greedy.repetition_penalty = 1.0;
    greedy.seed = Some(0);
    greedy.stop_token_ids = vec![];
    greedy.enable_thinking = false;
    let (cpu, _) = model
        .generate_ids_via_driver(prompt, &greedy)
        .expect("CPU greedy decode");
    assert_eq!(cpu.token_ids.len(), NEW_TOKENS);
    assert!(cpu.token_ids.iter().all(|&id| (id as usize) < VOCAB));
}
