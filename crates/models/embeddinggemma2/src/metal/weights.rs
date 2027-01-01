//! The f32 weights of the text layers for the Metal state, read from the checkpoint.

use crate::checkpoint::{check_declared, detect_prefix};
use crate::config::EmbeddingGemma2Config;
use crate::storage::WeightStorage;
use lattice_inference_core::InferenceError;
use lattice_weights::f32_weights::TensorSource;

/// One layer's weights. The matrices sit in [`WeightStorage`], which the state's buffers wrap in
/// place; the norm vectors are plain `Vec`s.
pub(crate) struct LayerWeights {
    pub(crate) input_layernorm: Vec<f32>,
    pub(crate) post_attention_layernorm: Vec<f32>,
    pub(crate) pre_feedforward_layernorm: Vec<f32>,
    pub(crate) post_feedforward_layernorm: Vec<f32>,
    pub(crate) q_proj: WeightStorage,
    pub(crate) k_proj: WeightStorage,
    pub(crate) v_proj: WeightStorage,
    pub(crate) o_proj: WeightStorage,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) gate_proj: WeightStorage,
    pub(crate) up_proj: WeightStorage,
    pub(crate) down_proj: WeightStorage,
    pub(crate) per_layer_input_gate: WeightStorage,
    pub(crate) per_layer_projection: WeightStorage,
    pub(crate) post_per_layer_input_norm: Vec<f32>,
    pub(crate) layer_scalar: f32,
}

/// The text tower's weights without the token table, whose rows are gathered on the host.
pub(crate) struct Weights {
    pub(crate) per_layer_model_projection: WeightStorage,
    pub(crate) per_layer_projection_norm: Vec<f32>,
    pub(crate) layers: Vec<LayerWeights>,
    pub(crate) norm: Vec<f32>,
    pub(crate) embedding_projection: WeightStorage,
}

fn load_tensor<T: TensorSource + ?Sized>(
    source: &mut T,
    name: &str,
    expected: &[usize],
) -> Result<Vec<f32>, InferenceError> {
    check_declared(source, name, expected)?;
    let (data, shape) = source.get_f32_tensor_owned(name)?;
    if shape != expected {
        return Err(InferenceError::ShapeMismatch {
            name: name.to_string(),
            expected: expected.to_vec(),
            actual: shape,
        });
    }
    Ok(data)
}

pub(crate) fn load_weights<T: TensorSource + ?Sized>(
    source: &mut T,
    cfg: &EmbeddingGemma2Config,
) -> Result<Weights, InferenceError> {
    let p = detect_prefix(source, cfg)?;
    let hidden = cfg.hidden_size;
    let per_layer = cfg.hidden_size_per_layer_input;
    let heads = cfg.num_attention_heads;

    let per_layer_model_projection = load_tensor(
        source,
        &format!("{p}ple.per_layer_model_projection.weight"),
        &[cfg.num_hidden_layers * per_layer, hidden],
    )
    .and_then(WeightStorage::from_vec)?;
    let per_layer_projection_norm = load_tensor(
        source,
        &format!("{p}ple.per_layer_projection_norm.weight"),
        &[per_layer],
    )?;

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let shape = cfg.layer_shapes[l];
        let q_dim = heads * shape.head_dim;
        let kv_dim = shape.num_key_value_heads * shape.head_dim;
        let ff = cfg.intermediate_size;
        let lp = format!("{p}layers.{l}.");
        let mut get = |suffix: &str, expected: &[usize]| {
            load_tensor(source, &format!("{lp}{suffix}"), expected)
        };
        let layer_scalar = get("layer_scalar", &[1])?[0];
        layers.push(LayerWeights {
            input_layernorm: get("input_layernorm.weight", &[hidden])?,
            post_attention_layernorm: get("post_attention_layernorm.weight", &[hidden])?,
            pre_feedforward_layernorm: get("pre_feedforward_layernorm.weight", &[hidden])?,
            post_feedforward_layernorm: get("post_feedforward_layernorm.weight", &[hidden])?,
            q_proj: get("self_attn.q_proj.weight", &[q_dim, hidden])
                .and_then(WeightStorage::from_vec)?,
            k_proj: get("self_attn.k_proj.weight", &[kv_dim, hidden])
                .and_then(WeightStorage::from_vec)?,
            v_proj: get("self_attn.v_proj.weight", &[kv_dim, hidden])
                .and_then(WeightStorage::from_vec)?,
            o_proj: get("self_attn.o_proj.weight", &[hidden, q_dim])
                .and_then(WeightStorage::from_vec)?,
            q_norm: get("self_attn.q_norm.weight", &[shape.head_dim])?,
            k_norm: get("self_attn.k_norm.weight", &[shape.head_dim])?,
            gate_proj: get("mlp.gate_proj.weight", &[ff, hidden])
                .and_then(WeightStorage::from_vec)?,
            up_proj: get("mlp.up_proj.weight", &[ff, hidden]).and_then(WeightStorage::from_vec)?,
            down_proj: get("mlp.down_proj.weight", &[hidden, ff])
                .and_then(WeightStorage::from_vec)?,
            per_layer_input_gate: get(
                "ple_block.per_layer_input_gate.weight",
                &[per_layer, hidden],
            )
            .and_then(WeightStorage::from_vec)?,
            per_layer_projection: get(
                "ple_block.per_layer_projection.weight",
                &[hidden, per_layer],
            )
            .and_then(WeightStorage::from_vec)?,
            post_per_layer_input_norm: get(
                "ple_block.post_per_layer_input_norm.weight",
                &[hidden],
            )?,
            layer_scalar,
        });
    }

    let norm = load_tensor(source, &format!("{p}norm.weight"), &[hidden])?;
    let embedding_projection = load_tensor(
        source,
        &format!("{p}embedding_projection.weight"),
        &[cfg.embedding_dim, hidden],
    )
    .and_then(WeightStorage::from_vec)?;
    Ok(Weights {
        per_layer_model_projection,
        per_layer_projection_norm,
        layers,
        norm,
        embedding_projection,
    })
}
