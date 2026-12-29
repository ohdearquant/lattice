//! The BF16 tensor layout of the main conditional generation checkpoint.

use std::collections::BTreeMap;

use lattice_inference_core::InferenceError;

use crate::MuseGlimmerConfig;

/// The part of the checkpoint that consumes a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelPart {
    /// Decoder, token embeddings and output head.
    Text,
    /// Patch embedding, positions, vision layers and their norms.
    Vision,
    /// Two adapter matrices followed by the projection into text space.
    Projector,
}

/// One named BF16 array, in file axis order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    /// Full safetensors key.
    pub name: String,
    /// Dimensions from outermost to innermost.
    pub shape: Vec<usize>,
    /// Which part of the checkpoint owns this tensor.
    pub part: ModelPart,
}

impl TensorSpec {
    /// The safetensors dtype of every array in this checkpoint.
    pub const DTYPE: &'static str = "BF16";
}

/// Enumerate the tensors for both towers and the projector without loading weights.
pub fn expected_tensors(config: &MuseGlimmerConfig) -> Vec<TensorSpec> {
    use ModelPart::{Projector, Text, Vision};

    let t = &config.text;
    let v = &config.vision;
    let h = t.hidden_size;
    let q = t.head_dim * t.num_attention_heads;
    let kv = t.head_dim * t.num_key_value_heads;
    let mut out = Vec::new();
    let mut add = |part, name, shape: &[usize]| {
        out.push(TensorSpec {
            part,
            name,
            shape: shape.to_vec(),
        });
    };
    for name in ["model.language_model.embed_tokens.weight", "lm_head.weight"] {
        add(Text, name.into(), &[t.vocab_size, h]);
    }
    add(Text, "model.language_model.norm.weight".into(), &[h]);
    for i in 0..config.text_layers().len() {
        let p = format!("model.language_model.layers.{i}");
        for norm in [
            "input",
            "post_attention",
            "pre_feedforward",
            "post_feedforward",
        ] {
            add(Text, format!("{p}.{norm}_layernorm.weight"), &[h]);
        }
        for (name, rows, cols) in [
            ("self_attn.q_proj", q, h),
            ("self_attn.k_proj", kv, h),
            ("self_attn.v_proj", kv, h),
            ("self_attn.o_proj", h, q),
            ("self_attn.gate_proj", q, h),
            ("mlp.gate_proj", t.intermediate_size, h),
            ("mlp.up_proj", t.intermediate_size, h),
            ("mlp.down_proj", h, t.intermediate_size),
        ] {
            add(Text, format!("{p}.{name}.weight"), &[rows, cols]);
        }
    }
    let d = v.hidden_size;
    let tower = "model.vision_tower";
    add(
        Vision,
        format!("{tower}.patch_embedder.patch_embedding.weight"),
        &[d, config.patch_width],
    );
    add(
        Vision,
        format!("{tower}.patch_embedder.position_embedding_table.weight"),
        &[v.max_position_embeddings, d],
    );
    for suffix in ["weight", "bias"] {
        add(Vision, format!("{tower}.ln_pre.{suffix}"), &[d]);
        add(Vision, format!("{tower}.ln_post.{suffix}"), &[d]);
    }
    for i in 0..config.vision_layers().len() {
        let p = format!("{tower}.layers.{i}");
        for norm in ["norm1", "norm2"] {
            add(Vision, format!("{p}.{norm}.weight"), &[d]);
            add(Vision, format!("{p}.{norm}.bias"), &[d]);
        }
        for (name, rows, cols) in [
            ("attn.q_proj", d, d),
            ("attn.k_proj", d, d),
            ("attn.v_proj", d, d),
            ("attn.proj", d, d),
            ("mlp.fc1", v.intermediate_size, d),
            ("mlp.fc2", d, v.intermediate_size),
        ] {
            add(Vision, format!("{p}.{name}.weight"), &[rows, cols]);
            add(Vision, format!("{p}.{name}.bias"), &[rows]);
        }
    }
    let p = config.projector;
    add(
        Projector,
        "model.vision_adapter.fc1.weight".into(),
        &[p, config.merged],
    );
    add(Projector, "model.vision_adapter.fc2.weight".into(), &[p, p]);
    add(Projector, "model.vision_projection.weight".into(), &[h, p]);
    out
}

/// BF16 payload bytes, excluding headers, or `None` on overflow.
pub fn stored_bytes(specs: &[TensorSpec]) -> Option<u64> {
    specs.iter().try_fold(0u64, |total, s| {
        let bytes = s
            .shape
            .iter()
            .try_fold(2u64, |n, &d| n.checked_mul(d as u64))?;
        total.checked_add(bytes)
    })
}

/// Check the names from all shards against an inventory, independent of shard order.
///
/// # Errors
///
/// Reports the first unknown, repeated or missing tensor, including duplicates in the inventory.
pub fn check_tensor_names<'a>(
    specs: &[TensorSpec],
    names: impl IntoIterator<Item = &'a str>,
) -> Result<(), InferenceError> {
    let invalid = |why: &str, name: &str| {
        InferenceError::InvalidSafetensors(format!("Muse-Glimmer {why} tensor: {name:.160}"))
    };
    let mut seen = BTreeMap::new();
    for spec in specs {
        if seen.insert(spec.name.as_str(), false).is_some() {
            return Err(invalid("repeated expected", &spec.name));
        }
    }
    for name in names {
        let Some(found) = seen.get_mut(name) else {
            return Err(invalid("unknown", name));
        };
        if *found {
            return Err(invalid("repeated", name));
        }
        *found = true;
    }
    for (name, found) in seen {
        if !found {
            return Err(invalid("missing", name));
        }
    }
    Ok(())
}
