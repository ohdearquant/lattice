//! Nemotron-H names and storage in a sharded safetensors checkpoint.

use std::collections::BTreeMap;

use lattice_inference_core::InferenceError;

use crate::{LayerKind, NemotronHConfig};

/// Element type in the published checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoredElement {
    /// Model parameters.
    Bf16,
    /// Expert selection correction buffers.
    F32,
}

/// One named array, in file axis order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    /// Full safetensors key.
    pub name: String,
    /// Dimensions from outermost to innermost.
    pub shape: Vec<usize>,
    /// On-disk precision.
    pub element: StoredElement,
}

/// Enumerate all stored parameters and buffers for a validated configuration.
pub fn expected_tensors(config: &NemotronHConfig) -> Vec<TensorSpec> {
    use StoredElement::{Bf16, F32};

    let c = &config.raw;
    let h = config.hidden_size();
    let mut out = Vec::new();
    let mut add = |name, shape: &[usize], element| {
        out.push(TensorSpec {
            name,
            shape: shape.to_vec(),
            element,
        });
    };
    for name in ["backbone.embeddings.weight", "lm_head.weight"] {
        add(name.into(), &[config.vocab_size(), h], Bf16);
    }
    add("backbone.norm_f.weight".into(), &[h], Bf16);
    for (i, kind) in config.layers().iter().enumerate() {
        add(format!("backbone.layers.{i}.norm.weight"), &[h], Bf16);
        let p = format!("backbone.layers.{i}.mixer");
        match kind {
            LayerKind::Mamba => {
                let width = config.mamba_width();
                let conv = width + 2 * c.n_groups * c.ssm_state_size;
                let projected = width + conv + c.mamba_num_heads;
                add(format!("{p}.in_proj.weight"), &[projected, h], Bf16);
                add(
                    format!("{p}.conv1d.weight"),
                    &[conv, 1, c.conv_kernel],
                    Bf16,
                );
                add(format!("{p}.conv1d.bias"), &[conv], Bf16);
                for name in ["A_log", "D", "dt_bias"] {
                    add(format!("{p}.{name}"), &[c.mamba_num_heads], Bf16);
                }
                add(format!("{p}.norm.weight"), &[width], Bf16);
                add(format!("{p}.out_proj.weight"), &[h, width], Bf16);
            }
            LayerKind::Attention => {
                let q = c.num_attention_heads * c.head_dim;
                let kv = c.num_key_value_heads * c.head_dim;
                add(format!("{p}.q_proj.weight"), &[q, h], Bf16);
                add(format!("{p}.k_proj.weight"), &[kv, h], Bf16);
                add(format!("{p}.v_proj.weight"), &[kv, h], Bf16);
                add(format!("{p}.o_proj.weight"), &[h, q], Bf16);
            }
            LayerKind::Moe => {
                let n = c.n_routed_experts;
                add(format!("{p}.gate.weight"), &[n, h], Bf16);
                add(format!("{p}.gate.e_score_correction_bias"), &[n], F32);
                let mut expert = |prefix: String, width| {
                    add(format!("{prefix}.up_proj.weight"), &[width, h], Bf16);
                    add(format!("{prefix}.down_proj.weight"), &[h, width], Bf16);
                };
                expert(
                    format!("{p}.shared_experts"),
                    c.moe_shared_expert_intermediate_size,
                );
                for j in 0..n {
                    expert(format!("{p}.experts.{j}"), c.moe_intermediate_size);
                }
            }
        }
    }
    out
}

/// Total tensor payload, excluding file headers. Returns `None` on overflow.
pub fn stored_bytes(specs: &[TensorSpec]) -> Option<u64> {
    specs.iter().try_fold(0u64, |total, spec| {
        let width = match spec.element {
            StoredElement::Bf16 => 2u64,
            StoredElement::F32 => 4,
        };
        let size = spec
            .shape
            .iter()
            .try_fold(width, |n, &dim| n.checked_mul(dim as u64))?;
        total.checked_add(size)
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
        InferenceError::InvalidSafetensors(format!("Nemotron-H {why} tensor: {name:.160}"))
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
