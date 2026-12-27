//! LoRA projection paths in the Qwen4 text decoder.

use lattice_lora::{
    GDN_LORA_MODULES_SERVABLE, LoraLayout, LoraProjectionShape, LoraTargetGeometry,
};

use crate::{MixerKind, Qwen4TextConfig};

impl Qwen4TextConfig {
    /// Layout for reading and writing text adapters with `lattice-lora`'s
    /// `safetensors` feature. This describes the checkpoint, not which
    /// projections a running decoder can modify.
    pub fn lora_layout(&self) -> LoraLayout<'_> {
        LoraLayout {
            layers: "model.language_model.layers",
            targets: self,
        }
    }
}

impl LoraTargetGeometry for Qwen4TextConfig {
    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn projection_shape(
        &self,
        layer_idx: usize,
        module: &str,
    ) -> Result<LoraProjectionShape, String> {
        use MixerKind::{LinearAttention, SparseAttention};

        let Some(&mixer) = self.layers.get(layer_idx) else {
            return Err(format!("Qwen4 layer {layer_idx} is out of range"));
        };
        let (s, l) = (&self.sparse_attention, &self.linear_attention);
        let hidden = self.hidden_size;
        let shared = self.moe.shared_width;
        let invalid = || format!("invalid width for Qwen4 layer {layer_idx} module '{module}'");
        let queries = || s.num_heads.checked_mul(s.head_dim);
        let values = || l.num_value_heads.checked_mul(l.value_head_dim);
        let [qkv, z, out] = GDN_LORA_MODULES_SERVABLE;
        let linear = module.strip_prefix("linear_attn.");
        let (d_in, d_out) = match (mixer, module) {
            // The query projection includes a gate. The output projection consumes only heads.
            (SparseAttention, "self_attn.q_proj") => (
                hidden,
                queries()
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(invalid)?,
            ),
            (SparseAttention, "self_attn.k_proj" | "self_attn.v_proj") => (
                hidden,
                s.num_kv_heads.checked_mul(s.head_dim).ok_or_else(invalid)?,
            ),
            (SparseAttention, "self_attn.o_proj") => (queries().ok_or_else(invalid)?, hidden),
            (LinearAttention, _) if linear == Some(qkv) => {
                let width = l
                    .num_key_heads
                    .checked_mul(l.key_head_dim)
                    .and_then(|k| k.checked_mul(2))
                    .and_then(|qk| qk.checked_add(values()?))
                    .ok_or_else(invalid)?;
                (hidden, width)
            }
            (LinearAttention, _) if linear == Some(z) => (hidden, values().ok_or_else(invalid)?),
            (LinearAttention, _) if linear == Some(out) => (values().ok_or_else(invalid)?, hidden),
            (_, "mlp.shared_expert.gate_proj" | "mlp.shared_expert.up_proj") => (hidden, shared),
            (_, "mlp.shared_expert.down_proj") => (shared, hidden),
            _ => {
                return Err(format!(
                    "unsupported Qwen4 LoRA path '{module}' on layer {layer_idx}"
                ));
            }
        };
        if d_in == 0 || d_out == 0 {
            return Err(invalid());
        }
        Ok(LoraProjectionShape { d_in, d_out })
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::small_projections;
