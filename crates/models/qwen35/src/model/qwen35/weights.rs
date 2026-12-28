//! Qwen3.5 full-attention, common, dense, attention, model, and MoE weight structs plus `ModelWeights::logits_weight`.
use crate::attention::gdn::{GatedDeltaNetWeights, GatedDeltaNetWeightsView};
use lattice_compute::forward::cpu::bf16_matmul::Bf16MatmulScratch;
use lattice_compute::forward::cpu::weight_matrix::{WeightMatrix, WeightView};
use lattice_inference_core::InferenceError;
use lattice_weights::__internal::MappedBf16;
use std::borrow::Cow;

/// One large weight matrix: elements this model owns, or BF16 values read in place from a
/// mapped checkpoint. Every read goes through [`Self::view`], so both run the same arithmetic.
#[derive(Debug, Clone)]
pub(crate) enum ModelMatrix {
    Owned(WeightMatrix),
    Mapped(MappedBf16),
}

impl ModelMatrix {
    #[inline]
    pub(crate) fn view(&self) -> WeightView<'_> {
        match self {
            Self::Owned(matrix) => matrix.view(),
            Self::Mapped(matrix) => WeightView::Bf16(matrix.bits()),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.view().len()
    }

    pub(crate) fn to_f32(&self) -> Cow<'_, [f32]> {
        self.view().to_f32()
    }

    pub(crate) fn copy_row_into(&self, row: usize, dst: &mut [f32]) {
        self.view().copy_row_into(row, dst);
    }

    #[inline]
    pub(crate) fn matmul_bt(
        &self,
        a: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        scratch: &mut Bf16MatmulScratch,
    ) {
        self.view().matmul_bt(a, c, m, k, n, scratch);
    }

    #[cfg(any(test, feature = "train-backward"))]
    pub(crate) fn as_f32(&self) -> Option<&[f32]> {
        self.view().as_f32()
    }

    /// The f32 values for writing; `None` for bf16 bits and for every mapped matrix.
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn as_f32_mut(&mut self) -> Option<&mut [f32]> {
        match self {
            Self::Owned(matrix) => matrix.as_f32_mut(),
            Self::Mapped(_) => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn owned_mut(&mut self) -> &mut WeightMatrix {
        match self {
            Self::Owned(matrix) => matrix,
            Self::Mapped(_) => panic!("the fixture owns its weights"),
        }
    }
}

#[cfg(test)]
impl PartialEq for ModelMatrix {
    fn eq(&self, other: &Self) -> bool {
        self.view() == other.view()
    }
}

impl From<WeightMatrix> for ModelMatrix {
    fn from(matrix: WeightMatrix) -> Self {
        Self::Owned(matrix)
    }
}

#[cfg(any(test, feature = "test-utils"))]
impl From<Vec<f32>> for ModelMatrix {
    fn from(values: Vec<f32>) -> Self {
        Self::Owned(values.into())
    }
}

/// Weights for a full-attention (GQA) layer.
/// Note: q_proj is [2*q_dim, hidden] because attn_output_gate=true —
/// it produces both Q and the output gate Z in a single projection.
pub(crate) struct FullAttentionLayerWeights {
    pub(crate) q_proj: ModelMatrix, // [2*q_dim, hidden] (Q + gate_z)
    pub(crate) k_proj: ModelMatrix, // [kv_dim, hidden]
    pub(crate) v_proj: ModelMatrix, // [kv_dim, hidden]
    pub(crate) o_proj: ModelMatrix, // [hidden, q_dim]
    pub(crate) q_norm: Vec<f32>,    // [head_dim]
    pub(crate) k_norm: Vec<f32>,    // [head_dim]
}

/// Weights common to all layers (norms + FFN).
pub(crate) struct CommonLayerWeights {
    pub(crate) input_layernorm: Vec<f32>,          // [hidden]
    pub(crate) post_attention_layernorm: Vec<f32>, // [hidden]
    pub(crate) ffn: FeedForwardWeights,
}

/// Per-layer FFN weights: either dense SwiGLU or MoE.
pub(crate) enum FeedForwardWeights {
    Dense(DenseFfnWeights),
    Moe(MoeLayerWeights),
}

/// Dense SwiGLU FFN weights (Qwen3.5 and non-MoE layers).
pub(crate) struct DenseFfnWeights {
    pub(crate) gate_proj: ModelMatrix, // [intermediate, hidden]
    pub(crate) up_proj: ModelMatrix,   // [intermediate, hidden]
    pub(crate) down_proj: ModelMatrix, // [hidden, intermediate]
}

/// A GatedDeltaNet layer whose three large projections are read in place from a mapped
/// checkpoint. The small tensors are owned, as in [`GatedDeltaNetWeights`].
pub(crate) struct MappedLinearWeights {
    pub(crate) in_proj_qkv: MappedBf16, // [qkv_dim, hidden]
    pub(crate) in_proj_z: MappedBf16,   // [output_dim, hidden]
    pub(crate) out_proj: MappedBf16,    // [hidden, output_dim]
    pub(crate) in_proj_b: Vec<f32>,     // [value_heads, hidden]
    pub(crate) in_proj_a: Vec<f32>,     // [value_heads, hidden]
    pub(crate) a_log: Vec<f32>,         // [value_heads]
    pub(crate) dt_bias: Vec<f32>,       // [value_heads]
    pub(crate) conv1d_weight: Vec<f32>, // [qkv_dim, kernel_size]
    pub(crate) norm_weight: Vec<f32>,   // [value_head_dim]
    pub(crate) hidden: usize,
    pub(crate) qkv_dim: usize,
    pub(crate) output_dim: usize,
    pub(crate) value_heads: usize,
    pub(crate) kernel_size: usize,
}

impl MappedLinearWeights {
    fn view(&self) -> GatedDeltaNetWeightsView<'_> {
        GatedDeltaNetWeightsView {
            in_proj_qkv: WeightView::Bf16(self.in_proj_qkv.bits()),
            in_proj_qkv_rows: self.qkv_dim,
            in_proj_qkv_cols: self.hidden,
            in_proj_z: WeightView::Bf16(self.in_proj_z.bits()),
            in_proj_z_rows: self.output_dim,
            in_proj_z_cols: self.hidden,
            in_proj_b: &self.in_proj_b,
            in_proj_b_rows: self.value_heads,
            in_proj_b_cols: self.hidden,
            in_proj_a: &self.in_proj_a,
            in_proj_a_rows: self.value_heads,
            in_proj_a_cols: self.hidden,
            a_log: &self.a_log,
            dt_bias: &self.dt_bias,
            conv1d_weight: &self.conv1d_weight,
            conv_dim: self.qkv_dim,
            kernel_size: self.kernel_size,
            norm_weight: &self.norm_weight,
            out_proj: WeightView::Bf16(self.out_proj.bits()),
            out_proj_rows: self.hidden,
            out_proj_cols: self.output_dim,
        }
    }
}

/// Per-layer weight storage.
pub(crate) enum AttentionWeights {
    Linear(GatedDeltaNetWeights),
    LinearMapped(MappedLinearWeights),
    Full(FullAttentionLayerWeights),
}

/// One layer's attention weights, borrowed for reading whatever stores them.
// It lives on the stack for one layer's step; boxing the linear view would allocate per layer.
#[allow(clippy::large_enum_variant)]
pub(crate) enum AttentionView<'a> {
    Linear(GatedDeltaNetWeightsView<'a>),
    Full(&'a FullAttentionLayerWeights),
}

impl AttentionWeights {
    pub(crate) fn view(&self) -> AttentionView<'_> {
        match self {
            Self::Linear(weights) => AttentionView::Linear(weights.view()),
            Self::LinearMapped(weights) => AttentionView::Linear(weights.view()),
            Self::Full(weights) => AttentionView::Full(weights),
        }
    }
}

/// **Unstable**: Qwen3.5-2B weight storage; layout tied to checkpoint format.
pub struct ModelWeights {
    pub(crate) embed_tokens: ModelMatrix,    // [vocab_size, hidden]
    pub(crate) lm_head: Option<ModelMatrix>, // [vocab_size, hidden] when tie_word_embeddings=false
    pub(crate) final_norm: Vec<f32>,         // [hidden]
    pub(crate) layers: Vec<(AttentionWeights, CommonLayerWeights)>,
}

impl ModelWeights {
    /// Returns the output projection weights; falls back to embed_tokens when tied.
    pub(crate) fn logits_weight(&self) -> &ModelMatrix {
        self.lm_head.as_ref().unwrap_or(&self.embed_tokens)
    }
}

// -----------------------------------------------------------------------
// MoE types (Qwen3.6-35B-A3B: 256 routed experts, top-8, 1 shared expert)
// -----------------------------------------------------------------------

/// Top-k router for Mixture-of-Experts layers.
#[derive(Debug)]
pub(crate) struct MoeRouter {
    pub(crate) gate: Vec<f32>, // [num_experts, hidden_size], bias-free
    pub(crate) num_experts: usize,
    pub(crate) num_experts_per_tok: usize,
    pub(crate) hidden_size: usize,
}

impl MoeRouter {
    pub(crate) fn new(
        gate: Vec<f32>,
        num_experts: usize,
        num_experts_per_tok: usize,
        hidden_size: usize,
    ) -> Result<Self, InferenceError> {
        let expected = num_experts
            .checked_mul(hidden_size)
            .ok_or_else(|| InferenceError::Inference("MoE router shape overflow".into()))?;
        if gate.len() != expected {
            return Err(InferenceError::ShapeMismatch {
                name: "mlp.gate.weight".to_string(),
                expected: vec![num_experts, hidden_size],
                actual: vec![gate.len()],
            });
        }
        if num_experts_per_tok == 0 || num_experts_per_tok > num_experts {
            return Err(InferenceError::UnsupportedModel(format!(
                "invalid MoE top_k={num_experts_per_tok} for num_experts={num_experts}"
            )));
        }
        Ok(Self {
            gate,
            num_experts,
            num_experts_per_tok,
            hidden_size,
        })
    }
}

/// Routed (sparse) expert weight storage for MoE layers.
#[derive(Debug)]
pub(crate) struct RoutedExperts {
    pub(crate) gate_up_proj: Vec<f32>, // [num_experts, 2 * intermediate_size, hidden_size]
    pub(crate) down_proj: Vec<f32>,    // [num_experts, hidden_size, intermediate_size]
    pub(crate) num_experts: usize,
    pub(crate) hidden_size: usize,
    pub(crate) intermediate_size: usize,
}

impl RoutedExperts {
    pub(crate) fn new(
        gate_up_proj: Vec<f32>,
        down_proj: Vec<f32>,
        num_experts: usize,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Result<Self, InferenceError> {
        let expected_gate_up = num_experts
            .checked_mul(2 * intermediate_size)
            .and_then(|x| x.checked_mul(hidden_size))
            .ok_or_else(|| {
                InferenceError::Inference("RoutedExperts gate_up_proj shape overflow".into())
            })?;
        let expected_down = num_experts
            .checked_mul(hidden_size)
            .and_then(|x| x.checked_mul(intermediate_size))
            .ok_or_else(|| {
                InferenceError::Inference("RoutedExperts down_proj shape overflow".into())
            })?;
        if gate_up_proj.len() != expected_gate_up {
            return Err(InferenceError::ShapeMismatch {
                name: "mlp.experts.gate_up_proj".to_string(),
                expected: vec![num_experts, 2 * intermediate_size, hidden_size],
                actual: vec![gate_up_proj.len()],
            });
        }
        if down_proj.len() != expected_down {
            return Err(InferenceError::ShapeMismatch {
                name: "mlp.experts.down_proj".to_string(),
                expected: vec![num_experts, hidden_size, intermediate_size],
                actual: vec![down_proj.len()],
            });
        }
        Ok(Self {
            gate_up_proj,
            down_proj,
            num_experts,
            hidden_size,
            intermediate_size,
        })
    }
}

/// Shared (always-active) expert weights for Qwen3.6 MoE layers.
#[derive(Debug)]
pub(crate) struct SharedExpert {
    pub(crate) gate_proj: Vec<f32>, // [intermediate_size, hidden_size]
    pub(crate) up_proj: Vec<f32>,   // [intermediate_size, hidden_size]
    pub(crate) down_proj: Vec<f32>, // [hidden_size, intermediate_size]
    pub(crate) shared_expert_gate: Vec<f32>, // [1, hidden_size] (scalar gate)
    pub(crate) hidden_size: usize,
    pub(crate) intermediate_size: usize,
}

impl SharedExpert {
    pub(crate) fn new(
        gate_proj: Vec<f32>,
        up_proj: Vec<f32>,
        down_proj: Vec<f32>,
        shared_expert_gate: Vec<f32>,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Result<Self, InferenceError> {
        let up_shape = intermediate_size
            .checked_mul(hidden_size)
            .ok_or_else(|| InferenceError::Inference("shared expert shape overflow".into()))?;
        let down_shape = hidden_size
            .checked_mul(intermediate_size)
            .ok_or_else(|| InferenceError::Inference("shared expert down shape overflow".into()))?;
        if gate_proj.len() != up_shape {
            return Err(InferenceError::ShapeMismatch {
                name: "mlp.shared_expert.gate_proj.weight".to_string(),
                expected: vec![intermediate_size, hidden_size],
                actual: vec![gate_proj.len()],
            });
        }
        if up_proj.len() != up_shape {
            return Err(InferenceError::ShapeMismatch {
                name: "mlp.shared_expert.up_proj.weight".to_string(),
                expected: vec![intermediate_size, hidden_size],
                actual: vec![up_proj.len()],
            });
        }
        if down_proj.len() != down_shape {
            return Err(InferenceError::ShapeMismatch {
                name: "mlp.shared_expert.down_proj.weight".to_string(),
                expected: vec![hidden_size, intermediate_size],
                actual: vec![down_proj.len()],
            });
        }
        if shared_expert_gate.len() != hidden_size {
            return Err(InferenceError::ShapeMismatch {
                name: "mlp.shared_expert_gate.weight".to_string(),
                expected: vec![1, hidden_size],
                actual: vec![shared_expert_gate.len()],
            });
        }
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            shared_expert_gate,
            hidden_size,
            intermediate_size,
        })
    }
}

/// All MoE FFN weights for one layer.
pub(crate) struct MoeLayerWeights {
    pub(crate) router: MoeRouter,
    pub(crate) experts: RoutedExperts,
    pub(crate) shared_expert: SharedExpert,
}
