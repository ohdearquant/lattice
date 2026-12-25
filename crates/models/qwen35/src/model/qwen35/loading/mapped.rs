//! A dense load whose large matrices are read in place, and the check that admits its result.
use super::super::weights::{
    AttentionWeights, CommonLayerWeights, DenseFfnWeights, FeedForwardWeights,
    FullAttentionLayerWeights, MappedLinearWeights, ModelMatrix, ModelWeights,
};
use super::{RecordingSource, WeightLoadReport, load_recorded};
use lattice_arch::qwen35_config::ValidatedQwen35Config;
use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
use lattice_inference_core::InferenceError;
use lattice_weights::__internal::{MappedBf16, safetensors_mapped_bf16};
use lattice_weights::SafetensorsFile;

/// What a mapped load reads in place and what it holds in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MappedBacking {
    pub(super) mappings: usize,
    pub(super) ranges: usize,
    pub(super) mapped_bytes: usize,
    pub(super) owned_bytes: usize,
}

impl std::fmt::Display for MappedBacking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} matrices read in place ({} bytes, distinct mappings: {}), {} bytes in memory",
            self.ranges, self.mapped_bytes, self.mappings, self.owned_bytes
        )
    }
}

/// Load a dense checkpoint with every large matrix read in place from `file`'s mapping.
///
/// `file` must be mapped from a private copy; the first matrix of any other file is refused.
/// The small tensors are held as f32, as in both owned stores. There is no fallback: a matrix
/// that cannot be read in place fails the load, and the finished weights are walked again by
/// [`mapped_backing`], which refuses one that ended up in memory by any other route.
pub(in crate::model::qwen35) fn load_mapped_weights(
    file: &mut SafetensorsFile,
    validated_cfg: &ValidatedQwen35Config,
) -> Result<(ModelWeights, WeightLoadReport), InferenceError> {
    let source = RecordingSource {
        inner: file,
        map: Some(safetensors_mapped_bf16),
        report: WeightLoadReport::new(CpuWeightStore::Bf16),
    };
    let (weights, mut report) = load_recorded(source, validated_cfg)?;
    report.mapped = Some(mapped_backing(&weights)?);
    Ok((weights, report))
}

/// Counts what `weights` reads in place, or refuses them.
///
/// # Errors
///
/// [`InferenceError::Inference`] when a large matrix is held in memory or when two matrices
/// read any of the same bytes.
pub(super) fn mapped_backing(weights: &ModelWeights) -> Result<MappedBacking, InferenceError> {
    // Every field is named, so a new one does not compile until it is counted here.
    let ModelWeights {
        embed_tokens,
        lm_head,
        final_norm,
        layers,
    } = weights;
    let mut found = Inventory::default();
    found.matrix("embed_tokens".to_owned(), embed_tokens)?;
    if let Some(head) = lm_head {
        found.matrix("lm_head".to_owned(), head)?;
    }
    found.small(final_norm);
    for (layer, (attention, common)) in layers.iter().enumerate() {
        let named = |tensor: &str| format!("layers.{layer}.{tensor}");
        let CommonLayerWeights {
            input_layernorm,
            post_attention_layernorm,
            ffn,
        } = common;
        found.small(input_layernorm);
        found.small(post_attention_layernorm);
        let FeedForwardWeights::Dense(dense) = ffn else {
            return Err(held_in_memory(&named("mlp")));
        };
        let DenseFfnWeights {
            gate_proj,
            up_proj,
            down_proj,
        } = dense;
        found.matrix(named("mlp.gate_proj"), gate_proj)?;
        found.matrix(named("mlp.up_proj"), up_proj)?;
        found.matrix(named("mlp.down_proj"), down_proj)?;
        match attention {
            AttentionWeights::Linear(_) => return Err(held_in_memory(&named("linear_attn"))),
            AttentionWeights::LinearMapped(MappedLinearWeights {
                in_proj_qkv,
                in_proj_z,
                out_proj,
                in_proj_b,
                in_proj_a,
                a_log,
                dt_bias,
                conv1d_weight,
                norm_weight,
                hidden: _,
                qkv_dim: _,
                output_dim: _,
                value_heads: _,
                kernel_size: _,
            }) => {
                found.mapped(named("linear_attn.in_proj_qkv"), in_proj_qkv);
                found.mapped(named("linear_attn.in_proj_z"), in_proj_z);
                found.mapped(named("linear_attn.out_proj"), out_proj);
                for values in [
                    in_proj_b,
                    in_proj_a,
                    a_log,
                    dt_bias,
                    conv1d_weight,
                    norm_weight,
                ] {
                    found.small(values);
                }
            }
            AttentionWeights::Full(FullAttentionLayerWeights {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
            }) => {
                found.matrix(named("self_attn.q_proj"), q_proj)?;
                found.matrix(named("self_attn.k_proj"), k_proj)?;
                found.matrix(named("self_attn.v_proj"), v_proj)?;
                found.matrix(named("self_attn.o_proj"), o_proj)?;
                found.small(q_norm);
                found.small(k_norm);
            }
        }
    }
    found.finish()
}

fn held_in_memory(name: &str) -> InferenceError {
    InferenceError::Inference(format!(
        "{name} is held in memory, but this load reads every large matrix in place"
    ))
}

#[derive(Default)]
struct Inventory<'a> {
    matrices: Vec<(String, &'a MappedBf16)>,
    owned_bytes: usize,
}

impl<'a> Inventory<'a> {
    fn small(&mut self, values: &[f32]) {
        self.owned_bytes += size_of_val(values);
    }

    fn mapped(&mut self, name: String, matrix: &'a MappedBf16) {
        self.matrices.push((name, matrix));
    }

    fn matrix(&mut self, name: String, matrix: &'a ModelMatrix) -> Result<(), InferenceError> {
        let ModelMatrix::Mapped(matrix) = matrix else {
            return Err(held_in_memory(&name));
        };
        self.mapped(name, matrix);
        Ok(())
    }

    fn finish(mut self) -> Result<MappedBacking, InferenceError> {
        self.matrices
            .sort_by_key(|(_, matrix)| matrix.bits().as_ptr());
        for pair in self.matrices.windows(2) {
            let [(first, a), (second, b)] = pair else {
                continue;
            };
            if a.bits().as_ptr_range().end > b.bits().as_ptr() {
                return Err(InferenceError::Inference(format!(
                    "{first} and {second} read the same bytes of the checkpoint"
                )));
            }
        }
        let mut mappings: Vec<&MappedBf16> = Vec::new();
        for (_, matrix) in &self.matrices {
            if !mappings.iter().any(|seen| seen.shares_mapping(matrix)) {
                mappings.push(matrix);
            }
        }
        Ok(MappedBacking {
            mappings: mappings.len(),
            ranges: self.matrices.len(),
            mapped_bytes: self
                .matrices
                .iter()
                .map(|(_, matrix)| size_of_val(matrix.bits()))
                .sum(),
            owned_bytes: self.owned_bytes,
        })
    }
}
