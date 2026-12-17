//! The bf16 CPU weight store for Qwen3 checkpoints (ADR-107, Amendment 1).
//!
//! Under [`CpuWeightStore::Bf16`] each of a layer's four multiplied matrices (fused Q/K/V,
//! output, fused gate/up, down) is held as its BF16 bits when the checkpoint stores every part
//! of it as BF16, and is widened per product by [`WeightMatrix::matmul_bt`]. Any other dtype,
//! and every norm, is read as f32. The token table keeps the handling of the f32 store.

use super::{check_shape, read_norm};
use lattice_compute::forward::cpu::weight_matrix::{CpuWeightStore, WeightMatrix};
use lattice_inference_core::InferenceError;
use lattice_weights::{EmbeddingTable, QwenWeights, Tensor1D, Tensor2D, TensorSource};
use std::collections::BTreeMap;

const EMBED: &str = "embed_tokens.weight";
const FINAL_NORM: &str = "norm.weight";

/// Tensors below each `layers.<i>` prefix, in the order the loaders read them.
const LAYER_TENSORS: [&str; 11] = [
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "input_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "post_attention_layernorm.weight",
];

/// **Unstable**: how a CPU load held the tensors it read, counted by each tensor's
/// header-declared dtype.
///
/// [`Display`](std::fmt::Display) renders one line, so a checkpoint that stores no matrix as
/// BF16 says so when the bf16 store was asked for instead of silently staying f32.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CpuWeightLoadReport {
    store: CpuWeightStore,
    counts: BTreeMap<(String, CpuWeightStore), usize>,
}

impl CpuWeightLoadReport {
    fn new(store: CpuWeightStore) -> Self {
        Self {
            store,
            counts: BTreeMap::new(),
        }
    }

    fn record(&mut self, dtype: Option<String>, held: CpuWeightStore) {
        let dtype = dtype.unwrap_or_else(|| "unknown".to_string());
        *self.counts.entry((dtype, held)).or_insert(0) += 1;
    }

    /// **Unstable**: the store the load was asked for.
    pub fn store(&self) -> CpuWeightStore {
        self.store
    }

    /// **Unstable**: tensors declared as `dtype` that are held in `held`. A tensor whose
    /// source could not report a dtype is counted under `unknown`.
    pub fn count(&self, dtype: &str, held: CpuWeightStore) -> usize {
        self.counts
            .get(&(dtype.to_string(), held))
            .copied()
            .unwrap_or(0)
    }

    /// **Unstable**: tensors held in `held`, whatever their declared dtype.
    pub fn held_as(&self, held: CpuWeightStore) -> usize {
        self.counts
            .iter()
            .filter(|((_, store), _)| *store == held)
            .map(|(_, count)| count)
            .sum()
    }
}

impl std::fmt::Display for CpuWeightLoadReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cpu weight store {}:", self.store)?;
        if self.counts.is_empty() {
            f.write_str(" no tensors read")?;
        }
        for (index, ((dtype, held), count)) in self.counts.iter().enumerate() {
            let separator = if index == 0 { " " } else { ", " };
            write!(f, "{separator}{count} {dtype} held as {held}")?;
        }
        if self.store == CpuWeightStore::Bf16 && self.held_as(CpuWeightStore::Bf16) == 0 {
            f.write_str("; the checkpoint stores no matrix as BF16, so every matrix stays f32")?;
        }
        Ok(())
    }
}

/// The report of a load in the f32 store, read from the tensor headers after the load. Every
/// tensor is held as f32 except a token table the loader kept as its BF16 bits.
pub(crate) fn f32_store_report<S: TensorSource + ?Sized>(
    source: &mut S,
    num_layers: usize,
    embed_held_as_bits: bool,
) -> Result<CpuWeightLoadReport, InferenceError> {
    let mut report = CpuWeightLoadReport::new(CpuWeightStore::F32);
    let embed_held = if embed_held_as_bits {
        CpuWeightStore::Bf16
    } else {
        CpuWeightStore::F32
    };
    report.record(source.tensor_dtype(EMBED)?, embed_held);
    report.record(source.tensor_dtype(FINAL_NORM)?, CpuWeightStore::F32);
    for i in 0..num_layers {
        for tensor in LAYER_TENSORS {
            let dtype = source.tensor_dtype(&format!("layers.{i}.{tensor}"))?;
            report.record(dtype, CpuWeightStore::F32);
        }
    }
    Ok(report)
}

/// The four matrices of one layer that the CPU forward multiplies.
pub(crate) struct CpuProjections {
    pub(crate) qkv: WeightMatrix,
    pub(crate) o: WeightMatrix,
    pub(crate) gate_up: WeightMatrix,
    pub(crate) down: WeightMatrix,
}

/// A checkpoint read for [`CpuWeightStore::Bf16`].
pub(crate) struct Bf16StoreWeights {
    embed_tokens: Vec<f32>,
    embed_bf16: Vec<u16>,
    embed_vocab: usize,
    hidden_size: usize,
    norm_weight: Vec<f32>,
    pub(crate) q_norm: Vec<Vec<f32>>,
    pub(crate) k_norm: Vec<Vec<f32>>,
    pub(crate) input_ln: Vec<Vec<f32>>,
    pub(crate) post_ln: Vec<Vec<f32>>,
    pub(crate) projections: Vec<CpuProjections>,
}

impl Bf16StoreWeights {
    /// The token table and the final norm. `layers` is empty: the layer weights are read
    /// through [`Self::projections`] and the per-layer norm fields.
    pub(crate) fn assemble_globals(&self) -> QwenWeights<'_> {
        let embed_tokens = if self.embed_bf16.is_empty() {
            Tensor2D {
                data: &self.embed_tokens,
                rows: self.embed_vocab,
                cols: self.hidden_size,
            }
            .into()
        } else {
            EmbeddingTable::Bf16 {
                bits: &self.embed_bf16,
                rows: self.embed_vocab,
                cols: self.hidden_size,
            }
        };
        QwenWeights {
            embed_tokens,
            norm_weight: Tensor1D {
                data: &self.norm_weight,
                len: self.hidden_size,
            },
            layers: Vec::new(),
        }
    }

    /// Bytes the four multiplied matrices of every layer occupy.
    pub(crate) fn projection_bytes(&self) -> usize {
        self.projections
            .iter()
            .map(|p| {
                p.qkv.held_bytes() + p.o.held_bytes() + p.gate_up.held_bytes() + p.down.held_bytes()
            })
            .sum()
    }
}

/// Reads a Qwen3 checkpoint for [`CpuWeightStore::Bf16`], checking each tensor before the next
/// is read, in the order of the f32 loaders.
pub(crate) fn read_bf16_store_weights<S: TensorSource + ?Sized>(
    source: &mut S,
    num_layers: usize,
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
) -> Result<(Bf16StoreWeights, CpuWeightLoadReport), InferenceError> {
    let mut report = CpuWeightLoadReport::new(CpuWeightStore::Bf16);
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;

    let embed_dtype = source.tensor_dtype(EMBED)?;
    let (embed_tokens, embed_bf16, embed_shape) = match source.get_bf16_bits_owned(EMBED)? {
        Some((bits, shape)) => {
            report.record(embed_dtype, CpuWeightStore::Bf16);
            (Vec::new(), bits, shape)
        }
        None => {
            let (data, shape) = source.get_f32_tensor_owned(EMBED)?;
            report.record(embed_dtype, CpuWeightStore::F32);
            (data, Vec::new(), shape)
        }
    };
    let embed_vocab = embed_shape.first().copied().unwrap_or_default();
    check_shape(EMBED, &embed_shape, &[embed_vocab, hidden_size])?;
    if !embed_bf16.is_empty() && embed_vocab.checked_mul(hidden_size) != Some(embed_bf16.len()) {
        return Err(InferenceError::InvalidSafetensors(format!(
            "BF16 tensor {EMBED} has {} words for shape [{embed_vocab}, {hidden_size}]",
            embed_bf16.len()
        )));
    }

    let norm_weight = norm(source, &mut report, FINAL_NORM, hidden_size)?;
    let mut weights = Bf16StoreWeights {
        embed_tokens,
        embed_bf16,
        embed_vocab,
        hidden_size,
        norm_weight,
        q_norm: Vec::with_capacity(num_layers),
        k_norm: Vec::with_capacity(num_layers),
        input_ln: Vec::with_capacity(num_layers),
        post_ln: Vec::with_capacity(num_layers),
        projections: Vec::with_capacity(num_layers),
    };

    for i in 0..num_layers {
        let p = format!("layers.{i}");
        let qkv = [
            ("self_attn.q_proj", q_dim),
            ("self_attn.k_proj", kv_dim),
            ("self_attn.v_proj", kv_dim),
        ];
        let qkv = matrix_group(source, &mut report, &p, hidden_size, &qkv)?;
        let o = matrix_group(
            source,
            &mut report,
            &p,
            q_dim,
            &[("self_attn.o_proj", hidden_size)],
        )?;
        let layer_norm = |source: &mut S, report: &mut CpuWeightLoadReport, part: &str, len| {
            norm(source, report, &format!("{p}.{part}.weight"), len)
        };
        weights.q_norm.push(layer_norm(
            source,
            &mut report,
            "self_attn.q_norm",
            head_dim,
        )?);
        weights.k_norm.push(layer_norm(
            source,
            &mut report,
            "self_attn.k_norm",
            head_dim,
        )?);
        weights.input_ln.push(layer_norm(
            source,
            &mut report,
            "input_layernorm",
            hidden_size,
        )?);
        let gate_up = [
            ("mlp.gate_proj", intermediate_size),
            ("mlp.up_proj", intermediate_size),
        ];
        let gate_up = matrix_group(source, &mut report, &p, hidden_size, &gate_up)?;
        let down = matrix_group(
            source,
            &mut report,
            &p,
            intermediate_size,
            &[("mlp.down_proj", hidden_size)],
        )?;
        weights.post_ln.push(layer_norm(
            source,
            &mut report,
            "post_attention_layernorm",
            hidden_size,
        )?);
        weights.projections.push(CpuProjections {
            qkv,
            o,
            gate_up,
            down,
        });
    }

    Ok((weights, report))
}

fn norm<S: TensorSource + ?Sized>(
    source: &mut S,
    report: &mut CpuWeightLoadReport,
    name: &str,
    len: usize,
) -> Result<Vec<f32>, InferenceError> {
    let dtype = source.tensor_dtype(name)?;
    let data = read_norm(source, name, len)?;
    report.record(dtype, CpuWeightStore::F32);
    Ok(data)
}

/// Reads the row-concatenation of `parts`, each `[rows, cols]`, below `layer`. The group is
/// held as bf16 bits when every part is declared BF16, and as f32 otherwise.
fn matrix_group<S: TensorSource + ?Sized>(
    source: &mut S,
    report: &mut CpuWeightLoadReport,
    layer: &str,
    cols: usize,
    parts: &[(&str, usize)],
) -> Result<WeightMatrix, InferenceError> {
    let mut named = Vec::with_capacity(parts.len());
    for &(part, rows) in parts {
        let name = format!("{layer}.{part}.weight");
        let dtype = source.tensor_dtype(&name)?;
        named.push((name, rows, dtype));
    }
    let total = parts
        .iter()
        .try_fold(0usize, |n, &(_, r)| n.checked_add(r))
        .and_then(|n| n.checked_mul(cols));
    let overflow = |name: &str| {
        InferenceError::InvalidSafetensors(format!("projection size overflow at {name}"))
    };
    let held_len = |name: &str, rows: usize, len: usize| {
        if rows.checked_mul(cols) == Some(len) {
            Ok(())
        } else {
            Err(InferenceError::InvalidSafetensors(format!(
                "tensor {name} holds {len} values for shape [{rows}, {cols}]"
            )))
        }
    };

    if named
        .iter()
        .all(|(_, _, dtype)| dtype.as_deref() == Some("BF16"))
    {
        let mut bits: Vec<u16> = Vec::new();
        for (index, (name, rows, dtype)) in named.into_iter().enumerate() {
            let Some((part, shape)) = source.get_bf16_bits_owned(&name)? else {
                return Err(InferenceError::InvalidSafetensors(format!(
                    "tensor {name} is declared BF16 but its bits could not be read"
                )));
            };
            check_shape(&name, &shape, &[rows, cols])?;
            held_len(&name, rows, part.len())?;
            if parts.len() == 1 {
                report.record(dtype, CpuWeightStore::Bf16);
                return Ok(WeightMatrix::Bf16(part));
            }
            // Check the first part before allocating the fused destination.
            if index == 0 {
                bits.reserve_exact(total.ok_or_else(|| overflow(&name))?);
            }
            bits.extend_from_slice(&part);
            report.record(dtype, CpuWeightStore::Bf16);
        }
        return Ok(WeightMatrix::Bf16(bits));
    }

    let mut values: Vec<f32> = Vec::new();
    for (index, (name, rows, dtype)) in named.into_iter().enumerate() {
        let (part, shape) = source.get_f32_tensor_owned(&name)?;
        check_shape(&name, &shape, &[rows, cols])?;
        held_len(&name, rows, part.len())?;
        if parts.len() == 1 {
            report.record(dtype, CpuWeightStore::F32);
            return Ok(WeightMatrix::F32(part));
        }
        if index == 0 {
            values.reserve_exact(total.ok_or_else(|| overflow(&name))?);
        }
        values.extend_from_slice(&part);
        report.record(dtype, CpuWeightStore::F32);
    }
    Ok(WeightMatrix::F32(values))
}
