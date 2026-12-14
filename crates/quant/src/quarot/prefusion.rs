//! Pre-fusion RMSNorm weights for LoRA composition on a QuaRot base (ADR-045 Amendment 1).
//!
//! The QuaRot converter folds `diag(1 + γ)` of every `input_layernorm` and
//! `post_attention_layernorm` into the input-side projections each norm feeds, then
//! sets that norm's `γ` to zero. A LoRA adapter trained on the unconverted model read
//! the scaled activation, so its input-side `A` needs the same `diag(1 + γ)` before the
//! counter-rotation. The converter records each norm's pre-fusion `γ` under
//! `prefusion_norms` in `quantize_index.json`. This module holds the validated weights,
//! the manifest record and the tensor-file format those weights are stored in.

use std::fs;
use std::io::{Read, Write};
use std::path::Path;

use crate::error::InferenceError;

/// Version of the `prefusion_norms` manifest record this build reads and writes.
pub const PREFUSION_NORMS_VERSION: u64 = 1;
/// The record's `scale`: the loader multiplies each input column by `1 + weight`.
pub const PREFUSION_NORMS_SCALE: &str = "one_plus_weight";
/// The record's `dtype`: every pre-fusion tensor file holds `f32` values.
pub const PREFUSION_NORMS_DTYPE: &str = "f32";

const F32_VECTOR_MAGIC: &[u8; 4] = b"KF32";
const F32_VECTOR_FILE_VERSION: u32 = 1;
/// magic, version, ndim, one dimension, numel.
const F32_VECTOR_HEADER_BYTES: u64 = 4 + 4 + 4 + 8 + 8;

/// A norm whose `(1 + γ)` the QuaRot converter folds into downstream input-side weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefusionNormKind {
    /// `input_layernorm`, which feeds `q_proj`, `k_proj`, `v_proj` and the GDN `in_proj_*`.
    InputLayernorm,
    /// `post_attention_layernorm`, which feeds `gate_proj` and `up_proj`.
    PostAttentionLayernorm,
}

impl PrefusionNormKind {
    /// Both fused per-layer norms, in manifest order.
    pub const ALL: [Self; 2] = [Self::InputLayernorm, Self::PostAttentionLayernorm];

    /// The norm's checkpoint name inside a layer (`input_layernorm`, `post_attention_layernorm`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InputLayernorm => "input_layernorm",
            Self::PostAttentionLayernorm => "post_attention_layernorm",
        }
    }

    /// The norm whose output an input-side LoRA module reads, following the per-layer
    /// fusion plan. `None` for a module no per-layer norm feeds.
    pub fn for_module(module: &str) -> Option<Self> {
        match module {
            "q_proj" | "k_proj" | "v_proj" | "in_proj_qkv" | "in_proj_z" | "in_proj_b"
            | "in_proj_a" => Some(Self::InputLayernorm),
            "gate_proj" | "up_proj" => Some(Self::PostAttentionLayernorm),
            _ => None,
        }
    }

    /// The reserved manifest tensor name holding this norm's pre-fusion weight for `layer`.
    pub fn tensor_name(self, layer: usize) -> String {
        format!("quarot.prefusion.layers.{layer}.{}.weight", self.as_str())
    }

    /// The file the converter writes this norm's pre-fusion weight for `layer` to.
    pub fn file_name(self, layer: usize) -> String {
        format!(
            "quarot_prefusion_layers_{layer}_{}_weight.f32",
            self.as_str()
        )
    }

    fn slot(self) -> usize {
        match self {
            Self::InputLayernorm => 0,
            Self::PostAttentionLayernorm => 1,
        }
    }
}

/// Pre-fusion `γ` of both fused norms of every layer, validated: every vector has
/// `hidden_dim` finite values.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefusionNorms {
    hidden_dim: usize,
    layers: Vec<[Vec<f32>; 2]>,
}

impl PrefusionNorms {
    /// Build from per-layer weights as stored in the unconverted checkpoint
    /// (`model.language_model.layers.{i}.input_layernorm.weight` and
    /// `...post_attention_layernorm.weight`, in layer order).
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `hidden_dim` is zero, the two lists differ in length, a
    /// vector's length is not `hidden_dim`, or a value is not finite.
    pub fn new(
        hidden_dim: usize,
        input_layernorm: Vec<Vec<f32>>,
        post_attention_layernorm: Vec<Vec<f32>>,
    ) -> Result<Self, InferenceError> {
        if hidden_dim == 0 {
            return Err(InferenceError::InvalidInput(
                "pre-fusion norms: hidden_dim must be nonzero".to_string(),
            ));
        }
        if input_layernorm.len() != post_attention_layernorm.len() {
            return Err(InferenceError::InvalidInput(format!(
                "pre-fusion norms: {} input_layernorm weights but {} post_attention_layernorm \
                 weights; each layer needs both",
                input_layernorm.len(),
                post_attention_layernorm.len()
            )));
        }
        let mut layers = Vec::with_capacity(input_layernorm.len());
        for (layer, (input, post)) in input_layernorm
            .into_iter()
            .zip(post_attention_layernorm)
            .enumerate()
        {
            validate_weight(layer, PrefusionNormKind::InputLayernorm, hidden_dim, &input)?;
            validate_weight(
                layer,
                PrefusionNormKind::PostAttentionLayernorm,
                hidden_dim,
                &post,
            )?;
            layers.push([input, post]);
        }
        Ok(Self { hidden_dim, layers })
    }

    /// Length of every weight vector.
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Number of layers covered.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// The pre-fusion `γ` of `kind` on `layer`, or `None` past the last layer.
    pub fn weight(&self, layer: usize, kind: PrefusionNormKind) -> Option<&[f32]> {
        self.layers
            .get(layer)
            .map(|weights| weights[kind.slot()].as_slice())
    }

    /// Refuse weights recorded for a model of a different shape.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `hidden_dim` or the layer count disagree with the model.
    pub fn validate_for_model(
        &self,
        num_layers: usize,
        hidden_dim: usize,
    ) -> Result<(), InferenceError> {
        if self.hidden_dim != hidden_dim {
            return Err(InferenceError::InvalidInput(format!(
                "pre-fusion norms have hidden_dim {}, but the model's hidden_size is {hidden_dim}",
                self.hidden_dim
            )));
        }
        if self.layers.len() != num_layers {
            return Err(InferenceError::InvalidInput(format!(
                "pre-fusion norms cover {} layers, but the model has {num_layers}",
                self.layers.len()
            )));
        }
        Ok(())
    }
}

fn validate_weight(
    layer: usize,
    kind: PrefusionNormKind,
    hidden_dim: usize,
    weight: &[f32],
) -> Result<(), InferenceError> {
    if weight.len() != hidden_dim {
        return Err(InferenceError::InvalidInput(format!(
            "pre-fusion {} weight of layer {layer} has length {}, expected hidden_dim {hidden_dim}",
            kind.as_str(),
            weight.len()
        )));
    }
    if let Some(index) = weight.iter().position(|value| !value.is_finite()) {
        return Err(InferenceError::InvalidInput(format!(
            "pre-fusion {} weight of layer {layer} has a non-finite value {} at index {index}",
            kind.as_str(),
            weight[index]
        )));
    }
    Ok(())
}

/// Multiply column `j` of a row-major `(rank × d_in)` LoRA `A` by `1 + gamma[j]`.
pub(crate) fn scale_a_columns(
    a: &mut [f32],
    rank: usize,
    d_in: usize,
    gamma: &[f32],
) -> Result<(), InferenceError> {
    let expected = rank.checked_mul(d_in).ok_or_else(|| {
        InferenceError::Inference(format!(
            "scale_a_columns: rank {rank} * d_in {d_in} overflows usize"
        ))
    })?;
    if a.len() != expected || gamma.len() != d_in || d_in == 0 {
        return Err(InferenceError::Inference(format!(
            "scale_a_columns: A length {} with rank {rank}, d_in {d_in} and norm length {}",
            a.len(),
            gamma.len()
        )));
    }
    for row in a.chunks_exact_mut(d_in) {
        for (value, g) in row.iter_mut().zip(gamma) {
            *value *= 1.0 + g;
        }
    }
    Ok(())
}

/// The `prefusion_norms` field of `quantize_index.json`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PrefusionNormsRecord {
    pub(crate) version: u64,
    pub(crate) scale: String,
    pub(crate) dtype: String,
    pub(crate) hidden_dim: usize,
    pub(crate) entries: Vec<PrefusionNormEntry>,
}

/// One fused norm of one layer, naming the manifest tensor that holds its weight.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PrefusionNormEntry {
    pub(crate) layer: usize,
    pub(crate) norm: PrefusionNormKind,
    pub(crate) tensor: String,
}

impl PrefusionNormsRecord {
    /// The record the converter writes for `norms`, one entry per layer per fused norm.
    pub(crate) fn for_norms(norms: &PrefusionNorms) -> Self {
        let mut entries = Vec::with_capacity(2 * norms.num_layers());
        for layer in 0..norms.num_layers() {
            for kind in PrefusionNormKind::ALL {
                entries.push(PrefusionNormEntry {
                    layer,
                    norm: kind,
                    tensor: kind.tensor_name(layer),
                });
            }
        }
        Self {
            version: PREFUSION_NORMS_VERSION,
            scale: PREFUSION_NORMS_SCALE.to_string(),
            dtype: PREFUSION_NORMS_DTYPE.to_string(),
            hidden_dim: norms.hidden_dim(),
            entries,
        }
    }

    /// Parse a manifest value. The version is read first, so a record of an unknown
    /// version is refused as such rather than as a schema mismatch.
    pub(crate) fn from_manifest_value(value: &serde_json::Value) -> Result<Self, String> {
        let object = value
            .as_object()
            .ok_or_else(|| "prefusion_norms must be a JSON object".to_string())?;
        match object.get("version").and_then(serde_json::Value::as_u64) {
            Some(PREFUSION_NORMS_VERSION) => {}
            Some(other) => {
                return Err(format!(
                    "prefusion_norms has unknown version {other}; this build reads version \
                     {PREFUSION_NORMS_VERSION}"
                ));
            }
            None => {
                return Err("prefusion_norms has no integer version".to_string());
            }
        }
        serde_json::from_value(value.clone())
            .map_err(|e| format!("malformed prefusion_norms record: {e}"))
    }

    /// Check `scale`, `dtype` and `hidden_dim`, then map every layer's two norms to the
    /// tensor names the record gives them, refusing an entry past the last layer, a
    /// duplicated entry and a missing one.
    pub(crate) fn tensor_names_by_layer(
        &self,
        num_layers: usize,
        hidden_dim: usize,
    ) -> Result<Vec<[&str; 2]>, String> {
        if self.scale != PREFUSION_NORMS_SCALE {
            return Err(format!(
                "prefusion_norms scale {:?} is not {PREFUSION_NORMS_SCALE:?}",
                self.scale
            ));
        }
        if self.dtype != PREFUSION_NORMS_DTYPE {
            return Err(format!(
                "prefusion_norms dtype {:?} is not {PREFUSION_NORMS_DTYPE:?}",
                self.dtype
            ));
        }
        if self.hidden_dim != hidden_dim {
            return Err(format!(
                "prefusion_norms hidden_dim {} disagrees with the model's hidden_size {hidden_dim}",
                self.hidden_dim
            ));
        }
        let mut slots: Vec<[Option<&str>; 2]> = vec![[None, None]; num_layers];
        for entry in &self.entries {
            let slot = slots.get_mut(entry.layer).ok_or_else(|| {
                format!(
                    "prefusion_norms entry for layer {} {} is past the model's {num_layers} layers",
                    entry.layer,
                    entry.norm.as_str()
                )
            })?;
            let cell = &mut slot[entry.norm.slot()];
            if cell.is_some() {
                return Err(format!(
                    "prefusion_norms has a duplicate entry for layer {} {}",
                    entry.layer,
                    entry.norm.as_str()
                ));
            }
            *cell = Some(entry.tensor.as_str());
        }
        let mut names = Vec::with_capacity(num_layers);
        for (layer, slot) in slots.into_iter().enumerate() {
            let mut pair = [""; 2];
            for kind in PrefusionNormKind::ALL {
                pair[kind.slot()] = slot[kind.slot()].ok_or_else(|| {
                    format!(
                        "prefusion_norms has no entry for layer {layer} {}",
                        kind.as_str()
                    )
                })?;
            }
            names.push(pair);
        }
        Ok(names)
    }
}

/// On-disk size of a `KF32` file holding `len` values.
pub(crate) fn f32_vector_file_byte_count(len: usize) -> u64 {
    F32_VECTOR_HEADER_BYTES + 4 * len as u64
}

/// Write a one-dimensional `f32` vector as a `KF32` file:
///
/// ```text
///   magic[4]   = "KF32"
///   version[4] = 1
///   ndim[4]    = 1
///   dim[8]     = data.len() as u64
///   numel[8]   = data.len() as u64
///   payload    = numel × f32, little-endian
/// ```
pub(crate) fn write_f32_vector_file(path: &Path, data: &[f32]) -> Result<u64, InferenceError> {
    let mut bytes = Vec::with_capacity(f32_vector_file_byte_count(data.len()) as usize);
    bytes.extend_from_slice(F32_VECTOR_MAGIC);
    bytes.extend_from_slice(&F32_VECTOR_FILE_VERSION.to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
    for value in data {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut file = fs::File::create_new(path).map_err(|e| {
        InferenceError::Inference(format!(
            "write_f32_vector_file: failed to create {}: {e}",
            path.display()
        ))
    })?;
    file.write_all(&bytes).map_err(|e| {
        InferenceError::Inference(format!(
            "write_f32_vector_file: write failure on {}: {e}",
            path.display()
        ))
    })?;
    Ok(bytes.len() as u64)
}

/// Read a `KF32` file that must hold exactly `expected_len` values. The length is
/// checked from the header and the file size before the payload is read.
pub(crate) fn read_f32_vector_file(path: &Path, expected_len: usize) -> Result<Vec<f32>, String> {
    let mut file =
        fs::File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut header = [0u8; F32_VECTOR_HEADER_BYTES as usize];
    file.read_exact(&mut header)
        .map_err(|e| format!("{}: truncated KF32 header: {e}", path.display()))?;
    if &header[0..4] != F32_VECTOR_MAGIC {
        return Err(format!(
            "{}: expected KF32 magic, found {:?}",
            path.display(),
            &header[0..4]
        ));
    }
    let word = |range: std::ops::Range<usize>| -> u32 {
        let mut buf = [0u8; 4];
        buf.copy_from_slice(&header[range]);
        u32::from_le_bytes(buf)
    };
    let long = |range: std::ops::Range<usize>| -> u64 {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&header[range]);
        u64::from_le_bytes(buf)
    };
    let version = word(4..8);
    if version != F32_VECTOR_FILE_VERSION {
        return Err(format!(
            "{}: unknown KF32 version {version}",
            path.display()
        ));
    }
    let ndim = word(8..12);
    let dim = long(12..20);
    let numel = long(20..28);
    if ndim != 1 || dim != numel || numel != expected_len as u64 {
        return Err(format!(
            "{}: holds {numel} values in {ndim} dimension(s) of {dim}, expected one dimension \
             of {expected_len}",
            path.display()
        ));
    }
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: cannot stat: {e}", path.display()))?
        .len();
    let expected_bytes = f32_vector_file_byte_count(expected_len);
    if file_len != expected_bytes {
        return Err(format!(
            "{}: file has {file_len} bytes, expected {expected_bytes} for {expected_len} values",
            path.display()
        ));
    }
    let mut payload = vec![0u8; 4 * expected_len];
    file.read_exact(&mut payload)
        .map_err(|e| format!("{}: truncated KF32 payload: {e}", path.display()))?;
    Ok(payload
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

#[cfg(test)]
mod tests;
