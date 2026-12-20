//! Qwen3 weight assembly over neutral safetensors reads.

use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
use lattice_inference_core::InferenceError;
use lattice_weights::{
    EmbeddingTable, QwenLayerWeights, QwenWeights, SafetensorsFile, ShardedSafetensors, Tensor1D,
    Tensor2D, TensorSource,
};
use std::borrow::Cow;

mod aligned;
mod bf16_store;

pub(crate) use aligned::ProjectionStorage;
#[cfg(all(test, target_os = "macos", feature = "metal-gpu"))]
pub(crate) use aligned::drop_log;
pub use bf16_store::CpuWeightLoadReport;
pub(crate) use bf16_store::{Bf16StoreWeights, read_bf16_store_weights};

/// **Unstable**: assemble Qwen3 weights borrowing from a single safetensors file.
///
/// Raw tensor views borrow `source`; fused QKV and gate/up buffers are owned by
/// the result. Tensor names and validation follow the Qwen3 checkpoint recipe.
///
/// ```
/// use lattice_model_qwen3_embedding::weight_loading::load_weights;
/// use lattice_weights::{QwenWeights, SafetensorsFile};
/// fn borrow(source: &SafetensorsFile) -> QwenWeights<'_> {
///     load_weights(source, 0, 2, 2, 1, 1, 3).unwrap()
/// }
/// ```
///
/// ```compile_fail
/// use lattice_model_qwen3_embedding::weight_loading::load_weights;
/// use lattice_weights::{QwenWeights, SafetensorsFile};
/// fn escape(source: SafetensorsFile) -> QwenWeights<'static> {
///     load_weights(&source, 0, 2, 2, 1, 1, 3).unwrap()
/// }
/// ```
pub fn load_weights(
    source: &SafetensorsFile,
    num_layers: usize,
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
) -> Result<QwenWeights<'_>, InferenceError> {
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;

    let embed_shape = require_shape(source, "embed_tokens.weight")?;
    if embed_shape.len() != 2 || embed_shape[1] != hidden_size {
        return Err(InferenceError::ShapeMismatch {
            name: "embed_tokens.weight".into(),
            expected: vec![
                embed_shape.first().copied().unwrap_or_default(),
                hidden_size,
            ],
            actual: embed_shape.to_vec(),
        });
    }

    let embed_tokens = source
        .view_2d("embed_tokens.weight", embed_shape[0], hidden_size)?
        .into();
    let norm_weight = source.view_1d("norm.weight", hidden_size)?;

    let qkv_out_dim = q_dim + 2 * kv_dim;
    let gate_up_out_dim = 2 * intermediate_size;

    let mut layers = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let p = format!("layers.{i}");

        // Load individual weight tensors first.
        let q_proj_weight =
            source.view_2d(&format!("{p}.self_attn.q_proj.weight"), q_dim, hidden_size)?;
        let k_proj_weight =
            source.view_2d(&format!("{p}.self_attn.k_proj.weight"), kv_dim, hidden_size)?;
        let v_proj_weight =
            source.view_2d(&format!("{p}.self_attn.v_proj.weight"), kv_dim, hidden_size)?;
        let gate_proj_weight = source.view_2d(
            &format!("{p}.mlp.gate_proj.weight"),
            intermediate_size,
            hidden_size,
        )?;
        let up_proj_weight = source.view_2d(
            &format!("{p}.mlp.up_proj.weight"),
            intermediate_size,
            hidden_size,
        )?;

        // Build fused QKV weight: [q_dim + 2*kv_dim, hidden_size]
        // Rows of W_q, W_k, W_v concatenated vertically.
        let mut fused_qkv = Vec::with_capacity(qkv_out_dim * hidden_size);
        fused_qkv.extend_from_slice(q_proj_weight.data); // [q_dim * hidden_size]
        fused_qkv.extend_from_slice(k_proj_weight.data); // [kv_dim * hidden_size]
        fused_qkv.extend_from_slice(v_proj_weight.data); // [kv_dim * hidden_size]

        // Build fused gate+up weight: [2*intermediate_size, hidden_size]
        // Rows of W_gate, W_up concatenated vertically.
        let mut fused_gate_up = Vec::with_capacity(gate_up_out_dim * hidden_size);
        fused_gate_up.extend_from_slice(gate_proj_weight.data); // [intermediate * hidden]
        fused_gate_up.extend_from_slice(up_proj_weight.data); // [intermediate * hidden]

        layers.push(QwenLayerWeights {
            q_proj_weight,
            k_proj_weight,
            v_proj_weight,
            o_proj_weight: source.view_2d(
                &format!("{p}.self_attn.o_proj.weight"),
                hidden_size,
                q_dim,
            )?,
            q_norm_weight: source.view_1d(&format!("{p}.self_attn.q_norm.weight"), head_dim)?,
            k_norm_weight: source.view_1d(&format!("{p}.self_attn.k_norm.weight"), head_dim)?,
            input_layernorm_weight: source
                .view_1d(&format!("{p}.input_layernorm.weight"), hidden_size)?,
            gate_proj_weight,
            up_proj_weight,
            down_proj_weight: source.view_2d(
                &format!("{p}.mlp.down_proj.weight"),
                hidden_size,
                intermediate_size,
            )?,
            post_attention_layernorm_weight: source
                .view_1d(&format!("{p}.post_attention_layernorm.weight"), hidden_size)?,
            fused_qkv: fused_qkv.into(),
            qkv_out_dim,
            fused_gate_up: fused_gate_up.into(),
            gate_up_out_dim,
        });
    }

    Ok(QwenWeights {
        embed_tokens,
        norm_weight,
        layers,
    })
}

/// **Unstable**: owned raw Qwen3 tensors with receiver-borrowed assembly.
///
/// The owner retains every raw tensor allocation independently of the source
/// checkpoint. Its fields are private; assembled views cannot outlive it.
#[derive(Debug)]
pub struct OwnedQwenWeights {
    backing: QwenBacking,
    /// The token table's raw BF16 bits when the checkpoint stores it as BF16; the
    /// f32 `backing.embed_tokens` is then empty, so the table is held once, at half width.
    embed_bf16: Vec<u16>,
    num_layers: usize,
    hidden_size: usize,
    q_dim: usize,
    kv_dim: usize,
    head_dim: usize,
    intermediate_size: usize,
    qkv_out_dim: usize,
    gate_up_out_dim: usize,
    embed_vocab: usize,
}

/// The owner's tensors. The four per-layer projection matrices are page-aligned
/// so a Metal device can wrap them in place; the norm vectors and the token
/// table are ordinary vectors.
#[derive(Debug)]
struct QwenBacking {
    embed_tokens: Vec<f32>,
    norm_weight: Vec<f32>,
    fused_qkv: Vec<ProjectionStorage>,
    o_proj: Vec<ProjectionStorage>,
    q_norm: Vec<Vec<f32>>,
    k_norm: Vec<Vec<f32>>,
    input_ln: Vec<Vec<f32>>,
    fused_gate_up: Vec<ProjectionStorage>,
    down_proj: Vec<ProjectionStorage>,
    post_ln: Vec<Vec<f32>>,
}

/// One layer's page-aligned projection storage: fused Q/K/V rows, O, fused
/// gate/up rows and down.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) struct LayerProjections<'a> {
    pub(crate) qkv: &'a ProjectionStorage,
    pub(crate) o: &'a ProjectionStorage,
    pub(crate) gate_up: &'a ProjectionStorage,
    pub(crate) down: &'a ProjectionStorage,
}

impl OwnedQwenWeights {
    /// Each layer's projection storage, in layer order.
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub(crate) fn layer_projections(&self) -> Vec<LayerProjections<'_>> {
        let b = &self.backing;
        (0..self.num_layers)
            .map(|i| LayerProjections {
                qkv: &b.fused_qkv[i],
                o: &b.o_proj[i],
                gate_up: &b.fused_gate_up[i],
                down: &b.down_proj[i],
            })
            .collect()
    }

    /// **Unstable**: borrow tensor views from the owner.
    ///
    /// The owner stores Q/K/V and gate/up once, fused; the fused fields borrow
    /// those buffers and the per-projection views are subslices of them, so no
    /// call allocates a second copy. The views borrow `self`, independently of
    /// any tensor-name string.
    ///
    /// ```
    /// use lattice_model_qwen3_embedding::weight_loading::OwnedQwenWeights;
    /// use lattice_weights::QwenWeights;
    /// fn borrow(owner: &OwnedQwenWeights) -> QwenWeights<'_> {
    ///     owner.assemble_borrowed_weights()
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// use lattice_model_qwen3_embedding::weight_loading::OwnedQwenWeights;
    /// use lattice_weights::QwenWeights;
    /// fn escape(owner: OwnedQwenWeights) -> QwenWeights<'static> {
    ///     owner.assemble_borrowed_weights()
    /// }
    /// ```
    ///
    /// ```
    /// use lattice_model_qwen3_embedding::weight_loading::OwnedQwenWeights;
    /// fn move_after_borrow(owner: OwnedQwenWeights) -> OwnedQwenWeights {
    ///     let weights = owner.assemble_borrowed_weights();
    ///     assert_eq!(weights.norm_weight.len, weights.norm_weight.data.len());
    ///     drop(weights);
    ///     owner
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// use lattice_model_qwen3_embedding::weight_loading::OwnedQwenWeights;
    /// fn move_during_borrow(owner: OwnedQwenWeights) -> OwnedQwenWeights {
    ///     let weights = owner.assemble_borrowed_weights();
    ///     let moved = owner;
    ///     assert_eq!(weights.norm_weight.len, weights.norm_weight.data.len());
    ///     moved
    /// }
    /// ```
    ///
    /// ```
    /// use lattice_model_qwen3_embedding::weight_loading::OwnedQwenWeights;
    /// fn drop_after_borrow(owner: OwnedQwenWeights) {
    ///     let weights = owner.assemble_borrowed_weights();
    ///     assert_eq!(weights.norm_weight.len, weights.norm_weight.data.len());
    ///     drop(weights);
    ///     drop(owner);
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// use lattice_model_qwen3_embedding::weight_loading::OwnedQwenWeights;
    /// fn drop_during_borrow(owner: OwnedQwenWeights) {
    ///     let weights = owner.assemble_borrowed_weights();
    ///     drop(owner);
    ///     assert_eq!(weights.norm_weight.len, weights.norm_weight.data.len());
    /// }
    /// ```
    pub fn assemble_borrowed_weights(&self) -> QwenWeights<'_> {
        let b = &self.backing;
        let Self {
            num_layers,
            hidden_size,
            q_dim,
            kv_dim,
            head_dim,
            intermediate_size,
            qkv_out_dim,
            gate_up_out_dim,
            embed_vocab,
            ..
        } = *self;
        let embed_tokens = if self.embed_bf16.is_empty() {
            Tensor2D {
                data: &b.embed_tokens,
                rows: embed_vocab,
                cols: hidden_size,
            }
            .into()
        } else {
            EmbeddingTable::Bf16 {
                bits: &self.embed_bf16,
                rows: embed_vocab,
                cols: hidden_size,
            }
        };
        let norm_weight = Tensor1D {
            data: &b.norm_weight,
            len: hidden_size,
        };

        let mut layers = Vec::with_capacity(num_layers);
        let q_len = q_dim * hidden_size;
        let k_end = q_len + kv_dim * hidden_size;
        let gate_len = intermediate_size * hidden_size;
        for i in 0..num_layers {
            let qkv = &b.fused_qkv[i][..];
            let gate_up = &b.fused_gate_up[i][..];
            layers.push(QwenLayerWeights {
                q_proj_weight: Tensor2D {
                    data: &qkv[..q_len],
                    rows: q_dim,
                    cols: hidden_size,
                },
                k_proj_weight: Tensor2D {
                    data: &qkv[q_len..k_end],
                    rows: kv_dim,
                    cols: hidden_size,
                },
                v_proj_weight: Tensor2D {
                    data: &qkv[k_end..],
                    rows: kv_dim,
                    cols: hidden_size,
                },
                o_proj_weight: Tensor2D {
                    data: &b.o_proj[i],
                    rows: hidden_size,
                    cols: q_dim,
                },
                q_norm_weight: Tensor1D {
                    data: &b.q_norm[i],
                    len: head_dim,
                },
                k_norm_weight: Tensor1D {
                    data: &b.k_norm[i],
                    len: head_dim,
                },
                input_layernorm_weight: Tensor1D {
                    data: &b.input_ln[i],
                    len: hidden_size,
                },
                gate_proj_weight: Tensor2D {
                    data: &gate_up[..gate_len],
                    rows: intermediate_size,
                    cols: hidden_size,
                },
                up_proj_weight: Tensor2D {
                    data: &gate_up[gate_len..],
                    rows: intermediate_size,
                    cols: hidden_size,
                },
                down_proj_weight: Tensor2D {
                    data: &b.down_proj[i],
                    rows: hidden_size,
                    cols: intermediate_size,
                },
                post_attention_layernorm_weight: Tensor1D {
                    data: &b.post_ln[i],
                    len: hidden_size,
                },
                fused_qkv: Cow::Borrowed(qkv),
                qkv_out_dim,
                fused_gate_up: Cow::Borrowed(gate_up),
                gate_up_out_dim,
            });
        }

        QwenWeights {
            embed_tokens,
            norm_weight,
            layers,
        }
    }
}

/// **Unstable**: read a sharded Qwen3 checkpoint into an independent owner.
///
/// Converted allocations are transferred by the concrete owned tensor getter;
/// F32 views without a cached conversion are copied. No views escape this call.
/// Each tensor is checked before reading the next tensor in the Qwen3 recipe.
///
/// ```
/// use lattice_model_qwen3_embedding::weight_loading::{load_owned_weights, OwnedQwenWeights};
/// use lattice_weights::ShardedSafetensors;
/// fn load(source: &mut ShardedSafetensors) -> OwnedQwenWeights {
///     load_owned_weights(source, 0, 2, 2, 1, 1, 3).unwrap()
/// }
/// ```
pub fn load_owned_weights(
    source: &mut ShardedSafetensors,
    num_layers: usize,
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
) -> Result<OwnedQwenWeights, InferenceError> {
    read_owned_weights(
        source,
        num_layers,
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size,
    )
    .map(|(owner, _)| owner)
}

/// Single-file sources can validate BF16 directly in the mapping. A sharded
/// source must still open and report shards in recipe order.
pub(crate) trait ProjectionSource: TensorSource {
    fn single_file(&self) -> Option<&SafetensorsFile> {
        None
    }

    fn direct_bf16(&self) -> bool {
        self.single_file().is_some_and(|file| {
            lattice_weights::__internal::safetensors_cached_f32_tensor_count(file) == 0
                && file
                    .tensor_names_iter()
                    .all(|name| file.tensor_dtype(name) == Some("BF16"))
        })
    }
}

impl ProjectionSource for ShardedSafetensors {}
impl ProjectionSource for SafetensorsFile {
    fn single_file(&self) -> Option<&SafetensorsFile> {
        Some(self)
    }
}

/// Read each projection into its final page-aligned slot. Q/K/V and gate/up
/// share one buffer per group. A previously converted source still transfers
/// its cached allocations one tensor at a time. The report records each tensor
/// as it is read.
pub(crate) fn read_owned_weights<S: ProjectionSource + ?Sized>(
    source: &mut S,
    num_layers: usize,
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
) -> Result<(OwnedQwenWeights, CpuWeightLoadReport), InferenceError> {
    let mut report = CpuWeightLoadReport::new(CpuWeightStore::F32);
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let qkv_out_dim = q_dim + 2 * kv_dim;
    let gate_up_out_dim = 2 * intermediate_size;

    // A BF16 token table keeps its bits; one row is widened per token at lookup.
    let embed_dtype = source.tensor_dtype("embed_tokens.weight")?;
    let (embed_data, embed_bf16, embed_shape) =
        match source.get_bf16_bits_owned("embed_tokens.weight")? {
            Some((bits, shape)) => {
                report.record(embed_dtype, CpuWeightStore::Bf16);
                (Vec::new(), Some(bits), shape)
            }
            None => {
                let (data, shape) = source.get_f32_tensor_owned("embed_tokens.weight")?;
                report.record(embed_dtype, CpuWeightStore::F32);
                (data, None, shape)
            }
        };
    let embed_vocab = embed_shape.first().copied().unwrap_or_default();
    check_shape(
        "embed_tokens.weight",
        &embed_shape,
        &[embed_vocab, hidden_size],
    )?;
    if let Some(bits) = &embed_bf16
        && embed_vocab.checked_mul(hidden_size) != Some(bits.len())
    {
        return Err(InferenceError::InvalidSafetensors(format!(
            "BF16 tensor embed_tokens.weight has {} words for shape [{embed_vocab}, {hidden_size}]",
            bits.len()
        )));
    }

    let mut b = QwenBacking {
        embed_tokens: embed_data,
        norm_weight: bf16_store::norm(source, &mut report, "norm.weight", hidden_size)?,
        fused_qkv: Vec::with_capacity(num_layers),
        o_proj: Vec::with_capacity(num_layers),
        q_norm: Vec::with_capacity(num_layers),
        k_norm: Vec::with_capacity(num_layers),
        input_ln: Vec::with_capacity(num_layers),
        fused_gate_up: Vec::with_capacity(num_layers),
        down_proj: Vec::with_capacity(num_layers),
        post_ln: Vec::with_capacity(num_layers),
    };

    let direct = source.direct_bf16();
    for i in 0..num_layers {
        let p = format!("layers.{i}");
        let group =
            |src: &mut S, report: &mut CpuWeightLoadReport, cols, parts: &[(&str, usize)]| {
                projection_group(src, report, direct, &p, cols, parts)
            };
        let norm = |src: &mut S, report: &mut CpuWeightLoadReport, part: &str, len| {
            bf16_store::norm(src, report, &format!("{p}.{part}.weight"), len)
        };

        let qkv = [
            ("self_attn.q_proj", q_dim),
            ("self_attn.k_proj", kv_dim),
            ("self_attn.v_proj", kv_dim),
        ];
        let output = [("self_attn.o_proj", hidden_size)];
        b.fused_qkv
            .push(group(source, &mut report, hidden_size, &qkv)?);
        b.o_proj.push(group(source, &mut report, q_dim, &output)?);
        b.q_norm
            .push(norm(source, &mut report, "self_attn.q_norm", head_dim)?);
        b.k_norm
            .push(norm(source, &mut report, "self_attn.k_norm", head_dim)?);
        b.input_ln
            .push(norm(source, &mut report, "input_layernorm", hidden_size)?);

        let gate_up = [
            ("mlp.gate_proj", intermediate_size),
            ("mlp.up_proj", intermediate_size),
        ];
        let down = [("mlp.down_proj", hidden_size)];
        b.fused_gate_up
            .push(group(source, &mut report, hidden_size, &gate_up)?);
        b.down_proj
            .push(group(source, &mut report, intermediate_size, &down)?);
        b.post_ln.push(norm(
            source,
            &mut report,
            "post_attention_layernorm",
            hidden_size,
        )?);
    }

    let owner = OwnedQwenWeights {
        backing: b,
        embed_bf16: embed_bf16.unwrap_or_default(),
        num_layers,
        hidden_size,
        q_dim,
        kv_dim,
        head_dim,
        intermediate_size,
        qkv_out_dim,
        gate_up_out_dim,
        embed_vocab,
    };
    Ok((owner, report))
}

fn check_shape(name: &str, shape: &[usize], expected: &[usize]) -> Result<(), InferenceError> {
    if shape != expected {
        return Err(InferenceError::ShapeMismatch {
            name: name.into(),
            expected: expected.to_vec(),
            actual: shape.to_vec(),
        });
    }
    Ok(())
}

fn read_norm<S: TensorSource + ?Sized>(
    source: &mut S,
    name: &str,
    len: usize,
) -> Result<Vec<f32>, InferenceError> {
    let (data, shape) = source.get_f32_tensor_owned(name)?;
    check_shape(name, &shape, &[len])?;
    Ok(data)
}

fn projection_group<S: ProjectionSource + ?Sized>(
    source: &mut S,
    report: &mut CpuWeightLoadReport,
    direct: bool,
    layer: &str,
    cols: usize,
    parts: &[(&str, usize)],
) -> Result<ProjectionStorage, InferenceError> {
    enum Matrix<'a> {
        Bf16(&'a [u8]),
        F32(Vec<f32>),
    }

    let total = parts
        .iter()
        .try_fold(0usize, |n, &(_, r)| n.checked_add(r))
        .and_then(|n| n.checked_mul(cols));
    let mut storage: Option<ProjectionStorage> = None;
    let mut offset = 0;
    for &(part, rows) in parts {
        let name = format!("{layer}.{part}.weight");
        report.record(source.tensor_dtype(&name)?, CpuWeightStore::F32);
        let matrix = if direct && let Some(file) = source.single_file() {
            let bytes = lattice_weights::__internal::safetensors_bf16_payload(file, &name)?;
            check_shape(&name, require_shape(file, &name)?, &[rows, cols])?;
            Matrix::Bf16(bytes)
        } else {
            let (data, shape) = source.get_f32_tensor_owned(&name)?;
            check_shape(&name, &shape, &[rows, cols])?;
            Matrix::F32(data)
        };
        let len = match &matrix {
            Matrix::Bf16(bytes) => bytes.len() / 2,
            Matrix::F32(data) => data.len(),
        };
        if rows.checked_mul(cols) != Some(len) {
            return Err(InferenceError::InvalidSafetensors(format!(
                "tensor {name} holds {len} values for shape [{rows}, {cols}]"
            )));
        }
        // Check the first source before allocating the fused destination.
        let out = match storage {
            Some(ref mut out) => out,
            None => {
                let total = total.ok_or_else(|| {
                    InferenceError::InvalidSafetensors(format!(
                        "projection size overflow at {name}"
                    ))
                })?;
                storage.insert(ProjectionStorage::zeroed(total)?)
            }
        };
        let slot = &mut out[offset..offset + len];
        match matrix {
            Matrix::Bf16(bytes) => {
                for (value, pair) in slot.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *value =
                        lattice_weights::half_bits::bf16_bits_to_f32(u16::from_le_bytes(*pair));
                }
            }
            Matrix::F32(data) => slot.copy_from_slice(&data),
        }
        offset += len;
    }
    storage.ok_or_else(|| InferenceError::InvalidSafetensors("empty projection group".into()))
}

fn require_shape<'a>(
    source: &'a SafetensorsFile,
    name: &str,
) -> Result<&'a [usize], InferenceError> {
    source
        .tensor_shape(name)
        .ok_or_else(|| InferenceError::MissingTensor(name.to_string()))
}

#[cfg(test)]
pub(crate) mod tests;
