//! Qwen3 weight assembly over neutral safetensors reads.

use lattice_inference_core::InferenceError;
use lattice_weights::{
    EmbeddingTable, QwenLayerWeights, QwenWeights, SafetensorsFile, ShardedSafetensors, Tensor1D,
    Tensor2D, TensorSource,
};
use std::borrow::Cow;

mod aligned;

pub(crate) use aligned::ProjectionStorage;
#[cfg(all(test, target_os = "macos", feature = "metal-gpu"))]
pub(crate) use aligned::drop_log;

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
}

/// Read a Qwen3 checkpoint from any tensor source into an independent owner.
///
/// Each projection is copied into page-aligned storage, Q/K/V and gate/up into
/// one fused buffer per layer, and its source allocation is released before the
/// next tensor is read. Q/K/V and gate/up are held once, and a Metal device can
/// wrap every projection in place.
pub(crate) fn read_owned_weights<S: TensorSource + ?Sized>(
    source: &mut S,
    num_layers: usize,
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
) -> Result<OwnedQwenWeights, InferenceError> {
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let qkv_out_dim = q_dim + 2 * kv_dim;
    let gate_up_out_dim = 2 * intermediate_size;

    // --- Load global tensors ---
    // A BF16 token table keeps its bits; one row is widened per token at lookup.
    let (embed_data, embed_bf16, embed_shape) =
        match source.get_bf16_bits_owned("embed_tokens.weight")? {
            Some((bits, shape)) => (Vec::new(), Some(bits), shape),
            None => {
                let (data, shape) = source.get_f32_tensor_owned("embed_tokens.weight")?;
                (data, None, shape)
            }
        };
    if embed_shape.len() != 2 || embed_shape[1] != hidden_size {
        return Err(InferenceError::ShapeMismatch {
            name: "embed_tokens.weight".into(),
            expected: vec![
                embed_shape.first().copied().unwrap_or_default(),
                hidden_size,
            ],
            actual: embed_shape,
        });
    }
    let embed_vocab = embed_shape[0];
    if let Some(bits) = &embed_bf16
        && embed_vocab.checked_mul(hidden_size) != Some(bits.len())
    {
        return Err(InferenceError::InvalidSafetensors(format!(
            "BF16 tensor embed_tokens.weight has {} words for shape [{embed_vocab}, {hidden_size}]",
            bits.len()
        )));
    }

    let (norm_data, norm_shape) = source.get_f32_tensor_owned("norm.weight")?;
    if norm_shape != [hidden_size] {
        return Err(InferenceError::ShapeMismatch {
            name: "norm.weight".into(),
            expected: vec![hidden_size],
            actual: norm_shape,
        });
    }

    // --- Load per-layer tensors ---
    let mut fused_qkv_vecs = Vec::with_capacity(num_layers);
    let mut o_proj_vecs = Vec::with_capacity(num_layers);
    let mut q_norm_vecs = Vec::with_capacity(num_layers);
    let mut k_norm_vecs = Vec::with_capacity(num_layers);
    let mut input_ln_vecs = Vec::with_capacity(num_layers);
    let mut fused_gate_up_vecs = Vec::with_capacity(num_layers);
    let mut down_proj_vecs = Vec::with_capacity(num_layers);
    let mut post_ln_vecs = Vec::with_capacity(num_layers);

    for i in 0..num_layers {
        let p = format!("layers.{i}");

        let (q, qs) = source.get_f32_tensor_owned(&format!("{p}.self_attn.q_proj.weight"))?;
        if qs != [q_dim, hidden_size] {
            return Err(InferenceError::ShapeMismatch {
                name: format!("{p}.self_attn.q_proj.weight"),
                expected: vec![q_dim, hidden_size],
                actual: qs,
            });
        }
        let q_len = q_dim * hidden_size;
        let kv_len = kv_dim * hidden_size;
        let mut fused_qkv = ProjectionStorage::zeroed(q_len + 2 * kv_len)?;
        copy_into(
            &mut fused_qkv[..q_len],
            &q,
            &format!("{p}.self_attn.q_proj.weight"),
        )?;
        drop(q);

        let (k, ks) = source.get_f32_tensor_owned(&format!("{p}.self_attn.k_proj.weight"))?;
        if ks != [kv_dim, hidden_size] {
            return Err(InferenceError::ShapeMismatch {
                name: format!("{p}.self_attn.k_proj.weight"),
                expected: vec![kv_dim, hidden_size],
                actual: ks,
            });
        }
        copy_into(
            &mut fused_qkv[q_len..q_len + kv_len],
            &k,
            &format!("{p}.self_attn.k_proj.weight"),
        )?;
        drop(k);

        let (v, vs) = source.get_f32_tensor_owned(&format!("{p}.self_attn.v_proj.weight"))?;
        if vs != [kv_dim, hidden_size] {
            return Err(InferenceError::ShapeMismatch {
                name: format!("{p}.self_attn.v_proj.weight"),
                expected: vec![kv_dim, hidden_size],
                actual: vs,
            });
        }
        copy_into(
            &mut fused_qkv[q_len + kv_len..],
            &v,
            &format!("{p}.self_attn.v_proj.weight"),
        )?;
        drop(v);
        fused_qkv_vecs.push(fused_qkv);

        let (o, os) = source.get_f32_tensor_owned(&format!("{p}.self_attn.o_proj.weight"))?;
        if os != [hidden_size, q_dim] {
            return Err(InferenceError::ShapeMismatch {
                name: format!("{p}.self_attn.o_proj.weight"),
                expected: vec![hidden_size, q_dim],
                actual: os,
            });
        }
        o_proj_vecs.push(aligned_copy(o)?);

        let (qn, qns) = source.get_f32_tensor_owned(&format!("{p}.self_attn.q_norm.weight"))?;
        if qns != [head_dim] {
            return Err(InferenceError::ShapeMismatch {
                name: format!("{p}.self_attn.q_norm.weight"),
                expected: vec![head_dim],
                actual: qns,
            });
        }
        q_norm_vecs.push(qn);

        let (kn, kns) = source.get_f32_tensor_owned(&format!("{p}.self_attn.k_norm.weight"))?;
        if kns != [head_dim] {
            return Err(InferenceError::ShapeMismatch {
                name: format!("{p}.self_attn.k_norm.weight"),
                expected: vec![head_dim],
                actual: kns,
            });
        }
        k_norm_vecs.push(kn);

        let (iln, ilns) = source.get_f32_tensor_owned(&format!("{p}.input_layernorm.weight"))?;
        if ilns != [hidden_size] {
            return Err(InferenceError::ShapeMismatch {
                name: format!("{p}.input_layernorm.weight"),
                expected: vec![hidden_size],
                actual: ilns,
            });
        }
        input_ln_vecs.push(iln);

        let (g, gs) = source.get_f32_tensor_owned(&format!("{p}.mlp.gate_proj.weight"))?;
        if gs != [intermediate_size, hidden_size] {
            return Err(InferenceError::ShapeMismatch {
                name: format!("{p}.mlp.gate_proj.weight"),
                expected: vec![intermediate_size, hidden_size],
                actual: gs,
            });
        }
        let gate_len = intermediate_size * hidden_size;
        let mut fused_gate_up = ProjectionStorage::zeroed(2 * gate_len)?;
        copy_into(
            &mut fused_gate_up[..gate_len],
            &g,
            &format!("{p}.mlp.gate_proj.weight"),
        )?;
        drop(g);

        let (u, us) = source.get_f32_tensor_owned(&format!("{p}.mlp.up_proj.weight"))?;
        if us != [intermediate_size, hidden_size] {
            return Err(InferenceError::ShapeMismatch {
                name: format!("{p}.mlp.up_proj.weight"),
                expected: vec![intermediate_size, hidden_size],
                actual: us,
            });
        }
        copy_into(
            &mut fused_gate_up[gate_len..],
            &u,
            &format!("{p}.mlp.up_proj.weight"),
        )?;
        drop(u);
        fused_gate_up_vecs.push(fused_gate_up);

        let (d, ds) = source.get_f32_tensor_owned(&format!("{p}.mlp.down_proj.weight"))?;
        if ds != [hidden_size, intermediate_size] {
            return Err(InferenceError::ShapeMismatch {
                name: format!("{p}.mlp.down_proj.weight"),
                expected: vec![hidden_size, intermediate_size],
                actual: ds,
            });
        }
        down_proj_vecs.push(aligned_copy(d)?);

        let (pln, plns) =
            source.get_f32_tensor_owned(&format!("{p}.post_attention_layernorm.weight"))?;
        if plns != [hidden_size] {
            return Err(InferenceError::ShapeMismatch {
                name: format!("{p}.post_attention_layernorm.weight"),
                expected: vec![hidden_size],
                actual: plns,
            });
        }
        post_ln_vecs.push(pln);
    }

    let backing = QwenBacking {
        embed_tokens: embed_data,
        norm_weight: norm_data,
        fused_qkv: fused_qkv_vecs,
        o_proj: o_proj_vecs,
        q_norm: q_norm_vecs,
        k_norm: k_norm_vecs,
        input_ln: input_ln_vecs,
        fused_gate_up: fused_gate_up_vecs,
        down_proj: down_proj_vecs,
        post_ln: post_ln_vecs,
    };

    Ok(OwnedQwenWeights {
        backing,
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
    })
}

/// Copy a tensor into its slot of a fused buffer; the shape check before it
/// fixes both lengths, so a mismatch means the source broke its own shape.
fn copy_into(dst: &mut [f32], src: &[f32], name: &str) -> Result<(), InferenceError> {
    if dst.len() != src.len() {
        return Err(InferenceError::InvalidSafetensors(format!(
            "tensor {name} holds {} values where its shape gives {}",
            src.len(),
            dst.len()
        )));
    }
    dst.copy_from_slice(src);
    Ok(())
}

/// Move a tensor into page-aligned storage, releasing the source allocation.
fn aligned_copy(src: Vec<f32>) -> Result<ProjectionStorage, InferenceError> {
    let mut dst = ProjectionStorage::zeroed(src.len())?;
    dst.copy_from_slice(&src);
    Ok(dst)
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
