//! Standard attention buffers, multi-head attention, and in-place attention helpers.
use crate::forward::cpu::{ProjectionWeight, add_bias, matmul_bt, softmax_attention};
#[cfg(target_vendor = "apple")]
use crate::forward::cpu::{sgemm_bt_strided, sgemm_nn_strided};
use crate::lora_hook::{LoraHook, apply_lora_rows};
use lattice_weights::f32_weights::{Tensor1D, Tensor2D};

/// **Unstable**: borrowed weight and bias views of one attention block's four projections.
///
/// Each weight is row-major `[out_features, in_features]` and is applied as `x · Wᵀ + b`. Query,
/// key and value map `hidden_size` to `num_heads * head_dim` (to `num_kv_heads * head_dim` for key
/// and value under grouped-query attention); the output projection maps the concatenated heads back
/// to `hidden_size`.
#[derive(Debug, Clone, Copy)]
pub struct AttentionProjections<'a> {
    pub query_weight: Tensor2D<'a>,
    pub query_bias: Tensor1D<'a>,
    pub key_weight: Tensor2D<'a>,
    pub key_bias: Tensor1D<'a>,
    pub value_weight: Tensor2D<'a>,
    pub value_bias: Tensor1D<'a>,
    pub output_weight: Tensor2D<'a>,
    pub output_bias: Tensor1D<'a>,
}

/// **Unstable**: pre-allocated buffers for multi-head attention computation; field layout may change.
#[derive(Debug, Clone)]
pub struct AttentionBuffers {
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub context: Vec<f32>,
    pub concat: Vec<f32>,
    pub ffn_intermediate: Vec<f32>,
    pub temp: Vec<f32>,

    // Fused Q/K/V projection scratch: `[max_seq_len, 3*hidden_size]`. One
    // `matmul_bt` against the layer's fused QKV weight (built once at load
    // time and threaded in alongside the layer's `AttentionProjections`, see
    // `lattice_inference::model::bert::LayerFusedQkv`) lands Q/K/V here interleaved per
    // row; the result is split into the contiguous `q`/`k`/`v` buffers above
    // before any per-head work, so `apply_lora_rows` can still hand
    // `LoraHook::apply` one row at a time (`x`: one input row, `output`: the
    // corresponding `[hidden_size]` output row) exactly as it does for every
    // other projection.
    qkv: Vec<f32>,

    // Reshape buffers for SIMD matmul in attention scoring and context
    // aggregation.  Allocated once per model lifetime, reused every layer.
    // On Apple systems the strided BLAS path reads Q, K and V in place, so only
    // `scores_head` is used there (#702) and the other four stay empty.
    #[cfg_attr(target_vendor = "apple", allow(dead_code))]
    q_head: Vec<f32>,
    #[cfg_attr(target_vendor = "apple", allow(dead_code))]
    k_head: Vec<f32>,
    // Full-layer V transpose `[hidden_size, max_seq_len]`, computed once per
    // layer instead of once per head; each head's `[head_dim, seq_len]` slice
    // is a contiguous sub-range of this buffer.
    #[cfg_attr(target_vendor = "apple", allow(dead_code))]
    v_all_t: Vec<f32>,
    scores_head: Vec<f32>,
    #[cfg_attr(target_vendor = "apple", allow(dead_code))]
    context_head: Vec<f32>,
}

impl AttentionBuffers {
    /// **Unstable**: allocate buffers for a given model shape.
    pub fn new(
        max_seq_len: usize,
        hidden_size: usize,
        num_heads: usize,
        intermediate_size: usize,
    ) -> Self {
        let head_dim = hidden_size / num_heads;
        Self {
            q: vec![0.0; max_seq_len * hidden_size],
            k: vec![0.0; max_seq_len * hidden_size],
            v: vec![0.0; max_seq_len * hidden_size],
            context: vec![0.0; num_heads * max_seq_len * head_dim],
            concat: vec![0.0; max_seq_len * hidden_size],
            ffn_intermediate: vec![0.0; max_seq_len * intermediate_size],
            temp: vec![0.0; max_seq_len * hidden_size],

            qkv: vec![0.0; max_seq_len * 3 * hidden_size],

            // Per-head reshape buffers for SIMD matmul
            q_head: head_copy_scratch(max_seq_len * head_dim),
            k_head: head_copy_scratch(max_seq_len * head_dim),
            v_all_t: head_copy_scratch(hidden_size * max_seq_len),
            scores_head: vec![0.0; max_seq_len * max_seq_len],
            context_head: head_copy_scratch(max_seq_len * head_dim),
        }
    }

    /// Sum of every scratch buffer's element count. Used by
    /// `crate::attention::flash::estimate_materialized_attention_buffer_bytes`'s
    /// own test to keep that estimate honest against this struct's actual
    /// field set (see PR #678).
    #[cfg(test)]
    pub(crate) fn total_scratch_len(&self) -> usize {
        self.q.len()
            + self.k.len()
            + self.v.len()
            + self.context.len()
            + self.concat.len()
            + self.ffn_intermediate.len()
            + self.temp.len()
            + self.qkv.len()
            + self.q_head.len()
            + self.k_head.len()
            + self.v_all_t.len()
            + self.scores_head.len()
            + self.context_head.len()
    }
}

/// Scratch that only the per-head copy path reads: `len` floats where that path
/// runs, none on Apple systems, where the strided BLAS calls read Q, K and V in place.
fn head_copy_scratch(len: usize) -> Vec<f32> {
    if cfg!(target_vendor = "apple") {
        Vec::new()
    } else {
        vec![0.0; len]
    }
}

/// **Unstable**: compute multi-head self-attention and return the output projection.
pub fn multi_head_attention(
    hidden_states: &[f32],
    projections: &AttentionProjections<'_>,
    attention_mask: &[u32],
    seq_len: usize,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    buffers: &mut AttentionBuffers,
    lora: &dyn LoraHook,
    layer_idx: usize,
) -> Vec<f32> {
    // This wrapper is a test/bench convenience, not the model hot path (see
    // `lattice_inference::model::bert::BertModel::forward_with_hook`, which calls
    // `multi_head_attention_in_place` directly with a fused QKV blob built
    // once at model-load time). Building the fused weight/bias here per call
    // keeps this function's public signature stable across #678 while still
    // exercising the single-fused-matmul code path.
    let fused_qkv_rows: Vec<f32> = projections
        .query_weight
        .data
        .iter()
        .chain(projections.key_weight.data.iter())
        .chain(projections.value_weight.data.iter())
        .copied()
        .collect();
    let fused_qkv_weight =
        ProjectionWeight::from_rows(fused_qkv_rows, 3 * hidden_size, hidden_size);
    let fused_qkv_bias: Vec<f32> = projections
        .query_bias
        .data
        .iter()
        .chain(projections.key_bias.data.iter())
        .chain(projections.value_bias.data.iter())
        .copied()
        .collect();
    multi_head_attention_in_place(
        hidden_states,
        projections,
        &fused_qkv_weight,
        &fused_qkv_bias,
        None,
        attention_mask,
        seq_len,
        hidden_size,
        num_heads,
        head_dim,
        buffers,
        lora,
        layer_idx,
    );
    buffers.temp[..seq_len * hidden_size].to_vec()
}

/// Release-active precondition guard for the bidirectional MHA shape products.
///
/// `multi_head_attention_in_place` previously checked the entry shapes only with
/// `debug_assert!`, so a release build silently accepted a malformed shape. Two
/// hazards follow from that: (1) `hidden_size != num_heads * head_dim` produces a
/// stale concat layout (the per-head copy loops write only `num_heads * head_dim`
/// lanes of each `hidden_size`-wide row, leaving the rest stale before the output
/// projection consumes them); (2) the local products `seq_len * hidden_size`,
/// `num_heads * seq_len * seq_len`, and `num_heads * seq_len * head_dim` are not
/// dominated by the `matmul_bt` boundary guards and could wrap a 64-bit `usize`
/// for an absurd shape, yielding an undersized scratch slice. This asserts the
/// head-layout invariant and that every product is computed before it wraps.
#[inline]
pub(crate) fn assert_standard_no_overflow(
    seq_len: usize,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
) {
    assert!(num_heads > 0, "standard: num_heads must be non-zero");
    assert!(head_dim > 0, "standard: head_dim must be non-zero");
    assert!(
        num_heads.checked_mul(head_dim).is_some(),
        "standard shape overflow: num_heads * head_dim"
    );
    assert_eq!(
        hidden_size,
        num_heads * head_dim,
        "standard: hidden_size must equal num_heads * head_dim"
    );
    assert!(
        seq_len.checked_mul(hidden_size).is_some(),
        "standard shape overflow: seq_len * hidden_size"
    );
    assert!(
        num_heads.checked_mul(seq_len).is_some(),
        "standard shape overflow: num_heads * seq_len"
    );
    let nh_sl = num_heads * seq_len;
    assert!(
        nh_sl.checked_mul(seq_len).is_some(),
        "standard shape overflow: num_heads * seq_len * seq_len"
    );
    assert!(
        nh_sl.checked_mul(head_dim).is_some(),
        "standard shape overflow: num_heads * seq_len * head_dim"
    );
}

/// Internal in-place attention kernel.
///
/// `fused_qkv_weight`/`fused_qkv_bias` are the layer's Q/K/V weight and bias
/// concatenated vertically (`[3*hidden_size, hidden_size]` / `[3*hidden_size]`),
/// built once per layer at model-load time and threaded in alongside
/// `projections`, whose output projection this kernel applies. The weight is a
/// [`ProjectionWeight`], so it is already in the layout the platform's matrix
/// multiply reads fastest. `output_weight`, when given, is the same
/// `[hidden_size, hidden_size]` output weight as `projections.output_weight`,
/// held as a [`ProjectionWeight`], and is used in its place.
#[allow(clippy::too_many_arguments)]
pub(crate) fn multi_head_attention_in_place(
    hidden_states: &[f32],
    projections: &AttentionProjections<'_>,
    fused_qkv_weight: &ProjectionWeight,
    fused_qkv_bias: &[f32],
    output_weight: Option<&ProjectionWeight>,
    attention_mask: &[u32],
    seq_len: usize,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    buffers: &mut AttentionBuffers,
    lora: &dyn LoraHook,
    layer_idx: usize,
) {
    assert_standard_no_overflow(seq_len, hidden_size, num_heads, head_dim);
    assert_eq!(
        hidden_states.len(),
        seq_len * hidden_size,
        "standard: hidden_states length must equal seq_len * hidden_size"
    );
    assert_eq!(
        attention_mask.len(),
        seq_len,
        "standard: attention_mask length must equal seq_len"
    );

    let used_hidden = seq_len * hidden_size;

    assert_fused_qkv_shape(fused_qkv_weight, hidden_size);

    // Fused Q/K/V projection (#674): one product against the layer's
    // [3*hidden, hidden] fused weight, instead of three separate [hidden,
    // hidden] projections. The interleaved [seq_len, 3*hidden] result is then
    // split into the plain contiguous q/k/v buffers below in one pass so each
    // projected row can be passed to LoraHook::apply as a contiguous slice.
    {
        let AttentionBuffers { qkv, q, k, v, .. } = &mut *buffers;
        let qkv = &mut qkv[..seq_len * 3 * hidden_size];
        fused_qkv_weight.matmul(hidden_states, qkv, seq_len);
        add_bias(qkv, fused_qkv_bias, 3 * hidden_size);

        for i in 0..seq_len {
            let src = i * 3 * hidden_size;
            q[i * hidden_size..(i + 1) * hidden_size].copy_from_slice(&qkv[src..src + hidden_size]);
            k[i * hidden_size..(i + 1) * hidden_size]
                .copy_from_slice(&qkv[src + hidden_size..src + 2 * hidden_size]);
            v[i * hidden_size..(i + 1) * hidden_size]
                .copy_from_slice(&qkv[src + 2 * hidden_size..src + 3 * hidden_size]);
        }
    }
    apply_lora_rows(
        lora,
        layer_idx,
        "query",
        hidden_states,
        &mut buffers.q[..used_hidden],
        hidden_size,
        hidden_size,
    );
    apply_lora_rows(
        lora,
        layer_idx,
        "key",
        hidden_states,
        &mut buffers.k[..used_hidden],
        hidden_size,
        hidden_size,
    );
    apply_lora_rows(
        lora,
        layer_idx,
        "value",
        hidden_states,
        &mut buffers.v[..used_hidden],
        hidden_size,
        hidden_size,
    );

    let scale = 1.0 / (head_dim as f32).sqrt();

    // Transpose V once per layer (#673 acceptable-minimum): a single
    // [hidden_size, seq_len] transpose instead of `num_heads` separate
    // [head_dim, seq_len] transposes. Total elements moved is identical
    // (hidden_size * seq_len either way); this removes the per-head loop
    // setup/dispatch overhead and gives each head a contiguous sub-range of
    // one buffer instead of re-deriving it per head. On Apple systems the strided BLAS
    // calls below read V in place, so no transpose is made (#702).
    #[cfg(not(target_vendor = "apple"))]
    {
        let AttentionBuffers { v, v_all_t, .. } = &mut *buffers;
        let v_all_t = &mut v_all_t[..hidden_size * seq_len];
        for i in 0..seq_len {
            let row_start = i * hidden_size;
            for d in 0..hidden_size {
                v_all_t[d * seq_len + i] = v[row_start + d];
            }
        }
    }

    // Per-head score/softmax/context, the same fusion the packed batch path
    // uses (#1480): one head's scores are computed, scaled, masked, softmaxed
    // and multiplied by V before the next head starts, so a single
    // `[seq_len, seq_len]` scratch is live instead of `num_heads` of them, and
    // each Q*K^T product lands in that reused scratch. Every element sees the
    // same operations in the same order as the all-heads version:
    // `softmax_attention` works per row with no cross-head coupling, so a
    // one-head call over this scratch matches that head's rows of a
    // `num_heads` call.
    //
    // Q and K are stored as [seq_len, hidden_size] with heads interleaved and
    // are reshaped per head into contiguous [seq_len, head_dim] buffers.
    // matmul_bt computes A @ B^T, so v_all_t's per-head slice (transposed
    // above) serves directly as B, giving scores @ V_head, which is written
    // into `concat`'s interleaved position (#673).
    {
        // BERT normally passes just the real prefix. Finding a zero also
        // guarantees a nonempty mask before splitting the scores into rows.
        let mask_has_zero = attention_mask.contains(&0);
        #[cfg(target_vendor = "apple")]
        let AttentionBuffers {
            q,
            k,
            v,
            scores_head,
            concat,
            ..
        } = &mut *buffers;
        #[cfg(not(target_vendor = "apple"))]
        let AttentionBuffers {
            q,
            k,
            q_head,
            k_head,
            v_all_t,
            scores_head,
            context_head,
            concat,
            ..
        } = &mut *buffers;
        let q = &q[..used_hidden];
        let k = &k[..used_hidden];
        #[cfg(target_vendor = "apple")]
        let v = &v[..used_hidden];
        #[cfg(not(target_vendor = "apple"))]
        let q_head = &mut q_head[..seq_len * head_dim];
        #[cfg(not(target_vendor = "apple"))]
        let k_head = &mut k_head[..seq_len * head_dim];
        let scores_head = &mut scores_head[..seq_len * seq_len];
        #[cfg(not(target_vendor = "apple"))]
        let context_head = &mut context_head[..seq_len * head_dim];
        let concat = &mut concat[..used_hidden];
        for h in 0..num_heads {
            let head_offset = h * head_dim;

            // On Apple systems, Q and K are read in place at stride `hidden_size`, so the
            // per-head copies are not made (#702).
            #[cfg(target_vendor = "apple")]
            // SAFETY: `q` and `k` hold `seq_len` rows of `hidden_size` floats and
            // `head_offset + head_dim <= hidden_size`, so each head block covers
            // `seq_len` rows of `head_dim` floats inside them. `scores_head` holds
            // exactly `seq_len * seq_len` floats.
            unsafe {
                sgemm_bt_strided(
                    q.as_ptr().add(head_offset),
                    hidden_size,
                    k.as_ptr().add(head_offset),
                    hidden_size,
                    scores_head.as_mut_ptr(),
                    seq_len,
                    seq_len,
                    seq_len,
                    head_dim,
                );
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                for i in 0..seq_len {
                    let src = i * hidden_size + head_offset;
                    let dst = i * head_dim;
                    q_head[dst..dst + head_dim].copy_from_slice(&q[src..src + head_dim]);
                    k_head[dst..dst + head_dim].copy_from_slice(&k[src..src + head_dim]);
                }

                matmul_bt(q_head, k_head, scores_head, seq_len, head_dim, seq_len);
            }
            for score in scores_head.iter_mut() {
                *score *= scale;
            }
            if mask_has_zero {
                for row in scores_head.chunks_exact_mut(seq_len) {
                    for (score, &key) in row.iter_mut().zip(attention_mask) {
                        if key == 0 {
                            // A finite sentinel can beat a valid logit (#361).
                            // Softmax zeros a row of negative infinities.
                            *score = f32::NEG_INFINITY;
                        }
                    }
                }
            }
            softmax_attention(scores_head, seq_len, 1);

            // On Apple systems, V is read in place and the head's context is written
            // straight into its columns of `concat`.
            #[cfg(target_vendor = "apple")]
            // SAFETY: `scores_head` is `[seq_len, seq_len]`; `v` and `concat` hold
            // `seq_len` rows of `hidden_size` floats, and the head's columns
            // `head_offset..head_offset + head_dim` lie inside every row.
            unsafe {
                sgemm_nn_strided(
                    scores_head.as_ptr(),
                    seq_len,
                    v.as_ptr().add(head_offset),
                    hidden_size,
                    concat.as_mut_ptr().add(head_offset),
                    hidden_size,
                    seq_len,
                    head_dim,
                    seq_len,
                );
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                let v_head_t = &v_all_t[head_offset * seq_len..(head_offset + head_dim) * seq_len];
                matmul_bt(
                    scores_head,
                    v_head_t,
                    context_head,
                    seq_len,
                    seq_len,
                    head_dim,
                );

                for i in 0..seq_len {
                    let dst = i * hidden_size + head_offset;
                    concat[dst..dst + head_dim]
                        .copy_from_slice(&context_head[i * head_dim..(i + 1) * head_dim]);
                }
            }
        }
    }

    {
        let concat = &buffers.concat[..used_hidden];
        let output = &mut buffers.temp[..used_hidden];
        project_output(
            concat,
            projections,
            output_weight,
            output,
            seq_len,
            hidden_size,
        );
        add_bias(output, projections.output_bias.data, hidden_size);
        apply_lora_rows(
            lora,
            layer_idx,
            "attn_output",
            concat,
            output,
            hidden_size,
            hidden_size,
        );
    }
}

/// `output = concat · Woᵀ` over `rows` rows, from `output_weight` when given and from
/// `projections.output_weight` otherwise.
fn project_output(
    concat: &[f32],
    projections: &AttentionProjections<'_>,
    output_weight: Option<&ProjectionWeight>,
    output: &mut [f32],
    rows: usize,
    hidden_size: usize,
) {
    match output_weight {
        Some(weight) => {
            assert_eq!(
                (weight.out_features(), weight.in_features()),
                (hidden_size, hidden_size),
                "standard: output weight must be [hidden_size, hidden_size]"
            );
            weight.matmul_or_rows(projections.output_weight.data, concat, output, rows);
        }
        None => matmul_bt(
            concat,
            projections.output_weight.data,
            output,
            rows,
            hidden_size,
            hidden_size,
        ),
    }
}

fn assert_fused_qkv_shape(fused_qkv_weight: &ProjectionWeight, hidden_size: usize) {
    assert_eq!(
        (
            fused_qkv_weight.out_features(),
            fused_qkv_weight.in_features()
        ),
        (3 * hidden_size, hidden_size),
        "standard: fused QKV weight must be [3 * hidden_size, hidden_size]"
    );
}

pub(crate) struct BatchedHeadScratch<'a> {
    // On Apple systems the strided BLAS path reads Q, K and V in place, so only the
    // score scratch is used there.
    #[cfg_attr(target_vendor = "apple", allow(dead_code))]
    pub(crate) q_head: &'a mut [f32],
    #[cfg_attr(target_vendor = "apple", allow(dead_code))]
    pub(crate) k_head: &'a mut [f32],
    #[cfg_attr(target_vendor = "apple", allow(dead_code))]
    pub(crate) v_all_t: &'a mut [f32],
    pub(crate) scores_head: &'a mut [f32],
    #[cfg_attr(target_vendor = "apple", allow(dead_code))]
    pub(crate) context_head: &'a mut [f32],
}

fn apply_lora_fused_qkv_rows(
    lora: &dyn LoraHook,
    layer_idx: usize,
    hidden_states: &[f32],
    qkv: &mut [f32],
    hidden_size: usize,
) {
    // The hook sees consecutive H-wide outputs of the same projection in token order.
    for (plane, module) in ["query", "key", "value"].into_iter().enumerate() {
        if lora.is_active(layer_idx, module) {
            let rows = qkv.chunks_exact_mut(hidden_size).skip(plane).step_by(3);
            for (input, output) in hidden_states.chunks_exact(hidden_size).zip(rows) {
                lora.apply(layer_idx, module, input, output);
            }
        }
    }
}

/// Fused batched multi-head attention for a packed (padding-free) `[total, hidden]`
/// tensor (#677).
///
/// This is the batch analogue of [`multi_head_attention_in_place`]: it fuses the
/// position-wise Q/K/V and output projections into single matrix-multiply calls over
/// every row of the packed batch (bigger GEMMs, fewer BLAS/SIMD dispatches), while the
/// O(seq_len^2) score/softmax/context step -- which cannot be flattened across
/// sequences without letting one sequence's tokens attend into another sequence --
/// runs per-sequence, serially.
///
/// `hidden_states` is the packed `[total, hidden_size]` tensor: sequence `b` occupies
/// rows `cu_seqlens[b]..cu_seqlens[b+1]`, with no padding rows anywhere in between.
/// `cu_seqlens` has `batch + 1` entries (`cu_seqlens[0] == 0`,
/// `cu_seqlens[batch] == total`), the standard varlen cumulative-offset index. There
/// is no `attention_mask` parameter: every packed row is a real token, so there is
/// nothing to mask -- the structural `-inf` masking `multi_head_attention_in_place`
/// needs for its padded single-sequence case does not apply here.
///
/// This loop is deliberately **not** parallelized with rayon/std::thread, even
/// though each sequence's slice is independent. On Apple systems, `matmul_bt` dispatches to
/// Apple Accelerate (`forward/cpu/blas.rs`), which already runs GEMM across its own
/// multi-threaded AMX worker pool -- including at small M. Wrapping this per-sequence
/// loop in an outer parallel iterator nests a second thread pool on top of that one:
/// measured A/B on this crate's own bench harness, batch=64, all-MiniLM-L6-v2, showed
/// the rayon-parallel version at ~870-900 texts/s versus ~1225-1370 texts/s serial --
/// oversubscription made it slower, not faster, confirming the fused GEMM calls
/// (bigger M) are the actual lever, not manual threading on top of them. Only the
/// non-Accelerate fallback kernels (non-Apple, or the hand-rolled SIMD path) and
/// non-GEMM position-wise ops would be candidates for added threading, and only if a
/// fresh A/B on that specific backend shows a win -- do not assume this decision
/// carries over to a different dispatch path without re-measuring.
///
/// `output` receives the same output-projection result that
/// `multi_head_attention_in_place` writes into `buffers.temp` (bias-added,
/// LoRA-applied); callers add the residual and run `layer_norm` themselves, exactly
/// as the single-sequence path does. `output_weight` is used as there.
pub(crate) fn multi_head_attention_batched_inner(
    hidden_states: &[f32],
    projections: &AttentionProjections<'_>,
    fused_qkv_weight: &ProjectionWeight,
    fused_qkv_bias: &[f32],
    output_weight: Option<&ProjectionWeight>,
    cu_seqlens: &[usize],
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    qkv: &mut [f32],
    concat: &mut [f32],
    output: &mut [f32],
    lora: &dyn LoraHook,
    layer_idx: usize,
    head_scratch: BatchedHeadScratch<'_>,
) {
    assert!(
        cu_seqlens.len() >= 2,
        "standard: cu_seqlens must have at least 2 entries (batch + 1)"
    );
    assert_eq!(cu_seqlens[0], 0, "standard: cu_seqlens must start at 0");
    let batch = cu_seqlens.len() - 1;
    let total = cu_seqlens[batch];
    assert!(num_heads > 0, "standard: num_heads must be non-zero");
    assert!(head_dim > 0, "standard: head_dim must be non-zero");
    assert_eq!(
        hidden_size,
        num_heads * head_dim,
        "standard: hidden_size must equal num_heads * head_dim"
    );
    assert!(
        total.checked_mul(hidden_size).is_some(),
        "standard: total * hidden_size overflow"
    );
    let used_hidden = total * hidden_size;
    assert_eq!(
        hidden_states.len(),
        used_hidden,
        "standard: hidden_states length must equal total * hidden_size"
    );
    assert!(
        concat.len() >= used_hidden,
        "standard: concat scratch too small"
    );
    assert!(
        output.len() >= used_hidden,
        "standard: output scratch too small"
    );
    assert!(
        hidden_size <= usize::MAX / 3 && used_hidden <= qkv.len() / 3,
        "standard: qkv scratch too small"
    );

    // One fused projection across the packed batch (#674). Each H-wide
    // projection remains contiguous per row even at a stride of 3H.
    assert_fused_qkv_shape(fused_qkv_weight, hidden_size);
    let row_width = 3 * hidden_size;
    let qkv = &mut qkv[..used_hidden * 3];
    fused_qkv_weight.matmul(hidden_states, qkv, total);
    add_bias(qkv, fused_qkv_bias, row_width);

    apply_lora_fused_qkv_rows(lora, layer_idx, hidden_states, qkv, hidden_size);

    let scale = 1.0 / (head_dim as f32).sqrt();
    let concat = &mut concat[..used_hidden];

    // Per-sequence score/softmax/context. This loop runs serially, one sequence
    // at a time; each `cu_seqlens[b]..cu_seqlens[b+1]` region of `concat` is
    // written by exactly one iteration, over disjoint slices of the shared
    // read-only fused QKV rows. Every row in a sequence's region is real
    // (packing removed padding entirely), so there is no mask to apply here.
    for b in 0..batch {
        let start = cu_seqlens[b];
        let end = cu_seqlens[b + 1];
        assert!(
            end >= start,
            "standard: cu_seqlens must be non-decreasing (segment {b})"
        );
        let seq_len = end - start;
        if seq_len == 0 {
            continue;
        }
        // Per-sequence overflow guard: hidden_size == num_heads * head_dim and
        // seq_len * hidden_size fit a usize. The score scratch below is now a
        // single head's [seq_len, seq_len] matrix rather than the full
        // [num_heads, seq_len, seq_len] buffer (#1480), but `num_heads >= 1`
        // means `num_heads * seq_len * seq_len` not overflowing (checked here)
        // still dominates the single-head `seq_len * seq_len` product.
        assert_standard_no_overflow(seq_len, hidden_size, num_heads, head_dim);

        let row_start = start * hidden_size;
        let fused = &qkv[start * row_width..end * row_width];
        let concat_b = &mut concat[row_start..row_start + seq_len * hidden_size];

        let scores_head = &mut head_scratch.scores_head[..seq_len * seq_len];
        #[cfg(not(target_vendor = "apple"))]
        let q_head = &mut head_scratch.q_head[..seq_len * head_dim];
        #[cfg(not(target_vendor = "apple"))]
        let k_head = &mut head_scratch.k_head[..seq_len * head_dim];
        #[cfg(not(target_vendor = "apple"))]
        let v_all_t = &mut head_scratch.v_all_t[..hidden_size * seq_len];
        #[cfg(not(target_vendor = "apple"))]
        let context_head = &mut head_scratch.context_head[..seq_len * head_dim];

        // Transpose V once for this sequence (#673 acceptable-minimum), ahead
        // of the fused per-head loop below: one [hidden_size, seq_len]
        // transpose instead of `num_heads` separate [head_dim, seq_len]
        // transposes; identical element count moved, one loop instead of
        // `num_heads` smaller loops. Moving it ahead of the head loop doesn't
        // change what it computes: it reads only from the V slice and writes only to
        // `v_all_t`, independent of `scores_head`. On Apple systems the strided BLAS
        // calls below read V in place, so no transpose is made (#702).
        #[cfg(not(target_vendor = "apple"))]
        for (i, row) in fused.chunks_exact(row_width).enumerate() {
            for (d, &value) in row[2 * hidden_size..].iter().enumerate() {
                v_all_t[d * seq_len + i] = value;
            }
        }

        // Fused per-head score/softmax/context (#1480): compute one head's
        // scores, scale, softmax, and context aggregation before moving on to
        // the next head, so only one `[seq_len, seq_len]` matrix is live at a
        // time instead of `num_heads` of them. The scale multiply keeps the
        // same op order as before fusion (matmul_bt, then `score * scale`
        // elementwise), and `softmax_attention` is called with `num_heads=1`
        // over this head's own scratch, which is bit-identical to the row
        // range that head occupied inside the old `[num_heads, seq_len,
        // seq_len]` buffer: `softmax_attention` operates per-row within a
        // head with no cross-head coupling (`forward/cpu/softmax.rs`'s
        // scalar, NEON, and AVX2 paths all index rows as
        // `(h * seq_len + s) * seq_len`, so head 0 of a 1-head call reads
        // exactly the row range head `h` occupied before). No masking: every
        // row in this sequence's packed region is real, so softmax runs over
        // the raw scaled scores directly (still through the same fail-closed
        // `softmax_attention` kernel as every other path).
        for h in 0..num_heads {
            let head_offset = h * head_dim;

            // On Apple systems, Q and K are read in place from the fused rows (stride 3H),
            // so the per-head copies are not made (#702).
            #[cfg(target_vendor = "apple")]
            // SAFETY: `fused` holds `seq_len` rows of `row_width = 3 * hidden_size`
            // floats, and `head_offset + head_dim <= hidden_size`, so the Q block
            // (column `head_offset`) and the K block (column `hidden_size +
            // head_offset`) each cover `seq_len` rows of `head_dim` floats inside
            // `fused`. `scores_head` holds exactly `seq_len * seq_len` floats.
            unsafe {
                sgemm_bt_strided(
                    fused.as_ptr().add(head_offset),
                    row_width,
                    fused.as_ptr().add(hidden_size + head_offset),
                    row_width,
                    scores_head.as_mut_ptr(),
                    seq_len,
                    seq_len,
                    seq_len,
                    head_dim,
                );
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                for (i, row) in fused.chunks_exact(row_width).enumerate() {
                    let dst = i * head_dim..(i + 1) * head_dim;
                    let src = head_offset..head_offset + head_dim;
                    q_head[dst.clone()].copy_from_slice(&row[src.clone()]);
                    k_head[dst].copy_from_slice(&row[hidden_size..][src]);
                }

                matmul_bt(
                    &q_head[..seq_len * head_dim],
                    &k_head[..seq_len * head_dim],
                    &mut scores_head[..seq_len * seq_len],
                    seq_len,
                    head_dim,
                    seq_len,
                );
            }
            for score in scores_head[..seq_len * seq_len].iter_mut() {
                *score *= scale;
            }

            softmax_attention(&mut scores_head[..seq_len * seq_len], seq_len, 1);

            // On Apple systems, V is read in place from the fused rows and the head's
            // context is written straight into its columns of `concat_b`.
            #[cfg(target_vendor = "apple")]
            // SAFETY: `scores_head` is `[seq_len, seq_len]`; the V block at column
            // `2 * hidden_size + head_offset` covers `seq_len` rows of `head_dim`
            // floats inside `fused` at stride `row_width`; `concat_b` holds
            // `seq_len * hidden_size` floats, and the head's columns `head_offset..
            // head_offset + head_dim` lie inside every row at stride `hidden_size`.
            unsafe {
                sgemm_nn_strided(
                    scores_head.as_ptr(),
                    seq_len,
                    fused.as_ptr().add(2 * hidden_size + head_offset),
                    row_width,
                    concat_b.as_mut_ptr().add(head_offset),
                    hidden_size,
                    seq_len,
                    head_dim,
                    seq_len,
                );
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                let v_head_t = &v_all_t[head_offset * seq_len..(head_offset + head_dim) * seq_len];
                matmul_bt(
                    &scores_head[..seq_len * seq_len],
                    v_head_t,
                    &mut context_head[..seq_len * head_dim],
                    seq_len,
                    seq_len,
                    head_dim,
                );

                for i in 0..seq_len {
                    let dst = i * hidden_size + head_offset;
                    concat_b[dst..dst + head_dim]
                        .copy_from_slice(&context_head[i * head_dim..(i + 1) * head_dim]);
                }
            }
        }
    }

    // Fused output projection: one matmul_bt call across every row in the batch.
    let concat = &concat[..used_hidden];
    let output = &mut output[..used_hidden];
    project_output(
        concat,
        projections,
        output_weight,
        output,
        total,
        hidden_size,
    );
    add_bias(output, projections.output_bias.data, hidden_size);
    apply_lora_rows(
        lora,
        layer_idx,
        "attn_output",
        concat,
        output,
        hidden_size,
        hidden_size,
    );
}

// -----------------------------------------------------------------------
// Bench-only support module
// -----------------------------------------------------------------------

/// Bench-only path to the packed kernel. The implementation stays behind
/// the same hidden bridge that BERT uses outside `bench-internals` builds.
#[cfg(feature = "bench-internals")]
pub mod bench_support {
    pub use crate::__internal::multi_head_attention_batched_fused_qkv as multi_head_attention_batched;
}

#[cfg(test)]
mod tests;
