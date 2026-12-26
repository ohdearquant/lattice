//! Q8-weight forward pass for Qwen3.5-2B.
//!
//! This module mirrors `qwen35_model::forward_step` and `gated_delta_net_fused::gated_delta_net_step_fused`
//! but uses `Q8ModelWeights` (per-row symmetric INT8 quantized) for all large projection matrices.
//! Activations, norms, and recurrent state remain in `f32`.
//!
//! The purpose is to quarter memory usage for weight-bound inference while preserving acceptable
//! numerical accuracy. The i8->f32 dequantization + Accelerate BLAS path in `matmul_bt_q8`
//! provides near-AMX throughput on Apple Silicon with 4x memory savings.

use crate::attention::gdn::{GatedDeltaNetState, sigmoid, softplus};
use crate::attention::gdn_fused::{
    GatedDeltaNetFusedScratch, conv1d_silu_fused, simd_decay_and_rank1_update, simd_gated_rms_norm,
    simd_l2_normalize, simd_matvec_transpose,
};
use crate::decoder::standalone_cpu::{StandaloneWeights, generate_with_trace, require_tied_head};
use crate::generation::{GenerateConfig, GenerateOutput};
use crate::model::qwen35::Qwen35Model;
use crate::model::qwen35::{ForwardScratch, KvCache, qwen35_rms_norm};
use crate::weights::q8_weights::{
    Q8AttentionWeights, Q8CommonLayerWeights, Q8FullAttentionLayerWeights, Q8GatedDeltaNetWeights,
    Q8MatmulScratch, Q8ModelWeights, matmul_bt_q8_with_scratch,
};
use lattice_arch::qwen35_config::Qwen35Config;
use lattice_compute::forward::cpu::{elementwise_mul, matmul_bt, silu_inplace};
use lattice_compute::rope::RopeTable;
use lattice_tokenizer::bpe::BpeTokenizer;

// ---------------------------------------------------------------------------
// Public conversion entry point
// ---------------------------------------------------------------------------

/// **Unstable**: quantize Qwen35Model weights to Q8; quantization scheme may change.
///
/// Quantize all model weights from a loaded `Qwen35Model` into Q8 representation.
///
/// The embedding table and final norm remain f32 (embedding is tied to the LM head,
/// norms are numerically sensitive). All large projection matrices are quantized
/// per-row symmetric INT8.
///
/// Returns `InferenceError::UnsupportedModel` for MoE layers or a separate output head.
pub fn quantize_from_model(
    model: &Qwen35Model,
) -> Result<Q8ModelWeights, lattice_inference_core::InferenceError> {
    require_tied_head(model.config.tie_word_embeddings && model.weights.lm_head.is_none())?;
    crate::weights::q8_weights::quantize_model_weights(&model.weights, &model.config)
}

// ---------------------------------------------------------------------------
// GatedDeltaNet step (Q8 weights)
// ---------------------------------------------------------------------------

/// **Unstable**: Q8-weight GatedDeltaNet step; kernel interface evolving with quantization strategy.
///
/// Process a single token through the GatedDeltaNet layer using Q8 weight matrices.
///
/// Numerically equivalent to `gated_delta_net_step_fused` within Q8 quantization tolerance.
/// All five large projections (in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj) use
/// `matmul_bt_q8`. Small vectors (a_log, dt_bias, conv1d_weight, norm_weight) remain f32.
///
/// `input`: hidden state `[hidden_size]`
/// `state`: mutable recurrent state for this layer
/// `weights`: layer weights with Q8 projection matrices
/// `cfg`: model config
/// `scratch`: reusable fused scratch buffers
/// `output`: output buffer `[hidden_size]`, written in-place
#[inline]
pub fn gated_delta_net_step_fused_q8(
    input: &[f32],
    state: &mut GatedDeltaNetState,
    weights: &Q8GatedDeltaNetWeights,
    cfg: &Qwen35Config,
    scratch: &mut GatedDeltaNetFusedScratch,
    output: &mut [f32],
) {
    gated_delta_net_step_fused_q8_with_scratch(
        input,
        state,
        weights,
        cfg,
        scratch,
        output,
        &mut Q8MatmulScratch::default(),
    );
}

fn gated_delta_net_step_fused_q8_with_scratch(
    input: &[f32],
    state: &mut GatedDeltaNetState,
    weights: &Q8GatedDeltaNetWeights,
    cfg: &Qwen35Config,
    scratch: &mut GatedDeltaNetFusedScratch,
    output: &mut [f32],
    q8_scratch: &mut Q8MatmulScratch,
) {
    let hidden = cfg.hidden_size;
    let num_heads = cfg.linear_num_key_heads;
    let value_heads = cfg.linear_num_value_heads();
    let ratio = value_heads / num_heads;
    let key_dim = cfg.linear_key_head_dim;
    let value_dim = cfg.linear_value_head_dim;
    let qkv_dim = cfg.linear_qkv_dim();
    let output_dim = cfg.linear_output_dim();
    let kernel_size = cfg.linear_conv_kernel_dim;

    debug_assert_eq!(
        value_heads % num_heads,
        0,
        "value_heads must be divisible by key_heads"
    );
    debug_assert!(input.len() >= hidden);
    debug_assert!(output.len() >= hidden);

    scratch.ensure_capacity(qkv_dim, output_dim, value_heads, key_dim, value_dim);

    // 1. Projections (Q8 weights)
    matmul_bt_q8_with_scratch(
        input,
        &weights.in_proj_qkv,
        &mut scratch.qkv_proj[..qkv_dim],
        1,
        hidden,
        qkv_dim,
        q8_scratch,
    );

    matmul_bt_q8_with_scratch(
        input,
        &weights.in_proj_z,
        &mut scratch.z_proj[..output_dim],
        1,
        hidden,
        output_dim,
        q8_scratch,
    );

    matmul_bt_q8_with_scratch(
        input,
        &weights.in_proj_b,
        &mut scratch.beta_proj[..value_heads],
        1,
        hidden,
        value_heads,
        q8_scratch,
    );

    matmul_bt_q8_with_scratch(
        input,
        &weights.in_proj_a,
        &mut scratch.alpha_proj[..value_heads],
        1,
        hidden,
        value_heads,
        q8_scratch,
    );

    // sigmoid(beta)
    for b in &mut scratch.beta_proj[..value_heads] {
        *b = sigmoid(*b);
    }

    // 2. Fused conv1d + SiLU (f32 conv weights)
    conv1d_silu_fused(
        &scratch.qkv_proj[..qkv_dim],
        &mut state.conv_buffer,
        &weights.conv1d_weight,
        &mut scratch.conv_output[..qkv_dim],
        qkv_dim,
        kernel_size,
    );

    // 3-7. Per-head processing
    let q_total = num_heads * key_dim;
    let k_total = num_heads * key_dim;
    let v_offset = q_total + k_total;
    let scale = 1.0 / (key_dim as f32).sqrt();

    for h in 0..value_heads {
        let k_head = h / ratio;
        let q_start = k_head * key_dim;
        let k_start = q_total + k_head * key_dim;
        let v_start = v_offset + h * value_dim;

        scratch.q_head[..key_dim].copy_from_slice(&scratch.conv_output[q_start..q_start + key_dim]);
        scratch.k_head[..key_dim].copy_from_slice(&scratch.conv_output[k_start..k_start + key_dim]);
        let v = &scratch.conv_output[v_start..v_start + value_dim];

        // L2-normalize Q and K (SIMD-accelerated)
        simd_l2_normalize(&mut scratch.q_head[..key_dim]);
        simd_l2_normalize(&mut scratch.k_head[..key_dim]);

        // Decay gate (f32 weights: a_log, dt_bias). Clamp `a_log.exp()` to finite:
        // it overflows to +inf for a_log > ~88, and `inf * softplus(very_negative)=0.0`
        // is NaN that poisons the recurrent state. Mirrors gdn_fused::compute_decay_gate
        // (#314) — the inlined Q8 copy must keep the same clamp.
        let a = weights.a_log[h].exp().min(f32::MAX);
        let sp = softplus(scratch.alpha_proj[h] + weights.dt_bias[h]);
        let g = (-a * sp).exp();

        let s_offset = h * key_dim * value_dim;
        let s = &mut state.s_matrices[s_offset..s_offset + key_dim * value_dim];

        // Delta: (v - g * kv_mem) * beta
        let beta_h = scratch.beta_proj[h];
        if g == 0.0 {
            // A zero decay retrieves nothing from the decayed state. Skipping the
            // product keeps an overflowing S^T @ k from turning 0 * inf into NaN.
            for (d, &vj) in scratch.delta[..value_dim].iter_mut().zip(&v[..value_dim]) {
                *d = vj * beta_h;
            }
        } else {
            // Retrieve: kv_mem = S^T @ k (SIMD-accelerated)
            simd_matvec_transpose(
                s,
                &scratch.k_head[..key_dim],
                &mut scratch.kv_mem[..value_dim],
                key_dim,
                value_dim,
            );
            for ((d, &vj), &mem) in scratch.delta[..value_dim]
                .iter_mut()
                .zip(&v[..value_dim])
                .zip(&scratch.kv_mem[..value_dim])
            {
                *d = (vj - mem * g) * beta_h;
            }
        }

        // Fused decay + rank-1 update: S = g*S + outer(k, delta) (SIMD-accelerated)
        simd_decay_and_rank1_update(
            s,
            &scratch.k_head[..key_dim],
            &scratch.delta[..value_dim],
            g,
            key_dim,
            value_dim,
        );

        // Output: o = S^T @ q / sqrt(key_dim) (SIMD-accelerated)
        let out_start = h * value_dim;
        let out_head = &mut scratch.output_heads[out_start..out_start + value_dim];
        simd_matvec_transpose(s, &scratch.q_head[..key_dim], out_head, key_dim, value_dim);
        for val in out_head.iter_mut() {
            *val *= scale;
        }
    }

    // 8. Gated RMSNorm + output projection
    let gamma = &weights.norm_weight[..value_dim];
    debug_assert_eq!(gamma.len(), value_dim);

    for h in 0..value_heads {
        let start = h * value_dim;
        let end = start + value_dim;
        simd_gated_rms_norm(
            &scratch.output_heads[start..end],
            &scratch.z_proj[start..end],
            gamma,
            &mut scratch.gated_norm_buf[start..end],
            cfg.rms_norm_eps,
        );
    }

    // Output projection (Q8 weights)
    matmul_bt_q8_with_scratch(
        &scratch.gated_norm_buf[..output_dim],
        &weights.out_proj,
        &mut output[..hidden],
        1,
        output_dim,
        hidden,
        q8_scratch,
    );
}

// ---------------------------------------------------------------------------
// Full attention step (Q8 weights)
// ---------------------------------------------------------------------------

/// Full GQA attention for a single token using Q8 weight matrices.
///
/// Input is read from `scratch.attn_out[..hidden]`, output written back to
/// `scratch.attn_out[..hidden]`.
#[cfg(test)]
fn full_attention_step_q8(
    weights: &Q8FullAttentionLayerWeights,
    cache_idx: usize,
    position: usize,
    kv_cache: &mut KvCache,
    scratch: &mut ForwardScratch,
    cfg: &Qwen35Config,
    rope: &RopeTable,
    hidden: usize,
) {
    full_attention_step_q8_with_scratch(
        weights,
        cache_idx,
        position,
        kv_cache,
        scratch,
        cfg,
        rope,
        hidden,
        &mut Q8MatmulScratch::default(),
    );
}

fn full_attention_step_q8_with_scratch(
    weights: &Q8FullAttentionLayerWeights,
    cache_idx: usize,
    position: usize,
    kv_cache: &mut KvCache,
    scratch: &mut ForwardScratch,
    cfg: &Qwen35Config,
    rope: &RopeTable,
    hidden: usize,
    q8_scratch: &mut Q8MatmulScratch,
) {
    // Read input from attn_out (where caller placed it). Scoped destructure so
    // the `attn_out` read and `input_tmp` write borrow disjoint fields instead
    // of aliasing through `scratch` — avoids a fresh-Vec clone (#416).
    {
        let ForwardScratch {
            attn_out,
            input_tmp,
            ..
        } = scratch;
        let src = &attn_out[..hidden];
        input_tmp[..hidden].copy_from_slice(src);
    }
    let q_dim = cfg.full_q_dim();
    let kv_dim = cfg.full_kv_dim();
    let head_dim = cfg.head_dim;
    let num_q_heads = cfg.num_attention_heads;
    let num_kv_heads = cfg.num_key_value_heads;
    let rope_dim = cfg.rope_dim();

    // Q projection produces [Q, gate] interleaved per head:
    // view(num_heads, head_dim*2) -> chunk(2) -> Q[num_heads, head_dim], gate[num_heads, head_dim]
    let q_proj_dim = 2 * q_dim;
    {
        let ForwardScratch {
            input_tmp,
            q_and_gate,
            ..
        } = scratch;
        matmul_bt_q8_with_scratch(
            &input_tmp[..hidden],
            &weights.q_proj,
            &mut q_and_gate[..q_proj_dim],
            1,
            hidden,
            q_proj_dim,
            q8_scratch,
        );
    }
    // Scatter per-head: each head has [Q_h, gate_h] of size head_dim*2. The
    // block above ends before this call so `split_q_and_gate` can take `&mut self`.
    scratch.split_q_and_gate(num_q_heads, head_dim);
    {
        let ForwardScratch {
            input_tmp, k_buf, ..
        } = scratch;
        matmul_bt_q8_with_scratch(
            &input_tmp[..hidden],
            &weights.k_proj,
            &mut k_buf[..kv_dim],
            1,
            hidden,
            kv_dim,
            q8_scratch,
        );
    }
    {
        let ForwardScratch {
            input_tmp, v_buf, ..
        } = scratch;
        matmul_bt_q8_with_scratch(
            &input_tmp[..hidden],
            &weights.v_proj,
            &mut v_buf[..kv_dim],
            1,
            hidden,
            kv_dim,
            q8_scratch,
        );
    }

    // Per-head QK-norm (Qwen3.5 RMSNorm: 1 + gamma, f32 norms)
    for h in 0..num_q_heads {
        let start = h * head_dim;
        qwen35_rms_norm(
            &mut scratch.q_buf[start..start + head_dim],
            &weights.q_norm,
            head_dim,
            cfg.rms_norm_eps,
        );
    }
    for h in 0..num_kv_heads {
        let start = h * head_dim;
        qwen35_rms_norm(
            &mut scratch.k_buf[start..start + head_dim],
            &weights.k_norm,
            head_dim,
            cfg.rms_norm_eps,
        );
    }

    // Partial RoPE: stride-half pairing (i, half+i) — matches apply_partial_rope / HF rotate_half
    let half = rope_dim / 2;
    for h in 0..num_q_heads {
        let start = h * head_dim;
        let base = position * half;
        for i in 0..half {
            let cos_val = rope.cos_at(base + i);
            let sin_val = rope.sin_at(base + i);
            let x0 = scratch.q_buf[start + i];
            let x1 = scratch.q_buf[start + half + i];
            scratch.q_buf[start + i] = x0 * cos_val - x1 * sin_val;
            scratch.q_buf[start + half + i] = x0 * sin_val + x1 * cos_val;
        }
    }
    for h in 0..num_kv_heads {
        let start = h * head_dim;
        let base = position * half;
        for i in 0..half {
            let cos_val = rope.cos_at(base + i);
            let sin_val = rope.sin_at(base + i);
            let x0 = scratch.k_buf[start + i];
            let x1 = scratch.k_buf[start + half + i];
            scratch.k_buf[start + i] = x0 * cos_val - x1 * sin_val;
            scratch.k_buf[start + half + i] = x0 * sin_val + x1 * cos_val;
        }
    }

    // Append to KV cache
    kv_cache.append_kv(
        cache_idx,
        &scratch.k_buf[..kv_dim],
        &scratch.v_buf[..kv_dim],
    );
    let cur_seq_len = kv_cache.seq_len + 1; // including current token

    // Compute attention: for each Q head, find its KV head, compute scaled dot-product
    let groups = num_q_heads / num_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let k_cache = &kv_cache.k[cache_idx];
    let v_cache = &kv_cache.v[cache_idx];

    for qh in 0..num_q_heads {
        let kvh = qh / groups;
        let q_off = qh * head_dim;
        let q = &scratch.q_buf[q_off..q_off + head_dim];

        // Compute scores against all cached K vectors
        let scores_start = qh * cur_seq_len;
        let mut max_score = f32::NEG_INFINITY;

        for t in 0..cur_seq_len {
            let k_off = t * kv_dim + kvh * head_dim;
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q[d] * k_cache[k_off + d];
            }
            let s = dot * scale;
            scratch.scores[scores_start + t] = s;
            if s > max_score {
                max_score = s;
            }
        }

        // Softmax. Fail closed on a non-finite score row: a NaN Q/K activation
        // (e.g. from an infinite Q8 scale via `0.0 * inf`) makes `sum_exp` NaN, and
        // real (unclamped) `.exp()` already reaches the shared row-finalizer's
        // full-row-zero outcome via that NaN-into-`sum_exp` propagation. Mirrors
        // attention::decode (#409) and cpu_f16 moe_ffn_step_f16 (#411).
        // ADR-080 C1 (#785): routed through `finalize_row` for
        // consolidation -- behavior-preserving, no output change.
        let mut sum_exp = 0.0f32;
        for t in 0..cur_seq_len {
            let e = (scratch.scores[scores_start + t] - max_score).exp();
            scratch.scores[scores_start + t] = e;
            sum_exp += e;
        }
        lattice_compute::attention::softmax_row::finalize_row(
            &mut scratch.scores[scores_start..scores_start + cur_seq_len],
            sum_exp,
        );

        // Weighted sum of V
        let ctx_off = qh * head_dim;
        lattice_compute::attention::decode::accumulate_value_row(
            &mut scratch.context[ctx_off..ctx_off + head_dim],
            &scratch.scores[scores_start..scores_start + cur_seq_len],
            v_cache,
            kv_dim,
            kvh * head_dim,
        );
    }

    // Output gating: attn_output *= sigmoid(gate)
    {
        let ForwardScratch {
            context, gate_z, ..
        } = scratch;
        for (ctx, &gz) in context[..q_dim].iter_mut().zip(&gate_z[..q_dim]) {
            let sig = 1.0 / (1.0 + (-gz).exp());
            *ctx *= sig;
        }
    }

    // Output projection: context [1, q_dim] @ o_proj^T [hidden, q_dim] (Q8 weights)
    matmul_bt_q8_with_scratch(
        &scratch.context[..q_dim],
        &weights.o_proj,
        &mut scratch.attn_out[..hidden],
        1,
        q_dim,
        hidden,
        q8_scratch,
    );
}

// ---------------------------------------------------------------------------
// FFN step (Q8 weights)
// ---------------------------------------------------------------------------

/// SwiGLU FFN step using Q8 weight matrices.
///
/// Input is read from `scratch.ffn_out[..hidden]`, output written back to
/// `scratch.ffn_out[..hidden]`.
#[inline]
fn ffn_step_q8(
    common: &Q8CommonLayerWeights,
    scratch: &mut ForwardScratch,
    cfg: &Qwen35Config,
    hidden: usize,
    q8_scratch: &mut Q8MatmulScratch,
) {
    let inter = cfg.intermediate_size;

    // Read input from ffn_out (where caller placed it). Scoped destructure so
    // the `ffn_out` read and `input_tmp` write borrow disjoint fields instead
    // of aliasing through `scratch` — avoids a fresh-Vec clone (#416).
    {
        let ForwardScratch {
            ffn_out, input_tmp, ..
        } = scratch;
        let src = &ffn_out[..hidden];
        input_tmp[..hidden].copy_from_slice(src);
    }

    // gate = gate_proj(input), up = up_proj(input) (Q8 weights)
    {
        let ForwardScratch {
            input_tmp,
            gate_buf,
            ..
        } = scratch;
        matmul_bt_q8_with_scratch(
            &input_tmp[..hidden],
            &common.gate_proj,
            &mut gate_buf[..inter],
            1,
            hidden,
            inter,
            q8_scratch,
        );
    }
    {
        let ForwardScratch {
            input_tmp, up_buf, ..
        } = scratch;
        matmul_bt_q8_with_scratch(
            &input_tmp[..hidden],
            &common.up_proj,
            &mut up_buf[..inter],
            1,
            hidden,
            inter,
            q8_scratch,
        );
    }

    // SwiGLU: silu(gate) * up
    silu_inplace(&mut scratch.gate_buf[..inter]);
    elementwise_mul(&mut scratch.gate_buf[..inter], &scratch.up_buf[..inter]);

    // down_proj (Q8 weights)
    matmul_bt_q8_with_scratch(
        &scratch.gate_buf[..inter],
        &common.down_proj,
        &mut scratch.ffn_out[..hidden],
        1,
        inter,
        hidden,
        q8_scratch,
    );
}

// ---------------------------------------------------------------------------
// Forward step (Q8 weights)
// ---------------------------------------------------------------------------

/// Single-token forward pass using Q8 weight matrices.
///
/// Equivalent to `Qwen35Model::forward_step` but all large projection matrices
/// use `matmul_bt_q8`. Norms, recurrent state, and activations remain in `f32`.
/// The embedding table remains f32 because it is tied to the LM head.
///
/// Writes logits into `scratch.logits`.
#[cfg(test)]
pub(crate) fn forward_step_q8(
    weights: &Q8ModelWeights,
    cfg: &Qwen35Config,
    rope: &RopeTable,
    token_id: u32,
    position: usize,
    gdn_states: &mut [GatedDeltaNetState],
    kv_cache: &mut KvCache,
    scratch: &mut ForwardScratch,
) {
    forward_step_q8_with_scratch(
        weights,
        cfg,
        rope,
        token_id,
        position,
        gdn_states,
        kv_cache,
        scratch,
        &mut Q8MatmulScratch::default(),
        true,
    );
}

pub(crate) fn forward_step_q8_with_scratch(
    weights: &Q8ModelWeights,
    cfg: &Qwen35Config,
    rope: &RopeTable,
    token_id: u32,
    position: usize,
    gdn_states: &mut [GatedDeltaNetState],
    kv_cache: &mut KvCache,
    scratch: &mut ForwardScratch,
    q8_scratch: &mut Q8MatmulScratch,
    project_logits: bool,
) {
    let hidden = cfg.hidden_size;

    scratch.ensure_capacity(cfg, kv_cache.seq_len + 1);

    // Embedding lookup: f32 embed_tokens -> f32 hidden
    let embed_start = token_id as usize * hidden;
    scratch.hidden[..hidden]
        .copy_from_slice(&weights.embed_tokens[embed_start..embed_start + hidden]);

    let mut linear_idx = 0usize;
    let mut full_idx = 0usize;

    for layer_i in 0..cfg.num_hidden_layers {
        let (attn_weights, common) = &weights.layers[layer_i];

        // Save residual
        scratch.residual[..hidden].copy_from_slice(&scratch.hidden[..hidden]);

        // Pre-attention RMSNorm (Qwen3.5: 1 + gamma, f32 norms)
        qwen35_rms_norm(
            &mut scratch.hidden[..hidden],
            &common.input_layernorm,
            hidden,
            cfg.rms_norm_eps,
        );

        // Attention
        match attn_weights {
            Q8AttentionWeights::Linear(gdn_w) => {
                gated_delta_net_step_fused_q8_with_scratch(
                    &scratch.hidden[..hidden],
                    &mut gdn_states[linear_idx],
                    gdn_w,
                    cfg,
                    &mut scratch.gdn_scratch,
                    &mut scratch.attn_out[..hidden],
                    q8_scratch,
                );
                #[cfg(feature = "gdn-state-observer")]
                crate::gdn_state_observer::observe(layer_i, position, &gdn_states[linear_idx], cfg);
                linear_idx += 1;
            }
            Q8AttentionWeights::Full(full_w) => {
                // Copy hidden to attn_out as temp input to avoid borrow conflict
                scratch.attn_out[..hidden].copy_from_slice(&scratch.hidden[..hidden]);
                full_attention_step_q8_with_scratch(
                    full_w,
                    cache_idx_of(full_idx),
                    position,
                    kv_cache,
                    scratch,
                    cfg,
                    rope,
                    hidden,
                    q8_scratch,
                );
                full_idx += 1;
            }
        }

        // Residual connection
        for i in 0..hidden {
            scratch.hidden[i] = scratch.residual[i] + scratch.attn_out[i];
        }

        // Save residual for FFN
        scratch.residual[..hidden].copy_from_slice(&scratch.hidden[..hidden]);

        // Post-attention RMSNorm (Qwen3.5: 1 + gamma, f32 norms)
        qwen35_rms_norm(
            &mut scratch.hidden[..hidden],
            &common.post_attention_layernorm,
            hidden,
            cfg.rms_norm_eps,
        );

        // SwiGLU FFN: copy hidden into ffn_out as temp input to avoid borrow conflict
        scratch.ffn_out[..hidden].copy_from_slice(&scratch.hidden[..hidden]);
        ffn_step_q8(common, scratch, cfg, hidden, q8_scratch);

        // Residual connection
        for i in 0..hidden {
            scratch.hidden[i] = scratch.residual[i] + scratch.ffn_out[i];
        }
    }

    // Final RMSNorm (Qwen3.5: 1 + gamma, f32 norm)
    qwen35_rms_norm(
        &mut scratch.hidden[..hidden],
        &weights.final_norm,
        hidden,
        cfg.rms_norm_eps,
    );

    if !project_logits {
        return;
    }
    // Logits: hidden @ embed_tokens^T (tied weights, f32)
    // hidden [1, hidden] @ embed_tokens^T [hidden, vocab] = logits [1, vocab]
    // embed_tokens is [vocab, hidden] in row-major f32, so matmul_bt computes
    // hidden @ embed_tokens^T correctly.
    matmul_bt(
        &scratch.hidden[..hidden],
        &weights.embed_tokens,
        &mut scratch.logits[..cfg.vocab_size],
        1,
        hidden,
        cfg.vocab_size,
    );
}

/// Identity function for cache index -- full_idx IS the cache index.
#[inline(always)]
fn cache_idx_of(full_idx: usize) -> usize {
    full_idx
}

// ---------------------------------------------------------------------------
// Generate (Q8 weights)
// ---------------------------------------------------------------------------

/// **Unstable**: Q8-weight generate; function signature will likely merge with model struct API.
///
/// Generate text using row-Q8 weights. Nonempty generation requires tied
/// embeddings because the output projection reuses the input table.
pub fn generate_q8(
    weights: &Q8ModelWeights,
    cfg: &Qwen35Config,
    tokenizer: &BpeTokenizer,
    rope: &RopeTable,
    prompt: &str,
    gen_cfg: &GenerateConfig,
) -> Result<GenerateOutput, lattice_inference_core::InferenceError> {
    generate_with_trace(
        StandaloneWeights::Q8(weights),
        cfg,
        tokenizer,
        rope,
        prompt,
        gen_cfg,
    )
    .map(|(output, _trace)| output)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "cpu_q8_scratch_bench.rs"]
mod scratch_bench;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::gdn::require_qwen35_gdn_geometry;
    use crate::decoder::standalone_cpu::parity;
    use crate::weights::q8_weights::matmul_bt_q8;

    #[test]
    fn q8_request_scratch_survives_poisoned_prefill_and_decode() {
        let (cfg, weights, rope) = make_nonzero_q8_generate_fixture();
        crate::decoder::standalone_cpu::q8_scratch_checks::assert_q8_session_scratch_reuse(
            &weights, &cfg, &rope,
        );
    }

    #[test]
    fn q8_request_scratch_prepares_every_projection_width() {
        let (cfg, weights, rope) = make_nonzero_q8_generate_fixture();
        crate::decoder::standalone_cpu::q8_scratch_checks::assert_q8_projection_widths(
            &weights, &cfg, &rope,
        );
    }

    #[test]
    fn contiguous_value_q8_matches_scalar_with_gqa_and_reused_scratch() {
        use crate::value_test_support as support;

        let cfg = support::config();
        let hidden = cfg.hidden_size;
        let q_dim = cfg.full_q_dim();
        let kv_dim = cfg.full_kv_dim();
        let (q, k, v) = support::projections(&cfg);
        let rope = RopeTable::new(cfg.rope_dim(), 512, cfg.rope_theta);
        use crate::weights::q8_weights::quantize_matrix;
        let weights = Q8FullAttentionLayerWeights {
            q_proj: quantize_matrix(&q, 2 * q_dim, hidden).unwrap(),
            k_proj: quantize_matrix(&k, kv_dim, hidden).unwrap(),
            v_proj: quantize_matrix(&v, kv_dim, hidden).unwrap(),
            o_proj: quantize_matrix(&vec![0.0; hidden * q_dim], hidden, q_dim).unwrap(),
            q_norm: vec![0.0; cfg.head_dim],
            k_norm: vec![0.0; cfg.head_dim],
        };
        let gates = vec![0.0; q_dim];
        let mut scratch = ForwardScratch::new();
        for position in [5, 0, 2] {
            let mut cache = support::cache(&cfg, position);
            support::reset_scratch(&mut scratch, &cfg);
            full_attention_step_q8(
                &weights,
                1,
                position,
                &mut cache,
                &mut scratch,
                &cfg,
                &rope,
                hidden,
            );
            support::assert_context(
                &scratch.context,
                &scratch.scores,
                &cache.v[1],
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                position + 1,
                Some(&gates),
            );
        }
    }

    /// Regression test for #392: cpu Q8 RoPE must use stride-half pairing (i, half+i), not
    /// interleaved (2i, 2i+1).
    ///
    /// Design: call `full_attention_step_q8` with an identity K-projection so k_buf equals
    /// the quantized input (no quantization error in W_k).  Independently reproduce the same
    /// matmul + QK-norm + stride-half RoPE in the test body and compare against the post-call
    /// KV-cache.  The two RoPE paths agree to <1e-4 when the production loops are correct;
    /// reverting either loop to 2*i interleaved produces max_diff ~0.9 (observed during
    /// mutation verification).
    #[test]
    fn test_full_attn_step_q8_rope_stride_half_parity() {
        use crate::weights::q8_weights::quantize_matrix;
        use lattice_arch::qwen35_config::LayerType;

        let head_dim: usize = 32;
        let num_q_heads: usize = 1;
        let num_kv_heads: usize = 1;
        let hidden: usize = 64;
        let q_dim = num_q_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let position: usize = 3;

        let cfg = Qwen35Config {
            hidden_size: hidden,
            num_hidden_layers: 2,
            vocab_size: 128,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            num_attention_heads: num_q_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            rope_theta: 10_000.0,
            partial_rotary_factor: 0.5, // rope_dim = 16, half = 8
            rope_parameters: None,
            linear_num_key_heads: 2,
            linear_num_value_heads: Some(2),
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            num_experts: None,
            num_experts_per_tok: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            output_router_logits: false,
            router_aux_loss_coef: None,
            tie_word_embeddings: true,
            full_attention_interval: 2,
            layer_types: vec![LayerType::LinearAttention, LayerType::FullAttention],
            layer_mask: vec![true; 2],
            eos_token_id: 127,
            max_position_embeddings: 512,
            mtp_num_hidden_layers: 0,
            mtp_use_dedicated_embeddings: false,
            quarot_rotation_seed: None,
            vision_config: None,
            image_token_id: None,
            video_token_id: None,
            vision_start_token_id: None,
            vision_end_token_id: None,
        };

        let rope_dim = cfg.rope_dim(); // = 16
        let half = rope_dim / 2; // = 8
        let rope = RopeTable::new(rope_dim, 512, cfg.rope_theta);

        // W_k = identity [kv_dim, hidden]: row j selects input[j] exactly (127/127 = 1.0).
        let mut k_proj_f32 = vec![0.0f32; kv_dim * hidden];
        for j in 0..kv_dim {
            k_proj_f32[j * hidden + j] = 1.0;
        }

        let zero_q8 = |rows: usize, cols: usize| -> crate::weights::q8_weights::Q8Matrix {
            quantize_matrix(&vec![0.0f32; rows * cols], rows, cols).unwrap()
        };
        // W_q = identity for first q_dim rows (Q part), zeros for next q_dim rows (gate part).
        // Row j selects input[j] exactly so scratch.q_buf is non-trivial and Q-loop mutation
        // changes the assertion result.
        let mut q_proj_f32 = vec![0.0f32; 2 * q_dim * hidden];
        for j in 0..q_dim {
            q_proj_f32[j * hidden + j] = 1.0;
        }
        let weights = Q8FullAttentionLayerWeights {
            q_proj: quantize_matrix(&q_proj_f32, 2 * q_dim, hidden).unwrap(),
            k_proj: quantize_matrix(&k_proj_f32, kv_dim, hidden).unwrap(),
            v_proj: zero_q8(kv_dim, hidden),
            o_proj: zero_q8(hidden, q_dim),
            q_norm: vec![0.0f32; head_dim],
            k_norm: vec![0.0f32; head_dim],
        };

        // Distinct non-trivial input values (positions 0..64 scaled to small floats).
        let input: Vec<f32> = (0..hidden).map(|i| (i as f32 + 1.0) * 0.07).collect();

        let mut scratch = ForwardScratch::new();
        scratch.ensure_capacity(&cfg, 2);
        scratch.attn_out[..hidden].copy_from_slice(&input);

        let mut kv_cache = KvCache::new(1);
        full_attention_step_q8(
            &weights,
            0,
            position,
            &mut kv_cache,
            &mut scratch,
            &cfg,
            &rope,
            hidden,
        );

        // Reference: reproduce the same matmul + QK-norm + stride-half RoPE.
        // Using the same production matmul and norm functions keeps the reference
        // in step with quantization, so the only source of divergence under mutation
        // is the RoPE pairing itself.

        // --- K reference ---
        let mut k_ref = vec![0.0f32; kv_dim];
        matmul_bt_q8(&input, &weights.k_proj, &mut k_ref, 1, hidden, kv_dim);
        qwen35_rms_norm(&mut k_ref, &weights.k_norm, head_dim, cfg.rms_norm_eps);

        // Stride-half reference (correct pairing).
        let base = position * half;
        for i in 0..half {
            let cos_val = rope.cos_at(base + i);
            let sin_val = rope.sin_at(base + i);
            let x0 = k_ref[i];
            let x1 = k_ref[half + i];
            k_ref[i] = x0 * cos_val - x1 * sin_val;
            k_ref[half + i] = x0 * sin_val + x1 * cos_val;
        }

        let k_cached = &kv_cache.k[0][..kv_dim];
        let max_k_diff = k_cached
            .iter()
            .zip(k_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_k_diff < 1e-4,
            "cpu Q8 K-loop stride-half RoPE diverges from reference: max_k_diff = {max_k_diff:.6}. \
             With interleaved pairing the diff is O(0.1-1). Bug: #392."
        );

        // --- Q reference (guards the Q loop mutation) ---
        // The production scatter copies q_and_gate[0..q_dim] → scratch.q_buf[0..q_dim]
        // for head 0 (num_q_heads=1).
        let mut q_and_gate_ref = vec![0.0f32; 2 * q_dim];
        matmul_bt_q8(
            &input,
            &weights.q_proj,
            &mut q_and_gate_ref,
            1,
            hidden,
            2 * q_dim,
        );
        let mut q_ref = q_and_gate_ref[..q_dim].to_vec();
        qwen35_rms_norm(&mut q_ref, &weights.q_norm, head_dim, cfg.rms_norm_eps);

        for i in 0..half {
            let cos_val = rope.cos_at(base + i);
            let sin_val = rope.sin_at(base + i);
            let x0 = q_ref[i];
            let x1 = q_ref[half + i];
            q_ref[i] = x0 * cos_val - x1 * sin_val;
            q_ref[half + i] = x0 * sin_val + x1 * cos_val;
        }

        let max_q_diff = scratch.q_buf[..q_dim]
            .iter()
            .zip(q_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_q_diff < 1e-4,
            "cpu Q8 Q-loop stride-half RoPE diverges from reference: max_q_diff = {max_q_diff:.6}. \
             With interleaved pairing the diff is O(0.1-1). Bug: #392."
        );
    }

    #[test]
    #[allow(clippy::type_complexity)]
    fn test_q8_forward_compiles() {
        // Verify the function signatures are correct by constructing the types
        // and calling the functions with a trivial (1-layer, tiny) config.
        let cfg = Qwen35Config::qwen35_2b();

        // Verify forward_step_q8 signature (pub(crate))
        let _fn_ptr: fn(
            &Q8ModelWeights,
            &Qwen35Config,
            &RopeTable,
            u32,
            usize,
            &mut [GatedDeltaNetState],
            &mut KvCache,
            &mut ForwardScratch,
        ) = forward_step_q8;

        // Verify gated_delta_net_step_fused_q8 signature
        let _gdn_fn_ptr: fn(
            &[f32],
            &mut GatedDeltaNetState,
            &Q8GatedDeltaNetWeights,
            &Qwen35Config,
            &mut GatedDeltaNetFusedScratch,
            &mut [f32],
        ) = gated_delta_net_step_fused_q8;

        // Verify generate_q8 returns the right type
        let _gen_fn_ptr: fn(
            &Q8ModelWeights,
            &Qwen35Config,
            &BpeTokenizer,
            &RopeTable,
            &str,
            &GenerateConfig,
        )
            -> Result<GenerateOutput, lattice_inference_core::InferenceError> = generate_q8;

        // Verify the config helpers work
        assert!(cfg.num_full_attention_layers() > 0);
        assert!(cfg.num_linear_attention_layers() > 0);
        assert_eq!(
            cfg.num_full_attention_layers() + cfg.num_linear_attention_layers(),
            cfg.num_hidden_layers
        );
    }

    #[test]
    fn test_gdn_q8_step_with_zeros() {
        // Run the GDN Q8 step with zero weights/inputs to verify it doesn't crash.
        let cfg = Qwen35Config::qwen35_2b();
        let hidden = cfg.hidden_size;
        let qkv_dim = cfg.linear_qkv_dim();
        let output_dim = cfg.linear_output_dim();
        let num_heads = cfg.linear_num_key_heads;
        let kernel_size = cfg.linear_conv_kernel_dim;

        let make_zero_q8 = |rows: usize, cols: usize| -> crate::weights::q8_weights::Q8Matrix {
            crate::weights::q8_weights::Q8Matrix {
                data: vec![0i8; rows * cols],
                scales: vec![1.0f32; rows],
                rows,
                cols,
            }
        };

        let weights = Q8GatedDeltaNetWeights {
            in_proj_qkv: make_zero_q8(qkv_dim, hidden),
            in_proj_z: make_zero_q8(output_dim, hidden),
            in_proj_b: make_zero_q8(num_heads, hidden),
            in_proj_a: make_zero_q8(num_heads, hidden),
            a_log: vec![0.0f32; num_heads],
            dt_bias: vec![0.0f32; num_heads],
            conv1d_weight: vec![0.0f32; qkv_dim * kernel_size],
            conv_dim: qkv_dim,
            kernel_size,
            norm_weight: vec![0.0f32; cfg.linear_value_head_dim],
            out_proj: make_zero_q8(hidden, output_dim),
        };

        let mut state = GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(&cfg));
        let mut scratch = GatedDeltaNetFusedScratch::default();
        let input = vec![0.0f32; hidden];
        let mut output = vec![0.0f32; hidden];

        gated_delta_net_step_fused_q8(
            &input,
            &mut state,
            &weights,
            &cfg,
            &mut scratch,
            &mut output,
        );

        // With all-zero weights and input, output should be all zeros
        for &v in &output[..hidden] {
            assert_eq!(
                v, 0.0,
                "zero weights + zero input should produce zero output"
            );
        }
    }

    /// A decay gate that underflows to exactly zero must not multiply an
    /// overflowing `S^T @ k`: `0 * inf` is NaN and would poison the state.
    #[test]
    fn test_gdn_q8_step_zero_decay_keeps_an_overflowing_state_finite() {
        let cfg = Qwen35Config::qwen35_2b();
        let hidden = cfg.hidden_size;
        let qkv_dim = cfg.linear_qkv_dim();
        let output_dim = cfg.linear_output_dim();
        let num_heads = cfg.linear_num_key_heads;
        let kernel_size = cfg.linear_conv_kernel_dim;

        let make_q8 =
            |value: i8, rows: usize, cols: usize| -> crate::weights::q8_weights::Q8Matrix {
                crate::weights::q8_weights::Q8Matrix {
                    data: vec![value; rows * cols],
                    scales: vec![1.0f32; rows],
                    rows,
                    cols,
                }
            };

        // Positive projections and conv taps make every key component positive.
        let weights = Q8GatedDeltaNetWeights {
            in_proj_qkv: make_q8(1, qkv_dim, hidden),
            in_proj_z: make_q8(0, output_dim, hidden),
            in_proj_b: make_q8(0, num_heads, hidden),
            in_proj_a: make_q8(0, num_heads, hidden),
            a_log: vec![10.0f32; num_heads],
            dt_bias: vec![20.0f32; num_heads],
            conv1d_weight: vec![1.0f32; qkv_dim * kernel_size],
            conv_dim: qkv_dim,
            kernel_size,
            norm_weight: vec![0.0f32; cfg.linear_value_head_dim],
            out_proj: make_q8(0, hidden, output_dim),
        };

        let mut state = GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(&cfg));
        state.s_matrices.fill(f32::MAX);
        let mut scratch = GatedDeltaNetFusedScratch::default();
        let input = vec![1.0f32; hidden];
        let mut output = vec![0.0f32; hidden];

        gated_delta_net_step_fused_q8(
            &input,
            &mut state,
            &weights,
            &cfg,
            &mut scratch,
            &mut output,
        );

        assert!(state.s_matrices.iter().all(|v| v.is_finite()));
        assert!(output.iter().all(|v| v.is_finite()));
    }

    /// Builds the tiny single-head full-attention Q8 fixture used by the
    /// fail-closed test (mirrors `test_full_attn_step_q8_rope_stride_half_parity`).
    fn tiny_full_attn_fixture() -> (Qwen35Config, RopeTable, Q8FullAttentionLayerWeights, usize) {
        use crate::weights::q8_weights::quantize_matrix;
        use lattice_arch::qwen35_config::LayerType;

        let head_dim: usize = 32;
        let num_q_heads: usize = 1;
        let num_kv_heads: usize = 1;
        let hidden: usize = 64;
        let q_dim = num_q_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let cfg = Qwen35Config {
            hidden_size: hidden,
            num_hidden_layers: 2,
            vocab_size: 128,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            num_attention_heads: num_q_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            rope_theta: 10_000.0,
            partial_rotary_factor: 0.5,
            rope_parameters: None,
            linear_num_key_heads: 2,
            linear_num_value_heads: Some(2),
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            num_experts: None,
            num_experts_per_tok: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            output_router_logits: false,
            router_aux_loss_coef: None,
            tie_word_embeddings: true,
            full_attention_interval: 2,
            layer_types: vec![LayerType::LinearAttention, LayerType::FullAttention],
            layer_mask: vec![true; 2],
            eos_token_id: 127,
            max_position_embeddings: 512,
            mtp_num_hidden_layers: 0,
            mtp_use_dedicated_embeddings: false,
            quarot_rotation_seed: None,
            vision_config: None,
            image_token_id: None,
            video_token_id: None,
            vision_start_token_id: None,
            vision_end_token_id: None,
        };

        let rope = RopeTable::new(cfg.rope_dim(), 512, cfg.rope_theta);

        let mut k_proj_f32 = vec![0.0f32; kv_dim * hidden];
        for j in 0..kv_dim {
            k_proj_f32[j * hidden + j] = 1.0;
        }
        let zero_q8 = |rows: usize, cols: usize| -> crate::weights::q8_weights::Q8Matrix {
            quantize_matrix(&vec![0.0f32; rows * cols], rows, cols).unwrap()
        };
        let mut q_proj_f32 = vec![0.0f32; 2 * q_dim * hidden];
        for j in 0..q_dim {
            q_proj_f32[j * hidden + j] = 1.0;
        }
        let weights = Q8FullAttentionLayerWeights {
            q_proj: quantize_matrix(&q_proj_f32, 2 * q_dim, hidden).unwrap(),
            k_proj: quantize_matrix(&k_proj_f32, kv_dim, hidden).unwrap(),
            v_proj: zero_q8(kv_dim, hidden),
            o_proj: zero_q8(hidden, q_dim),
            q_norm: vec![0.0f32; head_dim],
            k_norm: vec![0.0f32; head_dim],
        };
        (cfg, rope, weights, hidden)
    }

    /// A non-finite attention score row (from an infinite Q8 scale) must fail
    /// closed instead of propagating NaN into the context and logits. Mutation
    /// check: deleting the `else { fill(0.0) }` branch leaves NaN in
    /// `scratch.context`, failing the assertion.
    #[test]
    fn test_full_attn_step_q8_nan_score_fails_closed() {
        let (cfg, rope, mut weights, hidden) = tiny_full_attn_fixture();
        let q_dim = cfg.full_q_dim();

        // Corrupt Q-projection row 0: zero data * infinite scale => NaN Q lane,
        // which qwen35_rms_norm spreads across head 0, yielding a NaN score.
        for d in weights.q_proj.data[0..hidden].iter_mut() {
            *d = 0;
        }
        weights.q_proj.scales[0] = f32::INFINITY;

        let input: Vec<f32> = (0..hidden).map(|i| (i as f32 + 1.0) * 0.07).collect();
        let mut scratch = ForwardScratch::new();
        scratch.ensure_capacity(&cfg, 2);
        scratch.attn_out[..hidden].copy_from_slice(&input);
        let mut kv_cache = KvCache::new(1);

        full_attention_step_q8(
            &weights,
            0,
            3,
            &mut kv_cache,
            &mut scratch,
            &cfg,
            &rope,
            hidden,
        );

        assert!(
            scratch.context[..q_dim].iter().all(|v| v.is_finite()),
            "Q8 attention must fail closed (zero context), not propagate NaN"
        );
    }

    /// ADR-080 C1 (#785) clean-row parity check: after
    /// routing this site's finalizer through the shared `finalize_row` helper,
    /// a well-formed (non-poisoned) single-position row must still normalize
    /// to exactly `1.0` (softmax of one score is always `1.0`), not be
    /// incidentally swept into the fail-closed zero branch.
    #[test]
    fn test_full_attn_step_q8_clean_row_still_normalizes() {
        let (cfg, rope, weights, hidden) = tiny_full_attn_fixture();
        let num_heads = cfg.num_attention_heads;

        let input: Vec<f32> = (0..hidden).map(|i| (i as f32 + 1.0) * 0.07).collect();
        let mut scratch = ForwardScratch::new();
        scratch.ensure_capacity(&cfg, 2);
        scratch.attn_out[..hidden].copy_from_slice(&input);
        let mut kv_cache = KvCache::new(1);

        full_attention_step_q8(
            &weights,
            0,
            3,
            &mut kv_cache,
            &mut scratch,
            &cfg,
            &rope,
            hidden,
        );

        // cur_seq_len == 1 (fresh cache): each head's single-position row must
        // normalize to exactly 1.0, proving `finalize_row`'s normalize branch
        // fired rather than its fail-closed zero branch.
        for h in 0..num_heads {
            assert_eq!(
                scratch.scores[h], 1.0,
                "head {h}: clean single-position row must normalize to 1.0"
            );
        }
    }

    /// A decay-gate overflow (`a_log.exp() == +inf`) combined with a softplus
    /// underflow (`== 0.0`) yields `inf * 0.0 == NaN`, which poisons the
    /// recurrent state unless `a` is clamped to `f32::MAX`. Mutation check:
    /// removing `.min(f32::MAX)` leaves NaN in `state.s_matrices`.
    #[test]
    fn test_gdn_q8_decay_gate_overflow_fails_closed() {
        let cfg = Qwen35Config::qwen35_2b();
        let hidden = cfg.hidden_size;
        let qkv_dim = cfg.linear_qkv_dim();
        let output_dim = cfg.linear_output_dim();
        let num_heads = cfg.linear_num_key_heads;
        let kernel_size = cfg.linear_conv_kernel_dim;

        let make_zero_q8 = |rows: usize, cols: usize| -> crate::weights::q8_weights::Q8Matrix {
            crate::weights::q8_weights::Q8Matrix {
                data: vec![0i8; rows * cols],
                scales: vec![1.0f32; rows],
                rows,
                cols,
            }
        };

        let mut a_log = vec![0.0f32; num_heads];
        let mut dt_bias = vec![0.0f32; num_heads];
        a_log[0] = 100.0; // exp(100) overflows to +inf
        dt_bias[0] = -200.0; // exp(-200) underflows to 0.0 in f32, so softplus is exactly 0.0
        // Zero in_proj_a makes alpha exactly 0, so softplus sees dt_bias alone. A nonzero
        // softplus here makes inf * sp = inf, which never produces the NaN this test guards.
        assert_eq!(softplus(dt_bias[0]), 0.0);

        let weights = Q8GatedDeltaNetWeights {
            in_proj_qkv: make_zero_q8(qkv_dim, hidden),
            in_proj_z: make_zero_q8(output_dim, hidden),
            in_proj_b: make_zero_q8(num_heads, hidden),
            in_proj_a: make_zero_q8(num_heads, hidden),
            a_log,
            dt_bias,
            conv1d_weight: vec![0.0f32; qkv_dim * kernel_size],
            conv_dim: qkv_dim,
            kernel_size,
            norm_weight: vec![0.0f32; cfg.linear_value_head_dim],
            out_proj: make_zero_q8(hidden, output_dim),
        };

        let mut state = GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(&cfg));
        let mut scratch = GatedDeltaNetFusedScratch::default();
        let input = vec![0.0f32; hidden];
        let mut output = vec![0.0f32; hidden];

        gated_delta_net_step_fused_q8(
            &input,
            &mut state,
            &weights,
            &cfg,
            &mut scratch,
            &mut output,
        );

        assert!(
            state.s_matrices.iter().all(|v| v.is_finite()),
            "GDN recurrent state must stay finite when the decay gate overflows"
        );
        assert!(
            output[..hidden].iter().all(|v| v.is_finite()),
            "GDN output must stay finite when the decay gate overflows"
        );
    }

    /// Build a minimal Q8 config + weights with zero hidden layers so forward_step_q8
    /// skips all attention and MLP blocks. The embedding lookup and final-norm steps
    /// still execute, so embed_tokens and final_norm must have the right lengths.
    fn zero_layer_q8_fixture() -> (Qwen35Config, Q8ModelWeights, RopeTable, BpeTokenizer) {
        use std::collections::HashMap;

        let hidden = 4usize;
        let vocab = 8usize;

        let cfg = Qwen35Config {
            hidden_size: hidden,
            num_hidden_layers: 0,
            vocab_size: vocab,
            intermediate_size: 4,
            rms_norm_eps: 1e-6,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 4,
            rope_theta: 10_000.0,
            partial_rotary_factor: 0.5,
            rope_parameters: None,
            linear_num_key_heads: 1,
            linear_num_value_heads: Some(1),
            linear_key_head_dim: 4,
            linear_value_head_dim: 4,
            linear_conv_kernel_dim: 4,
            num_experts: None,
            num_experts_per_tok: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            output_router_logits: false,
            router_aux_loss_coef: None,
            tie_word_embeddings: true,
            full_attention_interval: 2,
            layer_types: vec![],
            layer_mask: vec![],
            // eos is 5 so that greedy token 0 is NOT eos — this lets tests for
            // stop_token_ids use token 0 as a distinct stop signal.
            eos_token_id: 5,
            max_position_embeddings: 512,
            mtp_num_hidden_layers: 0,
            mtp_use_dedicated_embeddings: false,
            quarot_rotation_seed: None,
            vision_config: None,
            image_token_id: None,
            video_token_id: None,
            vision_start_token_id: None,
            vision_end_token_id: None,
        };

        // embed_tokens is [vocab, hidden] and also serves as the tied LM head.
        // All zeros → logits are all zeros → greedy sampling always picks token 0.
        let weights = Q8ModelWeights {
            embed_tokens: vec![0.0f32; vocab * hidden],
            final_norm: vec![0.0f32; hidden],
            layers: vec![],
        };

        // rope_dim = head_dim * partial_rotary_factor = 4 * 0.5 = 2.
        // No full-attention layers use the table, but max_positions must satisfy the
        // context preflight (prompt_len + max_new_tokens <= max_positions).
        let rope = RopeTable::new(2, 64, 10_000.0);

        let mut vocab_map: HashMap<String, u32> = HashMap::new();
        for (i, c) in ["h", "e", "l", "o", "w", "r", "d", "!"].iter().enumerate() {
            vocab_map.insert((*c).to_string(), i as u32);
        }
        let merges = vec![
            ("h".to_string(), "e".to_string()),
            ("he".to_string(), "l".to_string()),
        ];
        let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab_map, merges).unwrap();

        (cfg, weights, rope, tokenizer)
    }

    // -----------------------------------------------------------------------
    // generate_q8 output-stream goldens
    // -----------------------------------------------------------------------
    //
    // Own fixture rather than reusing `make_nonzero_q8_cpu_test_model` above:
    // that fixture's `eos_token_id: 127` sits inside its `vocab_size: 128`, so
    // an LCG-driven argmax could land on it "by luck" during a multi-step
    // decode and make a golden's stop behaviour depend on incidental EOS
    // timing rather than the `GenerateConfig` under test. Same LCG recipe,
    // same layer shapes, `eos_token_id` moved out of range instead.
    //
    // Regenerating the goldens: run
    //   cargo test -p lattice-inference --lib \
    //     forward::cpu_q8::tests::print_q8_generate_goldens -- --ignored --nocapture
    // and copy the printed `token_ids`/`stop_reason`/`stopped`/`text` lines into
    // the four `#[test]` functions below.
    pub(super) fn make_nonzero_q8_generate_fixture() -> (Qwen35Config, Q8ModelWeights, RopeTable) {
        use crate::weights::q8_weights::quantize_matrix;
        use lattice_arch::qwen35_config::LayerType;

        let hidden: usize = 64;
        let vocab: usize = 128;
        let inter: usize = 128;
        let num_attn_heads: usize = 2;
        let num_kv_heads: usize = 1;
        let head_dim: usize = 32;
        let q_dim = num_attn_heads * head_dim; // 64
        let kv_dim = num_kv_heads * head_dim; // 32
        let lin_key_heads: usize = 2;
        let lin_val_heads: usize = 2;
        let lin_key_dim: usize = 32;
        let lin_val_dim: usize = 32;
        let lin_qkv_dim = lin_key_heads * lin_key_dim * 2 + lin_val_heads * lin_val_dim; // 192
        let lin_output_dim = lin_val_heads * lin_val_dim; // 64
        let kernel_size: usize = 4;

        let cfg = Qwen35Config {
            hidden_size: hidden,
            num_hidden_layers: 2,
            vocab_size: vocab,
            intermediate_size: inter,
            rms_norm_eps: 1e-6,
            num_attention_heads: num_attn_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            rope_theta: 10_000.0,
            partial_rotary_factor: 0.5,
            rope_parameters: None,
            linear_num_key_heads: lin_key_heads,
            linear_num_value_heads: Some(lin_val_heads),
            linear_key_head_dim: lin_key_dim,
            linear_value_head_dim: lin_val_dim,
            linear_conv_kernel_dim: kernel_size,
            num_experts: None,
            num_experts_per_tok: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            output_router_logits: false,
            router_aux_loss_coef: None,
            tie_word_embeddings: true,
            full_attention_interval: 2,
            layer_types: vec![LayerType::LinearAttention, LayerType::FullAttention],
            layer_mask: vec![true; 2],
            eos_token_id: 999_999,
            max_position_embeddings: 512,
            mtp_num_hidden_layers: 0,
            mtp_use_dedicated_embeddings: false,
            quarot_rotation_seed: None,
            vision_config: None,
            image_token_id: None,
            video_token_id: None,
            vision_start_token_id: None,
            vision_end_token_id: None,
        };

        let rope_dim = (head_dim as f32 * cfg.partial_rotary_factor) as usize; // 16
        let rope = RopeTable::new(rope_dim, cfg.max_position_embeddings, cfg.rope_theta);

        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        // Shared LCG step, reused by every draw below (weights, norm gains,
        // conv taps, decay-gate biases) so the whole fixture stays one
        // deterministic stream from a single seed.
        fn lcg_step(seed: &mut u64) -> f32 {
            *seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (*seed >> 33) as f32 / u32::MAX as f32
        }
        fn next_small_vec(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
            (0..n)
                .map(|_| lcg_step(seed) * scale - scale / 2.0)
                .collect()
        }
        // Norm gains, decay-gate params and conv taps: distinct, non-uniform
        // per-element draws (never a repeated literal) so these vectors carry
        // real per-channel structure instead of acting as either a no-op
        // (`1 + gamma` with every gamma identical) or a dead branch (`gamma`
        // uniformly `0.0` feeding a direct, non-shifted `x * gamma` norm).
        // Drawn BEFORE `next_weight` is even defined: that closure holds a
        // unique borrow of `seed` for its whole life once created, so any
        // `next_small_vec(&mut seed, ..)` call sitting inside that span
        // (even textually before the closure's first call) conflicts.
        let gdn_a_log = next_small_vec(&mut seed, lin_key_heads, 1.0);
        let gdn_dt_bias = next_small_vec(&mut seed, lin_key_heads, 1.0);
        let gdn_conv1d_weight = next_small_vec(&mut seed, lin_qkv_dim * kernel_size, 0.04);
        // The gated-attention output norm (`scalar_gated_rms_norm`,
        // attention/gdn_fused.rs) applies its weight directly
        // (`x * inv_rms * gamma`), unlike the shifted `1 + gamma`
        // convention `qwen35_rms_norm` uses everywhere else in this
        // fixture. A uniform `0.0` here zeroed this layer's entire output
        // for every input, which is what made the golden streams below
        // identical across every prompt regardless of length or content.
        // A non-uniform, non-zero draw keeps the layer's output both
        // nonzero and content-shaped (a single shared constant would
        // still be a pure, direction-preserving rescale).
        let gdn_norm_weight: Vec<f32> = next_small_vec(&mut seed, lin_val_dim, 1.0)
            .iter()
            .map(|g| g + 1.0)
            .collect();
        // q_norm/k_norm gains at scale 8.0 (Qwen3.5's shifted `1 + gamma`
        // convention, so this puts the per-channel Q/K rescale in roughly
        // [-4, 4] instead of [0.5, 1.5]), tried together with the v_proj/
        // o_proj scale below to make the softmax over `full_attention_step_q8`'s
        // attended keys sensitive to the RoPE phase shift a decode position
        // change produces. Measured: raw-logit deltas from a one-position
        // shift stay ~4 orders of magnitude below this fixture's candidate-
        // logit spacing at this scale, so the greedy argmax never moves
        // (see the `pos+1` / prefill-`seq_len` control results on the
        // `generate_q8_greedy_golden` test). `full_attention_step_q8` reads
        // its attend-window size from `kv_cache.seq_len`, never from the
        // `position` argument the caller passes in, so `position` only ever
        // perturbs RoPE phase here; the fixture's own signal path (GDN's
        // linear recurrence, not full attention) dominates the residual at
        // this problem size regardless of this gain.
        let full_q_norm = next_small_vec(&mut seed, head_dim, 8.0);
        let full_k_norm = next_small_vec(&mut seed, head_dim, 8.0);

        let mut next_weight =
            |n: usize, k: usize, scale: f32| -> crate::weights::q8_weights::Q8Matrix {
                let floats: Vec<f32> = (0..n * k)
                    .map(|_| lcg_step(&mut seed) * scale - scale / 2.0)
                    .collect();
                quantize_matrix(&floats, n, k).unwrap()
            };

        let gdn_w = Q8GatedDeltaNetWeights {
            in_proj_qkv: next_weight(lin_qkv_dim, hidden, 0.04),
            in_proj_z: next_weight(lin_output_dim, hidden, 0.04),
            in_proj_b: next_weight(lin_key_heads, hidden, 0.04),
            in_proj_a: next_weight(lin_key_heads, hidden, 0.04),
            a_log: gdn_a_log,
            dt_bias: gdn_dt_bias,
            conv1d_weight: gdn_conv1d_weight,
            conv_dim: lin_qkv_dim,
            kernel_size,
            norm_weight: gdn_norm_weight,
            out_proj: next_weight(hidden, lin_output_dim, 0.04),
        };

        // v_proj/o_proj at a distinctly larger scale (4.0 vs the 0.04 every
        // other matrix uses), tried alongside the q_norm/k_norm gain above
        // so the full-attention layer's residual contribution would compete
        // with the FFN's attenuation. Measured insufficient at this scale
        // (see the comment on `full_q_norm`/`full_k_norm` above) — kept at
        // this larger value because it strictly widens the draw range used
        // for the content-sensitivity property this fixture guards, without
        // regressing it (all three wrappers still agree exactly on all four
        // golden types at this scale), not because it reaches position
        // sensitivity.
        let full_w = Q8FullAttentionLayerWeights {
            q_proj: next_weight(2 * q_dim, hidden, 0.04),
            k_proj: next_weight(kv_dim, hidden, 0.04),
            v_proj: next_weight(kv_dim, hidden, 4.0),
            o_proj: next_weight(hidden, q_dim, 4.0),
            q_norm: full_q_norm,
            k_norm: full_k_norm,
        };

        let make_common = |seed: &mut u64| -> Q8CommonLayerWeights {
            let input_layernorm = next_small_vec(seed, hidden, 1.0);
            let post_attention_layernorm = next_small_vec(seed, hidden, 1.0);
            let mut nw = |n: usize, k: usize| -> crate::weights::q8_weights::Q8Matrix {
                let floats: Vec<f32> = (0..n * k).map(|_| lcg_step(seed) * 0.04 - 0.02).collect();
                quantize_matrix(&floats, n, k).unwrap()
            };
            Q8CommonLayerWeights {
                input_layernorm,
                post_attention_layernorm,
                gate_proj: nw(inter, hidden),
                up_proj: nw(inter, hidden),
                down_proj: nw(hidden, inter),
            }
        };

        let layers = vec![
            (Q8AttentionWeights::Linear(gdn_w), make_common(&mut seed)),
            (Q8AttentionWeights::Full(full_w), make_common(&mut seed)),
        ];

        let embed_tokens: Vec<f32> = (0..vocab * hidden)
            .map(|_| lcg_step(&mut seed) * 0.04 - 0.02)
            .collect();

        let weights = Q8ModelWeights {
            embed_tokens,
            final_norm: next_small_vec(&mut seed, hidden, 1.0),
            layers,
        };

        (cfg, weights, rope)
    }

    /// Tokenizer covering every id in the nonzero fixture's `vocab_size` (128).
    /// Ids 0..=7 keep the single-character tokens the other tests in this file
    /// already rely on; the golden prompt `"world"` encodes to five of them. Ids 8..128 get
    /// distinct two-character printable tokens so every id the decode loop can
    /// produce has real text instead of falling through to an empty string.
    pub(super) fn nonzero_fixture_tokenizer_q8() -> BpeTokenizer {
        use std::collections::HashMap;
        let mut vocab_map: HashMap<String, u32> = HashMap::new();
        for (i, c) in ["h", "e", "l", "o", "w", "r", "d", "!"].iter().enumerate() {
            vocab_map.insert((*c).to_string(), i as u32);
        }
        const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
        for id in 8u32..128 {
            let j = (id - 8) as usize;
            let a = ALPHABET[j / ALPHABET.len()] as char;
            let b = ALPHABET[j % ALPHABET.len()] as char;
            vocab_map.insert(format!("{a}{b}"), id);
        }
        let merges = vec![
            ("h".to_string(), "e".to_string()),
            ("he".to_string(), "l".to_string()),
        ];
        BpeTokenizer::from_vocab_and_merges(vocab_map, merges).unwrap()
    }

    /// Writer path for the four `generate_q8` goldens below. Not run by
    /// default; see the module-level comment above.
    #[test]
    #[ignore = "golden writer: run explicitly to (re)print the pinned values"]
    fn print_q8_generate_goldens() {
        let (cfg, weights, rope) = make_nonzero_q8_generate_fixture();
        let tokenizer = nonzero_fixture_tokenizer_q8();

        let greedy_cfg = {
            let mut config = GenerateConfig::default();
            config.max_new_tokens = 6;
            config.temperature = 0.0;
            config.seed = Some(7);
            config
        };
        let greedy = generate_q8(&weights, &cfg, &tokenizer, &rope, "world", &greedy_cfg)
            .expect("greedy golden must succeed");
        println!("GREEDY token_ids={:?}", greedy.token_ids);
        println!(
            "GREEDY stopped={} stop_reason={:?}",
            greedy.stopped, greedy.stop_reason
        );
        println!("GREEDY text={:?}", greedy.text);

        let seeded_cfg = {
            let mut config = GenerateConfig::default();
            config.max_new_tokens = 6;
            config.temperature = 0.8;
            config.top_k = 5;
            config.top_p = 0.9;
            config.repetition_penalty = 1.1;
            config.seed = Some(1234);
            config
        };
        let seeded = generate_q8(&weights, &cfg, &tokenizer, &rope, "world", &seeded_cfg)
            .expect("seeded golden must succeed");
        println!("SEEDED token_ids={:?}", seeded.token_ids);
        println!(
            "SEEDED stopped={} stop_reason={:?}",
            seeded.stopped, seeded.stop_reason
        );
        println!("SEEDED text={:?}", seeded.text);

        assert!(
            greedy.token_ids.len() >= 2,
            "need at least 2 greedy tokens to derive a mid-stream stop token"
        );
        let stop_tok = greedy.token_ids[1];
        let stop_cfg = {
            let mut config = GenerateConfig::default();
            config.max_new_tokens = 6;
            config.temperature = 0.0;
            config.seed = Some(7);
            config.stop_token_ids = vec![stop_tok];
            config
        };
        let stopped = generate_q8(&weights, &cfg, &tokenizer, &rope, "world", &stop_cfg)
            .expect("stop-token golden must succeed");
        println!("STOP stop_tok={stop_tok}");
        println!("STOP token_ids={:?}", stopped.token_ids);
        println!(
            "STOP stopped={} stop_reason={:?}",
            stopped.stopped, stopped.stop_reason
        );
        println!("STOP text={:?}", stopped.text);

        let one_tok_cfg = {
            let mut config = GenerateConfig::default();
            config.max_new_tokens = 1;
            config.temperature = 0.0;
            config.seed = Some(7);
            config
        };
        let one_tok = generate_q8(&weights, &cfg, &tokenizer, &rope, "world", &one_tok_cfg)
            .expect("max_new_tokens=1 golden must succeed");
        println!("ONE token_ids={:?}", one_tok.token_ids);
        println!(
            "ONE stopped={} stop_reason={:?}",
            one_tok.stopped, one_tok.stop_reason
        );
        println!("ONE text={:?}", one_tok.text);
    }

    /// `generate_q8` greedy decode (`temperature: 0.0`). Values captured from
    /// `print_q8_generate_goldens`; identical to `generate_f16`'s greedy
    /// golden for this fixture; `generate_q8_neon`'s diverges (see the note
    /// on `generate_q8_neon_greedy_golden`).
    ///
    /// Mutation check: changing `max_new_tokens: 6` to `5` must turn
    /// `token_ids` red (truncated sequence). `seed` is not the mutated field
    /// here: at `temperature: 0.0` the sampler takes the degenerate-temperature
    /// argmax short-circuit before the RNG is ever consulted, so a seed change
    /// on a greedy golden cannot move the output.
    #[test]
    fn generate_q8_greedy_golden() {
        let (cfg, weights, rope) = make_nonzero_q8_generate_fixture();
        let tokenizer = nonzero_fixture_tokenizer_q8();
        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.max_new_tokens = 6;
            config.temperature = 0.0;
            config.seed = Some(7);
            config
        };
        let out = generate_q8(&weights, &cfg, &tokenizer, &rope, "world", &gen_cfg)
            .expect("greedy golden must succeed");
        assert_eq!(
            out.prompt_tokens, 5,
            "the prompt must span several prefill positions"
        );
        assert_eq!(out.token_ids, vec![36, 80, 112, 62, 103, 86]);
        assert!(!out.stopped);
        assert_eq!(
            out.stop_reason,
            Some(crate::stop_reason::StopReason::Length)
        );
        assert_eq!(out.text, "aCbkbQa2bHbq");
    }

    /// `generate_q8` with temperature/top_k/top_p/repetition_penalty all set
    /// (seeded sampling, not greedy).
    ///
    /// Mutation check: changing `top_k: 5` to `top_k: 1` must turn `token_ids`
    /// red against this golden.
    #[test]
    fn generate_q8_seeded_sampling_golden() {
        let (cfg, weights, rope) = make_nonzero_q8_generate_fixture();
        let tokenizer = nonzero_fixture_tokenizer_q8();
        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.max_new_tokens = 6;
            config.temperature = 0.8;
            config.top_k = 5;
            config.top_p = 0.9;
            config.repetition_penalty = 1.1;
            config.seed = Some(1234);
            config
        };
        let out = generate_q8(&weights, &cfg, &tokenizer, &rope, "world", &gen_cfg)
            .expect("seeded golden must succeed");
        assert_eq!(out.token_ids, vec![36, 80, 103, 112, 87, 86]);
        assert!(!out.stopped);
        assert_eq!(
            out.stop_reason,
            Some(crate::stop_reason::StopReason::Length)
        );
        assert_eq!(out.text, "aCbkbHbQbrbq");
    }

    /// `generate_q8` stopping on a `stop_token_ids` match. `stop_tok = 80` is
    /// the greedy golden's own second token (see `generate_q8_greedy_golden`),
    /// so this proves an actual decode-loop stop.
    ///
    /// Mutation check: removing `stop_token_ids` must turn
    /// `stopped`/`stop_reason`/`token_ids.len()` red against this golden.
    #[test]
    fn generate_q8_stop_token_golden() {
        let (cfg, weights, rope) = make_nonzero_q8_generate_fixture();
        let tokenizer = nonzero_fixture_tokenizer_q8();
        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.max_new_tokens = 6;
            config.temperature = 0.0;
            config.seed = Some(7);
            config.stop_token_ids = vec![80];
            config
        };
        let out = generate_q8(&weights, &cfg, &tokenizer, &rope, "world", &gen_cfg)
            .expect("stop-token golden must succeed");
        assert_eq!(out.token_ids, vec![36]);
        assert!(out.stopped);
        assert_eq!(out.stop_reason, Some(crate::stop_reason::StopReason::Eos));
        assert_eq!(out.text, "aC");
    }

    /// `generate_q8` with `max_new_tokens: 1`, the boundary case where the
    /// decode loop must stop after exactly one token.
    ///
    /// Mutation check: changing `max_new_tokens` to `2` must turn
    /// `token_ids.len()` red against this golden.
    #[test]
    fn generate_q8_max_new_tokens_one_golden() {
        let (cfg, weights, rope) = make_nonzero_q8_generate_fixture();
        let tokenizer = nonzero_fixture_tokenizer_q8();
        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.max_new_tokens = 1;
            config.temperature = 0.0;
            config.seed = Some(7);
            config
        };
        let out = generate_q8(&weights, &cfg, &tokenizer, &rope, "world", &gen_cfg)
            .expect("max_new_tokens=1 golden must succeed");
        assert_eq!(out.token_ids, vec![36]);
        assert!(!out.stopped);
        assert_eq!(
            out.stop_reason,
            Some(crate::stop_reason::StopReason::Length)
        );
        assert_eq!(out.text, "aC");
    }

    /// The fixture the goldens above use, bundled for the shared standalone-session checks.
    struct SessionFixture {
        cfg: Qwen35Config,
        weights: Q8ModelWeights,
        rope: RopeTable,
        tokenizer: BpeTokenizer,
    }

    impl SessionFixture {
        fn new() -> Self {
            let (cfg, weights, rope) = make_nonzero_q8_generate_fixture();
            Self {
                cfg,
                weights,
                rope,
                tokenizer: nonzero_fixture_tokenizer_q8(),
            }
        }

        fn standalone(&self) -> StandaloneWeights<'_> {
            StandaloneWeights::Q8(&self.weights)
        }

        fn public(
            &self,
            gen_cfg: &GenerateConfig,
        ) -> Result<GenerateOutput, lattice_inference_core::InferenceError> {
            generate_q8(
                &self.weights,
                &self.cfg,
                &self.tokenizer,
                &self.rope,
                "world",
                gen_cfg,
            )
        }

        fn forward(
            &self,
            token_id: u32,
            position: usize,
            gdn_states: &mut [GatedDeltaNetState],
            kv_cache: &mut KvCache,
            scratch: &mut ForwardScratch,
        ) -> Result<(), lattice_inference_core::InferenceError> {
            forward_step_q8(
                &self.weights,
                &self.cfg,
                &self.rope,
                token_id,
                position,
                gdn_states,
                kv_cache,
                scratch,
            );
            Ok(())
        }
    }

    #[test]
    fn standalone_session_matches_recorded_outputs_deterministic_cases() {
        let f = SessionFixture::new();
        for (name, gen_cfg, recorded) in parity::deterministic_cases() {
            parity::assert_matches_recorded(
                &|c| f.public(c),
                f.standalone(),
                &f.cfg,
                &f.tokenizer,
                &f.rope,
                "world",
                name,
                &gen_cfg,
                &recorded,
            );
        }
    }

    #[test]
    fn standalone_session_matches_recorded_outputs_seeded() {
        let f = SessionFixture::new();
        parity::assert_matches_recorded(
            &|c| f.public(c),
            f.standalone(),
            &f.cfg,
            &f.tokenizer,
            &f.rope,
            "world",
            "seeded",
            &parity::seeded_case(),
            &parity::seeded_recorded(),
        );
    }

    #[test]
    fn standalone_skips_unread_prompt_logits() {
        let f = SessionFixture::new();
        parity::assert_unread_logits(f.standalone(), &f.cfg, &f.tokenizer, &f.rope);
    }

    #[test]
    fn standalone_session_logits_match_reference_replay() {
        let f = SessionFixture::new();
        parity::assert_logits_replay(
            f.standalone(),
            &f.cfg,
            &f.tokenizer,
            &f.rope,
            "world",
            &parity::greedy_case(),
            4,
            &|t, p, g, k, s| f.forward(t, p, g, k, s),
        );
    }

    #[test]
    fn standalone_session_rejects_a_stale_prediction() {
        let f = SessionFixture::new();
        parity::assert_rejects_stale_prediction(
            f.standalone(),
            &f.cfg,
            &f.tokenizer,
            &f.rope,
            "world",
            &parity::greedy_case(),
        );
    }

    #[test]
    fn standalone_session_cancellation_precedes_state_change() {
        let f = SessionFixture::new();
        parity::assert_cancellation_precedes_state_change(
            f.standalone(),
            &f.cfg,
            &f.tokenizer,
            &f.rope,
            "world",
            &parity::greedy_case(),
        );
    }

    #[test]
    fn standalone_session_refuses_undeclared_controls() {
        let f = SessionFixture::new();
        parity::assert_refuses_undeclared_controls(
            f.standalone(),
            &f.cfg,
            &f.tokenizer,
            &f.rope,
            "world",
            &parity::greedy_case(),
        );
    }

    #[test]
    fn standalone_session_select_refuses_config_controls() {
        let f = SessionFixture::new();
        parity::assert_select_refuses_config_controls(
            f.standalone(),
            &f.cfg,
            &f.tokenizer,
            &f.rope,
            "world",
            &parity::seeded_case(),
        );
    }

    #[test]
    fn standalone_session_finish_invalidates_the_live_prediction() {
        let f = SessionFixture::new();
        parity::assert_finish_invalidates_the_live_prediction(
            f.standalone(),
            &f.cfg,
            &f.tokenizer,
            &f.rope,
            "world",
            &parity::greedy_case(),
        );
    }

    #[test]
    fn standalone_session_refuses_a_second_prefill() {
        let f = SessionFixture::new();
        parity::assert_second_prefill_is_refused(
            f.standalone(),
            &f.cfg,
            &f.tokenizer,
            &f.rope,
            "world",
            &parity::greedy_case(),
        );
    }

    /// `generate_q8` with `max_new_tokens == 0` must return zero generated tokens
    /// without running a forward pass or sampling anything.
    ///
    /// Mutation check: removing the `max_new_tokens == 0` early return causes
    /// the function to run prefill + sample one token from the logits, so
    /// `generated_tokens` becomes 1 instead of 0 and the assertion fails.
    #[test]
    fn test_generate_q8_max_new_tokens_zero_returns_empty() {
        let (cfg, weights, rope, tokenizer) = zero_layer_q8_fixture();

        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.max_new_tokens = 0;
            config
        };

        let out = generate_q8(&weights, &cfg, &tokenizer, &rope, "h", &gen_cfg)
            .expect("max_new_tokens=0 must succeed, not error");

        assert_eq!(
            out.generated_tokens, 0,
            "max_new_tokens=0 must produce zero generated tokens"
        );
        assert!(
            out.token_ids.is_empty(),
            "max_new_tokens=0 must produce an empty token list"
        );
        assert_eq!(out.prompt_tokens, 1, "prompt 'h' tokenizes to one token");
    }

    /// `generate_q8` must stop on a token in `stop_token_ids` even when that
    /// token differs from `eos_token_id`.
    ///
    /// Setup: all-zero weights → greedy sampling always picks token 0.
    /// Config has eos_token_id=5 (not 0) and stop_token_ids=[0].
    /// With the fix the first sampled token (0) hits the stop list and the
    /// function returns 0 generated tokens.
    ///
    /// Mutation check: reverting `should_stop_token` back to
    /// `next_id == cfg.eos_token_id` causes `0 == 5` to be false, so token 0
    /// is pushed to output and `generated_tokens` becomes ≥ 1.
    #[test]
    fn test_generate_q8_honors_stop_token_ids() {
        let (cfg, weights, rope, tokenizer) = zero_layer_q8_fixture();

        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.max_new_tokens = 4;
            config.stop_token_ids = vec![0]; // token 0 is the stop signal, NOT eos (5)
            config.temperature = 0.0; // greedy: all-zero logits always yield token 0
            config
        };

        let out = generate_q8(&weights, &cfg, &tokenizer, &rope, "h", &gen_cfg)
            .expect("generate_q8 must succeed with valid stop_token_ids");

        assert_eq!(
            out.generated_tokens, 0,
            "stop token 0 must halt generation before any token is emitted"
        );
        assert!(
            out.stopped,
            "stopped flag must be true when a stop token fires"
        );
    }

    /// `generate_q8` must reject a request whose prompt + max_new_tokens exceeds
    /// the RoPE table capacity with a clean error, not an out-of-bounds RoPE
    /// panic. The preflight returns before any weight is read, so an empty
    /// model is sufficient. Mutation check: removing the preflight makes this
    /// `expect_err` fail (the call would panic or run instead).
    #[test]
    fn test_generate_q8_rejects_context_overflow() {
        use std::collections::HashMap;

        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (i, c) in ["h", "e", "l", "o"].iter().enumerate() {
            vocab.insert((*c).to_string(), i as u32);
        }
        let merges = vec![
            ("h".to_string(), "e".to_string()),
            ("he".to_string(), "l".to_string()),
        ];
        let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab, merges).unwrap();

        let cfg = Qwen35Config::qwen35_2b();
        let rope = RopeTable::new(cfg.rope_dim(), 8, cfg.rope_theta);
        let weights = Q8ModelWeights {
            embed_tokens: vec![],
            final_norm: vec![],
            layers: vec![],
        };
        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.max_new_tokens = usize::MAX;
            config
        };

        let err = generate_q8(&weights, &cfg, &tokenizer, &rope, "hello", &gen_cfg)
            .expect_err("request beyond context window must error, not panic");
        let msg = format!("{err}");
        assert!(
            msg.contains("context window"),
            "error must name the context window; got: {msg}"
        );
    }

    /// `generate_q8` must reject an empty prompt with a typed
    /// `Err(Inference("empty prompt"))` before any weight dereference or
    /// state allocation (#856): this is one of the three CPU forward paths
    /// the shared `check_prompt_not_empty` preflight unifies with the four
    /// Metal paths, which used to silently accept an empty prompt and
    /// return an empty `Ok`. See docs/generation-entrypoint-matrix.md row 2.
    ///
    /// Mutation sensitivity: bypassing the shared preparation at this entry
    /// point makes the function proceed past the guard with a
    /// zero-length prompt, either panicking in the prefill/decode loop or
    /// producing a non-`Inference` error — this assert fails either way.
    #[test]
    fn generate_q8_rejects_empty_prompt() {
        use lattice_inference_core::InferenceError;
        use std::collections::HashMap;

        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (i, c) in ["h", "e", "l", "o"].iter().enumerate() {
            vocab.insert((*c).to_string(), i as u32);
        }
        let merges = vec![
            ("h".to_string(), "e".to_string()),
            ("he".to_string(), "l".to_string()),
        ];
        let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab, merges).unwrap();

        let cfg = Qwen35Config::qwen35_2b();
        let rope = RopeTable::new(cfg.rope_dim(), 8, cfg.rope_theta);
        let weights = Q8ModelWeights {
            embed_tokens: vec![],
            final_norm: vec![],
            layers: vec![],
        };
        let gen_cfg = GenerateConfig::default();

        let result = generate_q8(&weights, &cfg, &tokenizer, &rope, "", &gen_cfg);
        assert!(
            matches!(result, Err(InferenceError::Inference(ref msg)) if msg.contains("empty prompt")),
            "generate_q8 must reject an empty prompt with Err(Inference(\"empty \
             prompt\")) (#856); got {result:?}"
        );
    }

    /// A standalone Q8 driver can receive a tokenizer whose vocabulary is
    /// larger than the supplied model config. The boundary ID `vocab_size`
    /// must be rejected before `forward_step_q8` slices the embedding table.
    ///
    /// Mutation sensitivity: removing the shared setup's
    /// `check_prompt_ids_in_vocab` call lets this request reach the unchecked
    /// embedding slice and panic instead of returning `InvalidInput`.
    #[test]
    fn generate_q8_rejects_out_of_vocab_prompt_id() {
        use std::collections::HashMap;

        let (cfg, weights, rope, _tokenizer) = zero_layer_q8_fixture();
        let mut vocab_map: HashMap<String, u32> = HashMap::new();
        for (i, c) in ["h", "e", "l", "o", "w", "r", "d", "!"].iter().enumerate() {
            vocab_map.insert((*c).to_string(), i as u32);
        }
        vocab_map.insert("z".to_string(), cfg.vocab_size as u32);
        let mismatched_tokenizer = BpeTokenizer::from_vocab_and_merges(vocab_map, vec![])
            .expect("tokenizer with an OOV vocab entry still constructs");
        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.max_new_tokens = 1;
            config
        };

        let err = generate_q8(&weights, &cfg, &mismatched_tokenizer, &rope, "z", &gen_cfg)
            .expect_err("an out-of-vocabulary prompt token id must be rejected, not panic");
        assert!(
            matches!(err, lattice_inference_core::InferenceError::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    /// `generate_q8` must reject a `GenerateConfig` that sets `logprobs` with a
    /// typed `InvalidInput` error before sampling any token (#585): this wrapper
    /// has not wired per-step log-probability capture into its decode loop.
    ///
    /// Sibling of `generate_q8_rejects_grammar_config_before_sampling` /
    /// `..._stop_strings_..` / `..._reasoning_budget_..`, which already cover the
    /// other three `StandaloneCpu`-contract guards; this one was the gap.
    /// Mutation sensitivity: removing the `check_logprobs_not_set`
    /// call in `GenerationEntryContract::StandaloneCpu`'s `validate_capabilities`
    /// arm makes the function proceed past the guard and attempt to forward with
    /// empty weights, producing a panic or a non-`InvalidInput` error — this
    /// assert fails either way.
    #[test]
    fn generate_q8_rejects_logprobs_config_before_sampling() {
        use lattice_inference_core::InferenceError;
        use std::collections::HashMap;

        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (i, c) in ["h", "e", "l", "o"].iter().enumerate() {
            vocab.insert((*c).to_string(), i as u32);
        }
        let merges = vec![
            ("h".to_string(), "e".to_string()),
            ("he".to_string(), "l".to_string()),
        ];
        let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab, merges).unwrap();

        let cfg = Qwen35Config::qwen35_2b();
        let rope = RopeTable::new(cfg.rope_dim(), 8, cfg.rope_theta);
        let weights = Q8ModelWeights {
            embed_tokens: vec![],
            final_norm: vec![],
            layers: vec![],
        };

        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.logprobs = Some(0);
            config
        };

        let result = generate_q8(&weights, &cfg, &tokenizer, &rope, "hello", &gen_cfg);
        assert!(
            matches!(
                result,
                Err(InferenceError::InvalidInput(ref message))
                    if message.contains("per-token logprobs are not yet supported")
            ),
            "generate_q8 must fail closed with the exact logprobs-unsupported \
             InvalidInput (#585); got {result:?}"
        );
    }

    /// `generate_q8` must reject a `GenerateConfig` that sets `grammar` with a
    /// typed `InvalidInput` error before sampling any token (#397/#398).
    ///
    /// Before the fix, grammar was silently ignored and unconstrained output was
    /// produced. The guard now fires before any weight dereference or state
    /// allocation, so empty weight vecs are sufficient.
    ///
    /// Mutation sensitivity: removing the `check_grammar_not_set` call makes the
    /// function proceed past the guard and attempt to forward with empty weights,
    /// producing a panic or a non-`InvalidInput` error — this assert fails either way.
    #[test]
    fn generate_q8_rejects_grammar_config_before_sampling() {
        use lattice_grammar::{GrammarEngine, GrammarSpec};
        use lattice_inference_core::InferenceError;
        use std::collections::HashMap;
        use std::sync::Arc;

        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (i, c) in ["h", "e", "l", "o"].iter().enumerate() {
            vocab.insert((*c).to_string(), i as u32);
        }
        let merges = vec![
            ("h".to_string(), "e".to_string()),
            ("he".to_string(), "l".to_string()),
        ];
        let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab, merges).unwrap();

        let cfg = Qwen35Config::qwen35_2b();
        let rope = RopeTable::new(cfg.rope_dim(), 8, cfg.rope_theta);
        let weights = Q8ModelWeights {
            embed_tokens: vec![],
            final_norm: vec![],
            layers: vec![],
        };

        let spec = GrammarSpec::Gbnf("root ::= \"t\" | \"f\"\n".to_string());
        let grammar_vocab = vec![b"t".to_vec(), b"f".to_vec()];
        let engine =
            GrammarEngine::new(&spec, grammar_vocab).expect("trivial grammar must compile");

        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.grammar = Some(Arc::new(engine));
            config
        };

        let result = generate_q8(&weights, &cfg, &tokenizer, &rope, "hello", &gen_cfg);
        assert!(
            matches!(result, Err(InferenceError::InvalidInput(_))),
            "generate_q8 must fail closed with InvalidInput when grammar is set (#397/#398); \
             got {result:?}"
        );
    }

    /// `generate_q8` must reject a `GenerateConfig` that sets `stop_strings` with a
    /// typed `InvalidInput` error before sampling any token (ADR-080 C3, #783).
    ///
    /// Mirrors `generate_q8_rejects_grammar_config_before_sampling`'s structure: the
    /// guard fires before any weight dereference, so empty weight vecs are sufficient.
    ///
    /// Mutation sensitivity: removing the `check_stop_strings_not_set` call makes the
    /// function proceed past the guard and attempt to forward with empty weights,
    /// producing a panic or a non-`InvalidInput` error — this assert fails either way.
    #[test]
    fn generate_q8_rejects_stop_strings_config_before_sampling() {
        use lattice_inference_core::InferenceError;
        use std::collections::HashMap;

        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (i, c) in ["h", "e", "l", "o"].iter().enumerate() {
            vocab.insert((*c).to_string(), i as u32);
        }
        let merges = vec![
            ("h".to_string(), "e".to_string()),
            ("he".to_string(), "l".to_string()),
        ];
        let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab, merges).unwrap();

        let cfg = Qwen35Config::qwen35_2b();
        let rope = RopeTable::new(cfg.rope_dim(), 8, cfg.rope_theta);
        let weights = Q8ModelWeights {
            embed_tokens: vec![],
            final_norm: vec![],
            layers: vec![],
        };

        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.stop_strings = vec!["</s>".to_string()];
            config
        };

        let result = generate_q8(&weights, &cfg, &tokenizer, &rope, "hello", &gen_cfg);
        assert!(
            matches!(result, Err(InferenceError::InvalidInput(_))),
            "generate_q8 must fail closed with InvalidInput when stop_strings is set \
             (ADR-080 C3, #783); got {result:?}"
        );
    }

    /// `generate_q8` must reject a `GenerateConfig` that sets `reasoning_budget` with
    /// a typed `InvalidInput` error before sampling any token (ADR-080 C3, #783).
    ///
    /// Mutation sensitivity: removing the `check_reasoning_budget_not_set` call makes
    /// the function proceed past the guard and attempt to forward with empty weights,
    /// producing a panic or a non-`InvalidInput` error — this assert fails either way.
    #[test]
    fn generate_q8_rejects_reasoning_budget_config_before_sampling() {
        use lattice_inference_core::InferenceError;
        use std::collections::HashMap;

        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (i, c) in ["h", "e", "l", "o"].iter().enumerate() {
            vocab.insert((*c).to_string(), i as u32);
        }
        let merges = vec![
            ("h".to_string(), "e".to_string()),
            ("he".to_string(), "l".to_string()),
        ];
        let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab, merges).unwrap();

        let cfg = Qwen35Config::qwen35_2b();
        let rope = RopeTable::new(cfg.rope_dim(), 8, cfg.rope_theta);
        let weights = Q8ModelWeights {
            embed_tokens: vec![],
            final_norm: vec![],
            layers: vec![],
        };

        let gen_cfg = {
            let mut config = GenerateConfig::default();
            config.reasoning_budget = Some(16);
            config
        };

        let result = generate_q8(&weights, &cfg, &tokenizer, &rope, "hello", &gen_cfg);
        assert!(
            matches!(result, Err(InferenceError::InvalidInput(_))),
            "generate_q8 must fail closed with InvalidInput when reasoning_budget is set \
             (ADR-080 C3, #783); got {result:?}"
        );
    }

    /// Builds a tiny but non-degenerate 2-layer Q8 model (1 linear + 1 full-attention
    /// layer, matching the `Q8NeonModel` fixture in `neon_forward.rs`) with deterministic
    /// non-zero weights via an LCG, so `forward_step_q8` exercises every alloc site
    /// touched by the `ForwardScratch` buffer-reuse change: the full-attention input
    /// copy into `input_tmp`, the `q_and_gate` projection write, `split_q_and_gate`'s
    /// deinterleave into `gate_z`, and the FFN input copy into `input_tmp`.
    pub(super) fn make_nonzero_q8_cpu_test_model() -> (Qwen35Config, Q8ModelWeights, RopeTable) {
        use crate::weights::q8_weights::quantize_matrix;
        use lattice_arch::qwen35_config::LayerType;

        let hidden: usize = 64;
        let vocab: usize = 128;
        let inter: usize = 128;
        let num_attn_heads: usize = 2;
        let num_kv_heads: usize = 1;
        let head_dim: usize = 32;
        let q_dim = num_attn_heads * head_dim; // 64
        let kv_dim = num_kv_heads * head_dim; // 32
        let lin_key_heads: usize = 2;
        let lin_val_heads: usize = 2;
        let lin_key_dim: usize = 32;
        let lin_val_dim: usize = 32;
        let lin_qkv_dim = lin_key_heads * lin_key_dim * 2 + lin_val_heads * lin_val_dim; // 192
        let lin_output_dim = lin_val_heads * lin_val_dim; // 64
        let kernel_size: usize = 4;

        let cfg = Qwen35Config {
            hidden_size: hidden,
            num_hidden_layers: 2,
            vocab_size: vocab,
            intermediate_size: inter,
            rms_norm_eps: 1e-6,
            num_attention_heads: num_attn_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            rope_theta: 10_000.0,
            partial_rotary_factor: 0.5,
            rope_parameters: None,
            linear_num_key_heads: lin_key_heads,
            linear_num_value_heads: Some(lin_val_heads),
            linear_key_head_dim: lin_key_dim,
            linear_value_head_dim: lin_val_dim,
            linear_conv_kernel_dim: kernel_size,
            num_experts: None,
            num_experts_per_tok: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            output_router_logits: false,
            router_aux_loss_coef: None,
            tie_word_embeddings: true,
            full_attention_interval: 2,
            layer_types: vec![LayerType::LinearAttention, LayerType::FullAttention],
            layer_mask: vec![true; 2],
            eos_token_id: 127,
            max_position_embeddings: 512,
            mtp_num_hidden_layers: 0,
            mtp_use_dedicated_embeddings: false,
            quarot_rotation_seed: None,
            vision_config: None,
            image_token_id: None,
            video_token_id: None,
            vision_start_token_id: None,
            vision_end_token_id: None,
        };

        let rope_dim = (head_dim as f32 * cfg.partial_rotary_factor) as usize; // 16
        let rope = RopeTable::new(rope_dim, cfg.max_position_embeddings, cfg.rope_theta);

        // Deterministic weight generator: LCG producing small non-zero floats.
        let mut seed: u64 = 0xdead_beef_cafe_babe;
        let mut next_weight = |n: usize, k: usize| -> crate::weights::q8_weights::Q8Matrix {
            let floats: Vec<f32> = (0..n * k)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    ((seed >> 33) as f32 / u32::MAX as f32) * 0.04 - 0.02
                })
                .collect();
            // LCG output is bounded -- always finite, quantization cannot fail.
            quantize_matrix(&floats, n, k).unwrap()
        };

        let gdn_w = Q8GatedDeltaNetWeights {
            in_proj_qkv: next_weight(lin_qkv_dim, hidden),
            in_proj_z: next_weight(lin_output_dim, hidden),
            in_proj_b: next_weight(lin_key_heads, hidden),
            in_proj_a: next_weight(lin_key_heads, hidden),
            a_log: vec![0.0f32; lin_key_heads],
            dt_bias: vec![0.0f32; lin_key_heads],
            conv1d_weight: vec![0.01f32; lin_qkv_dim * kernel_size],
            conv_dim: lin_qkv_dim,
            kernel_size,
            norm_weight: vec![0.0f32; lin_val_dim],
            out_proj: next_weight(hidden, lin_output_dim),
        };

        let full_w = Q8FullAttentionLayerWeights {
            q_proj: next_weight(2 * q_dim, hidden),
            k_proj: next_weight(kv_dim, hidden),
            v_proj: next_weight(kv_dim, hidden),
            o_proj: next_weight(hidden, q_dim),
            q_norm: vec![0.0f32; head_dim],
            k_norm: vec![0.0f32; head_dim],
        };

        let make_common = |seed: &mut u64| -> Q8CommonLayerWeights {
            let mut nw = |n: usize, k: usize| -> crate::weights::q8_weights::Q8Matrix {
                let floats: Vec<f32> = (0..n * k)
                    .map(|_| {
                        *seed = seed
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        ((*seed >> 33) as f32 / u32::MAX as f32) * 0.04 - 0.02
                    })
                    .collect();
                quantize_matrix(&floats, n, k).unwrap()
            };
            Q8CommonLayerWeights {
                input_layernorm: vec![0.0f32; hidden],
                post_attention_layernorm: vec![0.0f32; hidden],
                gate_proj: nw(inter, hidden),
                up_proj: nw(inter, hidden),
                down_proj: nw(hidden, inter),
            }
        };

        let layers = vec![
            (Q8AttentionWeights::Linear(gdn_w), make_common(&mut seed)),
            (Q8AttentionWeights::Full(full_w), make_common(&mut seed)),
        ];

        let embed_tokens: Vec<f32> = (0..vocab * hidden)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((seed >> 33) as f32 / u32::MAX as f32) * 0.04 - 0.02
            })
            .collect();

        let weights = Q8ModelWeights {
            embed_tokens,
            final_norm: vec![0.0f32; hidden],
            layers,
        };

        (cfg, weights, rope)
    }

    /// End-to-end regression guard for the `ForwardScratch` buffer-reuse change in
    /// `full_attention_step_q8` and `ffn_step_q8` (#416): decodes two real Q8 steps
    /// (position 0, then position 1 -- first-token vs subsequent-token) and checks
    /// that reusing the four touched scratch buffers (`input_tmp`, `q_and_gate`,
    /// `gate_z` via `split_q_and_gate`, and `input_tmp` again for the FFN) across
    /// calls never leaks stale data into the result.
    ///
    /// Design: run the same two-step decode twice, once starting from a pristine
    /// `ForwardScratch` and once starting from a `ForwardScratch` already "dirtied"
    /// by a prior unrelated decode (`gdn_states`/`kv_cache` are fresh each time, so
    /// only the scratch buffers carry over). Every alloc site this change touches
    /// writes into a scratch buffer that previously came from a freshly allocated,
    /// often implicitly-zeroed `Vec`; a buffer-reuse bug that under- or
    /// mis-writes a reused region would surface as `dirty != pristine` here even
    /// though both runs use identical model weights and identical input tokens.
    #[test]
    fn test_forward_step_q8_decode_survives_dirty_scratch_reuse() {
        let (cfg, weights, rope) = make_nonzero_q8_cpu_test_model();
        let num_linear = cfg.num_linear_attention_layers();
        let num_full = cfg.num_full_attention_layers();

        let decode_two_steps = |scratch: &mut ForwardScratch| -> Vec<f32> {
            let mut gdn_states: Vec<GatedDeltaNetState> = (0..num_linear)
                .map(|_| GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(&cfg)))
                .collect();
            let mut kv_cache = KvCache::new(num_full);

            // First token: exercises `ensure_capacity`'s first-call resize path.
            forward_step_q8(
                &weights,
                &cfg,
                &rope,
                7,
                0,
                &mut gdn_states,
                &mut kv_cache,
                scratch,
            );
            kv_cache.seq_len += 1;
            // Second token: subsequent-token decode reusing the same scratch buffers.
            forward_step_q8(
                &weights,
                &cfg,
                &rope,
                11,
                1,
                &mut gdn_states,
                &mut kv_cache,
                scratch,
            );

            scratch.logits[..16].to_vec()
        };

        let mut pristine_scratch = ForwardScratch::new();
        let pristine = decode_two_steps(&mut pristine_scratch);

        let mut dirtied_scratch = ForwardScratch::new();
        let _ = decode_two_steps(&mut dirtied_scratch); // warm up: dirty every scratch buffer
        let dirty = decode_two_steps(&mut dirtied_scratch); // decode again, same scratch object

        assert_eq!(
            pristine, dirty,
            "decoding through a previously-used ForwardScratch must produce identical logits \
             to a pristine scratch -- a buffer-reuse bug in the Q8 decode alloc sites (#416) \
             would leak stale data here"
        );

        assert!(
            pristine.iter().any(|&v| v.abs() > 1e-9),
            "all 16 logits are zero -- check weight generation"
        );
        for (i, &v) in pristine.iter().enumerate() {
            assert!(v.is_finite(), "logit[{i}] is not finite: {v}");
        }

        // Golden bit-identical values captured from this deterministic fixture.
        // Regenerate by temporarily printing `pristine` if the fixture or the
        // production Q8 decode math intentionally changes.
        let expected: [f32; 16] = [
            0.6030709, 0.6551996, 0.60194814, 0.64469767, 0.69641805, 0.5887781, 0.62342393,
            0.6259914, 0.65434885, 0.74827236, 0.69311845, 0.7374152, 0.6237912, 0.65976304,
            0.6478549, 0.68329644,
        ];
        for (i, (&actual, &exp)) in pristine.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - exp).abs() <= 1e-6,
                "logit[{i}] mismatch: actual={actual:.8}, expected={exp:.8}"
            );
        }
    }
}

#[cfg(all(test, feature = "gdn-state-observer"))]
#[path = "cpu_q8/observer_tests.rs"]
mod observer_tests;
