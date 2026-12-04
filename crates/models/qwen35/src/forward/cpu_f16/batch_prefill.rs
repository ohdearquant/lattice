//! Prompt prefill for the f16 CPU forward pass, one chunk of positions at a
//! time and one layer at a time within a chunk.
//!
//! Each projection of a layer is one [`matmul_bt_f16`] call over all the rows
//! of the chunk, except a mixture-of-experts feed-forward block, which routes
//! each position on its own through the single-token step's expert code. The
//! GatedDeltaNet recurrence, the causal attention over the
//! KV cache, the norms and the residual adds stay per position and run the
//! same code as the single-token step, so a chunk of one position computes
//! exactly what that step computes; a wider chunk differs from it only by the
//! rounding of the batched matrix products.

use super::{
    cache_idx_of, check_injected_row, full_attention_core_f16, gdn_recurrence_f16, moe_ffn_step_f16,
};
use crate::attention::gdn::GatedDeltaNetState;
use crate::model::qwen35::{ForwardScratch, KvCache, qwen35_rms_norm};
use crate::weights::f16_weights::{
    F16AttentionWeights, F16FeedForwardWeights, F16FullAttentionLayerWeights,
    F16GatedDeltaNetWeights, F16ModelWeights, f16_to_f32_slice, matmul_bt_f16,
};
use lattice_arch::qwen35_config::Qwen35Config;
use lattice_compute::forward::cpu::{elementwise_mul, silu_inplace};
use lattice_compute::rope::RopeTable;
use lattice_inference_core::InferenceError;

/// Positions per chunk. Bounds the row buffers (the widest is
/// `chunk * intermediate_size` floats). On macOS [`matmul_bt_f16`] converts
/// each f16 weight tile once per call and runs one sgemm over all the rows,
/// so a wider chunk shares that conversion across more rows. On other
/// targets it converts the weights again for every row, so the chunk changes
/// the order of the work but not its amount.
pub(super) const PREFILL_CHUNK_TOKENS: usize = 256;

/// One prompt position: its token id, the row that replaces its embedding
/// lookup when it is an image slot, and its M-RoPE cos/sin rows when the
/// request carries an image.
pub(super) struct PrefillToken<'a> {
    pub(super) token_id: u32,
    pub(super) injected: Option<&'a [f32]>,
    pub(super) cos_sin: Option<(&'a [f32], &'a [f32])>,
}

/// Row-major `[rows, width]` buffers for one chunk, reused across chunks.
#[derive(Default)]
struct ChunkRows {
    hidden: Vec<f32>,
    residual: Vec<f32>,
    normed: Vec<f32>,
    mixer_out: Vec<f32>,
    ffn_out: Vec<f32>,
    proj_qkv: Vec<f32>,
    proj_z: Vec<f32>,
    proj_beta: Vec<f32>,
    proj_alpha: Vec<f32>,
    proj_q_gate: Vec<f32>,
    proj_k: Vec<f32>,
    proj_v: Vec<f32>,
    head_out: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
}

fn set_len(buf: &mut Vec<f32>, n: usize) {
    buf.clear();
    buf.resize(n, 0.0);
}

/// Run every position of `tokens` through the decoder, advancing `gdn_states`
/// and `kv_cache` as the token-by-token step does, and return each position's
/// final-norm hidden state as a flat `[tokens.len() * hidden_size]` buffer.
/// `chunk_tokens` is the number of positions batched per matrix product.
/// The first token takes position `kv_cache.seq_len`, so a fresh prompt
/// passes an empty cache; on return `seq_len` has advanced by `tokens.len()`.
/// An injected row of the wrong length or with a non-finite value is refused
/// before the first chunk runs, so that refusal leaves `gdn_states` and
/// `kv_cache` as they were passed in.
pub(super) fn prefill_hidden_f16(
    weights: &F16ModelWeights,
    cfg: &Qwen35Config,
    rope: &RopeTable,
    tokens: &[PrefillToken<'_>],
    gdn_states: &mut [GatedDeltaNetState],
    kv_cache: &mut KvCache,
    chunk_tokens: usize,
) -> Result<Vec<f32>, InferenceError> {
    if chunk_tokens == 0 {
        return Err(InferenceError::InvalidInput(
            "prefill chunk size must be at least 1".to_string(),
        ));
    }
    let hidden = cfg.hidden_size;
    for injected in tokens.iter().filter_map(|token| token.injected) {
        check_injected_row(injected, hidden)?;
    }
    let mut scratch = ForwardScratch::new();
    let mut rows = ChunkRows::default();
    let mut out = Vec::with_capacity(tokens.len() * hidden);
    let mut start = kv_cache.seq_len;
    for chunk in tokens.chunks(chunk_tokens) {
        prefill_chunk(
            weights,
            cfg,
            rope,
            chunk,
            start,
            gdn_states,
            kv_cache,
            &mut scratch,
            &mut rows,
        )?;
        out.extend_from_slice(&rows.hidden);
        start += chunk.len();
    }
    kv_cache.seq_len = start;
    Ok(out)
}

/// One chunk whose first position is `start`. Leaves the chunk's final-norm
/// hidden states in `rows.hidden`.
#[allow(clippy::too_many_arguments)]
fn prefill_chunk(
    weights: &F16ModelWeights,
    cfg: &Qwen35Config,
    rope: &RopeTable,
    chunk: &[PrefillToken<'_>],
    start: usize,
    gdn_states: &mut [GatedDeltaNetState],
    kv_cache: &mut KvCache,
    scratch: &mut ForwardScratch,
    rows: &mut ChunkRows,
) -> Result<(), InferenceError> {
    let hidden = cfg.hidden_size;
    let m = chunk.len();
    let eps = cfg.rms_norm_eps;
    scratch.ensure_capacity(cfg, start + m);

    set_len(&mut rows.hidden, m * hidden);
    for (token, row) in chunk.iter().zip(rows.hidden.chunks_exact_mut(hidden)) {
        match token.injected {
            Some(injected) => {
                check_injected_row(injected, hidden)?;
                row.copy_from_slice(injected);
            }
            None => {
                let embed_start = token.token_id as usize * hidden;
                f16_to_f32_slice(
                    &weights.embed_tokens[embed_start..embed_start + hidden],
                    row,
                );
            }
        }
    }

    let mut linear_idx = 0usize;
    let mut full_idx = 0usize;
    for layer_i in 0..cfg.num_hidden_layers {
        let (attn_weights, common) = &weights.layers[layer_i];

        rows.residual.clone_from(&rows.hidden);
        rows.normed.clone_from(&rows.hidden);
        for row in rows.normed.chunks_exact_mut(hidden) {
            qwen35_rms_norm(row, &common.input_layernorm, hidden, eps);
        }

        match attn_weights {
            F16AttentionWeights::Linear(gdn_w) => {
                linear_attention_rows(
                    gdn_w,
                    &mut gdn_states[linear_idx],
                    cfg,
                    scratch,
                    rows,
                    m,
                    layer_i,
                    start,
                );
                linear_idx += 1;
            }
            F16AttentionWeights::Full(full_w) => {
                full_attention_rows(
                    full_w,
                    cache_idx_of(full_idx),
                    kv_cache,
                    cfg,
                    rope,
                    chunk,
                    scratch,
                    rows,
                    start,
                );
                full_idx += 1;
            }
        }

        for ((h, &r), &a) in rows
            .hidden
            .iter_mut()
            .zip(&rows.residual)
            .zip(&rows.mixer_out)
        {
            *h = r + a;
        }

        rows.residual.clone_from(&rows.hidden);
        rows.normed.clone_from(&rows.hidden);
        for row in rows.normed.chunks_exact_mut(hidden) {
            qwen35_rms_norm(row, &common.post_attention_layernorm, hidden, eps);
        }

        match &common.ffn {
            F16FeedForwardWeights::Dense {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                let inter = cfg.intermediate_size;
                set_len(&mut rows.gate, m * inter);
                set_len(&mut rows.up, m * inter);
                set_len(&mut rows.ffn_out, m * hidden);
                matmul_bt_f16(&rows.normed, gate_proj, &mut rows.gate, m, hidden, inter);
                matmul_bt_f16(&rows.normed, up_proj, &mut rows.up, m, hidden, inter);
                for (gate, up) in rows
                    .gate
                    .chunks_exact_mut(inter)
                    .zip(rows.up.chunks_exact(inter))
                {
                    silu_inplace(gate);
                    elementwise_mul(gate, up);
                }
                matmul_bt_f16(&rows.gate, down_proj, &mut rows.ffn_out, m, inter, hidden);
            }
            F16FeedForwardWeights::Moe(moe) => {
                set_len(&mut rows.ffn_out, m * hidden);
                for (input, output) in rows
                    .normed
                    .chunks_exact(hidden)
                    .zip(rows.ffn_out.chunks_exact_mut(hidden))
                {
                    scratch.ffn_out[..hidden].copy_from_slice(input);
                    moe_ffn_step_f16(moe, scratch, hidden);
                    output.copy_from_slice(&scratch.ffn_out[..hidden]);
                }
            }
        }

        for ((h, &r), &f) in rows
            .hidden
            .iter_mut()
            .zip(&rows.residual)
            .zip(&rows.ffn_out)
        {
            *h = r + f;
        }
    }

    for row in rows.hidden.chunks_exact_mut(hidden) {
        qwen35_rms_norm(row, &weights.final_norm, hidden, eps);
    }
    Ok(())
}

/// GatedDeltaNet over the chunk: batched input projections of `rows.normed`,
/// the recurrence one position at a time, then the batched output projection
/// into `rows.mixer_out`.
#[allow(clippy::too_many_arguments)]
fn linear_attention_rows(
    weights: &F16GatedDeltaNetWeights,
    state: &mut GatedDeltaNetState,
    cfg: &Qwen35Config,
    scratch: &mut ForwardScratch,
    rows: &mut ChunkRows,
    m: usize,
    layer_i: usize,
    start: usize,
) {
    let hidden = cfg.hidden_size;
    let value_heads = cfg.linear_num_value_heads();
    let qkv_dim = cfg.linear_qkv_dim();
    let output_dim = cfg.linear_output_dim();
    let gdn = &mut scratch.gdn_scratch;
    gdn.ensure_capacity(
        qkv_dim,
        output_dim,
        value_heads,
        cfg.linear_key_head_dim,
        cfg.linear_value_head_dim,
    );

    set_len(&mut rows.proj_qkv, m * qkv_dim);
    set_len(&mut rows.proj_z, m * output_dim);
    set_len(&mut rows.proj_beta, m * value_heads);
    set_len(&mut rows.proj_alpha, m * value_heads);
    let normed = &rows.normed;
    matmul_bt_f16(
        normed,
        &weights.in_proj_qkv,
        &mut rows.proj_qkv,
        m,
        hidden,
        qkv_dim,
    );
    matmul_bt_f16(
        normed,
        &weights.in_proj_z,
        &mut rows.proj_z,
        m,
        hidden,
        output_dim,
    );
    matmul_bt_f16(
        normed,
        &weights.in_proj_b,
        &mut rows.proj_beta,
        m,
        hidden,
        value_heads,
    );
    matmul_bt_f16(
        normed,
        &weights.in_proj_a,
        &mut rows.proj_alpha,
        m,
        hidden,
        value_heads,
    );

    set_len(&mut rows.head_out, m * output_dim);
    for i in 0..m {
        gdn.qkv_proj[..qkv_dim].copy_from_slice(&rows.proj_qkv[i * qkv_dim..(i + 1) * qkv_dim]);
        gdn.z_proj[..output_dim]
            .copy_from_slice(&rows.proj_z[i * output_dim..(i + 1) * output_dim]);
        gdn.beta_proj[..value_heads]
            .copy_from_slice(&rows.proj_beta[i * value_heads..(i + 1) * value_heads]);
        gdn.alpha_proj[..value_heads]
            .copy_from_slice(&rows.proj_alpha[i * value_heads..(i + 1) * value_heads]);
        gdn_recurrence_f16(state, weights, cfg, gdn);
        #[cfg(feature = "gdn-state-observer")]
        crate::gdn_state_observer::observe(layer_i, start + i, state, cfg);
        rows.head_out[i * output_dim..(i + 1) * output_dim]
            .copy_from_slice(&gdn.gated_norm_buf[..output_dim]);
    }
    #[cfg(not(feature = "gdn-state-observer"))]
    let _ = (layer_i, start);

    set_len(&mut rows.mixer_out, m * hidden);
    matmul_bt_f16(
        &rows.head_out,
        &weights.out_proj,
        &mut rows.mixer_out,
        m,
        output_dim,
        hidden,
    );
}

/// Gated full attention over the chunk: batched Q, K and V projections of
/// `rows.normed`, then per position the norms, rotary embedding, KV append
/// and causal attention, then the batched output projection into
/// `rows.mixer_out`. Position `start + i` attends over the `start + i`
/// positions already cached plus itself; `kv_cache.seq_len` is left alone,
/// because a position counts only once every layer has run it.
#[allow(clippy::too_many_arguments)]
fn full_attention_rows(
    weights: &F16FullAttentionLayerWeights,
    cache_idx: usize,
    kv_cache: &mut KvCache,
    cfg: &Qwen35Config,
    rope: &RopeTable,
    chunk: &[PrefillToken<'_>],
    scratch: &mut ForwardScratch,
    rows: &mut ChunkRows,
    start: usize,
) {
    let hidden = cfg.hidden_size;
    let m = chunk.len();
    let q_dim = cfg.full_q_dim();
    let q_proj_dim = 2 * q_dim;
    let kv_dim = cfg.full_kv_dim();

    set_len(&mut rows.proj_q_gate, m * q_proj_dim);
    set_len(&mut rows.proj_k, m * kv_dim);
    set_len(&mut rows.proj_v, m * kv_dim);
    let normed = &rows.normed;
    matmul_bt_f16(
        normed,
        &weights.q_proj,
        &mut rows.proj_q_gate,
        m,
        hidden,
        q_proj_dim,
    );
    matmul_bt_f16(normed, &weights.k_proj, &mut rows.proj_k, m, hidden, kv_dim);
    matmul_bt_f16(normed, &weights.v_proj, &mut rows.proj_v, m, hidden, kv_dim);

    set_len(&mut rows.head_out, m * q_dim);
    for (i, token) in chunk.iter().enumerate() {
        scratch.k_buf[..kv_dim].copy_from_slice(&rows.proj_k[i * kv_dim..(i + 1) * kv_dim]);
        scratch.v_buf[..kv_dim].copy_from_slice(&rows.proj_v[i * kv_dim..(i + 1) * kv_dim]);
        full_attention_core_f16(
            weights,
            &rows.proj_q_gate[i * q_proj_dim..(i + 1) * q_proj_dim],
            cache_idx,
            start + i,
            start + i,
            kv_cache,
            scratch,
            cfg,
            rope,
            token.cos_sin,
        );
        rows.head_out[i * q_dim..(i + 1) * q_dim].copy_from_slice(&scratch.context[..q_dim]);
    }

    set_len(&mut rows.mixer_out, m * hidden);
    matmul_bt_f16(
        &rows.head_out,
        &weights.o_proj,
        &mut rows.mixer_out,
        m,
        q_dim,
        hidden,
    );
}
