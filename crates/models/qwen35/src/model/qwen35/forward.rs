//! Qwen3.5 forward implementation, including `forward_step`, attention dispatch, full attention, and dense FFN paths.
use super::cache::{ForwardScratch, KvCache};
use super::model::Qwen35Model;
use super::moe::moe_ffn_step;
use super::norm::qwen35_rms_norm;
use super::weights::{
    AttentionView, AttentionWeights, CommonLayerWeights, DenseFfnWeights, FeedForwardWeights,
    FullAttentionLayerWeights,
};
use crate::attention::gdn::GatedDeltaNetState;
use crate::attention::gdn_fused::gated_delta_net_step_fused_view;
use lattice_compute::attention::gated::apply_sigmoid_gate;
use lattice_compute::forward::cpu::{elementwise_mul, silu_inplace};

#[cfg(test)]
thread_local! {
    pub(super) static FORWARD_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Qwen35Model {
    /// Single-token forward pass. Writes logits into scratch.logits.
    ///
    /// # Panics
    ///
    /// Panics if `token_id >= vocab_size`. The tokenizer-bounded generate path
    /// never triggers this; it can only be reached by a library consumer calling
    /// the raw entry point with an out-of-vocabulary id.
    pub(crate) fn forward_step(
        &self,
        token_id: u32,
        position: usize,
        gdn_states: &mut [GatedDeltaNetState],
        kv_cache: &mut KvCache,
        scratch: &mut ForwardScratch,
    ) {
        #[cfg(test)]
        FORWARD_STEPS.set(FORWARD_STEPS.get() + 1);
        let cfg = &self.config;
        let hidden = cfg.hidden_size;

        assert!(
            (token_id as usize) < cfg.vocab_size,
            "token_id {token_id} out of range: vocab_size is {}",
            cfg.vocab_size,
        );

        scratch.ensure_capacity(cfg, kv_cache.seq_len + 1);

        self.weights
            .embed_tokens
            .copy_row_into(token_id as usize, &mut scratch.hidden[..hidden]);

        let mut linear_idx = 0usize;
        let mut full_idx = 0usize;

        for layer_i in 0..cfg.num_hidden_layers {
            let (attn_weights, common) = &self.weights.layers[layer_i];

            scratch.residual[..hidden].copy_from_slice(&scratch.hidden[..hidden]);

            qwen35_rms_norm(
                &mut scratch.hidden[..hidden],
                &common.input_layernorm,
                hidden,
                cfg.rms_norm_eps,
            );

            self.run_attention_layer(
                layer_i,
                attn_weights,
                &mut linear_idx,
                &mut full_idx,
                position,
                gdn_states,
                kv_cache,
                scratch,
                hidden,
            );

            // Differential-test / trainer tap: scratch.residual holds the
            // pre-input-layernorm residual h_in entering this layer (saved at
            // line 39, untouched by the Full path); scratch.attn_out holds the
            // gated o_proj output. h_in lets the trainer recompute
            // h_mid = h_in + attn_out as LoRA changes; the diff test recomputes
            // normed = rms_norm(h_in) and checks materialised attn == attn_out.
            #[cfg(feature = "train-backward")]
            if scratch.capture_attn_layer == Some(layer_i) {
                scratch
                    .captured_attn_input
                    .extend_from_slice(&scratch.residual[..hidden]);
                scratch
                    .captured_attn_out
                    .extend_from_slice(&scratch.attn_out[..hidden]);
            }

            for i in 0..hidden {
                scratch.hidden[i] = scratch.residual[i] + scratch.attn_out[i];
            }

            scratch.residual[..hidden].copy_from_slice(&scratch.hidden[..hidden]);

            qwen35_rms_norm(
                &mut scratch.hidden[..hidden],
                &common.post_attention_layernorm,
                hidden,
                cfg.rms_norm_eps,
            );

            scratch.ffn_out[..hidden].copy_from_slice(&scratch.hidden[..hidden]);
            self.run_ffn_layer(layer_i, common, scratch, hidden);

            for i in 0..hidden {
                scratch.hidden[i] = scratch.residual[i] + scratch.ffn_out[i];
            }
        }

        qwen35_rms_norm(
            &mut scratch.hidden[..hidden],
            &self.weights.final_norm,
            hidden,
            cfg.rms_norm_eps,
        );

        self.weights.logits_weight().matmul_bt(
            &scratch.hidden[..hidden],
            &mut scratch.logits[..cfg.vocab_size],
            1,
            hidden,
            cfg.vocab_size,
            &mut scratch.bf16,
        );
    }

    /// Keep this sequence aligned with `forward_step`; per-position hidden-state
    /// equivalence tests guard against drift before the separate row projection.
    pub(super) fn forward_hidden_step(
        &self,
        token_id: u32,
        position: usize,
        gdn_states: &mut [GatedDeltaNetState],
        kv_cache: &mut KvCache,
        scratch: &mut ForwardScratch,
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;

        assert!(
            (token_id as usize) < cfg.vocab_size,
            "token_id {token_id} out of range: vocab_size is {}",
            cfg.vocab_size,
        );

        scratch.ensure_capacity(cfg, kv_cache.seq_len + 1);

        self.weights
            .embed_tokens
            .copy_row_into(token_id as usize, &mut scratch.hidden[..hidden]);

        let mut linear_idx = 0usize;
        let mut full_idx = 0usize;

        for layer_i in 0..cfg.num_hidden_layers {
            let (attn_weights, common) = &self.weights.layers[layer_i];

            scratch.residual[..hidden].copy_from_slice(&scratch.hidden[..hidden]);

            qwen35_rms_norm(
                &mut scratch.hidden[..hidden],
                &common.input_layernorm,
                hidden,
                cfg.rms_norm_eps,
            );

            self.run_attention_layer(
                layer_i,
                attn_weights,
                &mut linear_idx,
                &mut full_idx,
                position,
                gdn_states,
                kv_cache,
                scratch,
                hidden,
            );

            for i in 0..hidden {
                scratch.hidden[i] = scratch.residual[i] + scratch.attn_out[i];
            }

            scratch.residual[..hidden].copy_from_slice(&scratch.hidden[..hidden]);

            qwen35_rms_norm(
                &mut scratch.hidden[..hidden],
                &common.post_attention_layernorm,
                hidden,
                cfg.rms_norm_eps,
            );

            scratch.ffn_out[..hidden].copy_from_slice(&scratch.hidden[..hidden]);
            self.run_ffn_layer(layer_i, common, scratch, hidden);

            for i in 0..hidden {
                scratch.hidden[i] = scratch.residual[i] + scratch.ffn_out[i];
            }
        }

        qwen35_rms_norm(
            &mut scratch.hidden[..hidden],
            &self.weights.final_norm,
            hidden,
            cfg.rms_norm_eps,
        );
    }

    fn run_attention_layer(
        &self,
        layer_i: usize,
        attn_weights: &AttentionWeights,
        linear_idx: &mut usize,
        full_idx: &mut usize,
        position: usize,
        gdn_states: &mut [GatedDeltaNetState],
        kv_cache: &mut KvCache,
        scratch: &mut ForwardScratch,
        hidden: usize,
    ) {
        match attn_weights.view() {
            AttentionView::Linear(gdn_w) => {
                gated_delta_net_step_fused_view(
                    &scratch.hidden[..hidden],
                    &mut gdn_states[*linear_idx],
                    &gdn_w,
                    &self.config,
                    &mut scratch.gdn_scratch,
                    &mut scratch.attn_out[..hidden],
                    self.lora.as_ref(),
                    layer_i,
                );
                #[cfg(feature = "gdn-state-observer")]
                crate::gdn_state_observer::observe(
                    layer_i,
                    position,
                    &gdn_states[*linear_idx],
                    &self.config,
                );
                *linear_idx += 1;
            }
            AttentionView::Full(full_w) => {
                scratch.attn_out[..hidden].copy_from_slice(&scratch.hidden[..hidden]);
                self.full_attention_step_from_attn_out(
                    full_w, *full_idx, layer_i, position, kv_cache, scratch, hidden,
                );
                *full_idx += 1;
            }
        }
    }

    fn run_ffn_layer(
        &self,
        layer_i: usize,
        common: &CommonLayerWeights,
        scratch: &mut ForwardScratch,
        hidden: usize,
    ) {
        match &common.ffn {
            FeedForwardWeights::Dense(dense) => {
                self.dense_ffn_step_from_ffn_out(dense, layer_i, scratch, hidden);
            }
            FeedForwardWeights::Moe(moe) => {
                moe_ffn_step(moe, scratch, hidden);
            }
        }
    }

    /// Full GQA attention for a single token (decode step).
    /// Input is read from scratch.attn_out[..hidden], output written back to scratch.attn_out[..hidden].
    pub(super) fn full_attention_step_from_attn_out(
        &self,
        weights: &FullAttentionLayerWeights,
        cache_idx: usize,
        layer_idx: usize,
        position: usize,
        kv_cache: &mut KvCache,
        scratch: &mut ForwardScratch,
        hidden: usize,
    ) {
        let cfg = &self.config;
        let q_dim = cfg.full_q_dim();
        let kv_dim = cfg.full_kv_dim();
        let head_dim = cfg.head_dim;
        let num_q_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let rope_dim = cfg.rope_dim();

        self.project_qkv(
            weights,
            layer_idx,
            scratch,
            hidden,
            q_dim,
            kv_dim,
            head_dim,
            num_q_heads,
            num_kv_heads,
        );

        self.normalize_and_rope(
            weights,
            position,
            scratch,
            head_dim,
            num_q_heads,
            num_kv_heads,
            rope_dim,
            kv_dim,
        );

        kv_cache.append_kv(
            cache_idx,
            &scratch.k_buf[..kv_dim],
            &scratch.v_buf[..kv_dim],
        );
        let cur_seq_len = kv_cache.seq_len + 1;

        self.compute_attention_context(
            kv_cache,
            cache_idx,
            scratch,
            cur_seq_len,
            q_dim,
            kv_dim,
            head_dim,
            num_q_heads,
            num_kv_heads,
        );

        apply_sigmoid_gate(&mut scratch.context[..q_dim], &scratch.gate_z[..q_dim]);

        weights.o_proj.matmul_bt(
            &scratch.context[..q_dim],
            &mut scratch.attn_out[..hidden],
            1,
            q_dim,
            hidden,
            &mut scratch.bf16,
        );
        self.lora.apply(
            layer_idx,
            "o_proj",
            &scratch.context[..q_dim],
            &mut scratch.attn_out[..hidden],
        );
    }

    fn project_qkv(
        &self,
        weights: &FullAttentionLayerWeights,
        layer_idx: usize,
        scratch: &mut ForwardScratch,
        hidden: usize,
        q_dim: usize,
        kv_dim: usize,
        head_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
    ) {
        let q_proj_dim = 2 * q_dim;
        scratch.ensure_decode_capacity(hidden, q_proj_dim, q_dim, self.config.intermediate_size);
        scratch.input_tmp[..hidden].copy_from_slice(&scratch.attn_out[..hidden]);
        let input = &scratch.input_tmp[..hidden];
        let q_and_gate = &mut scratch.q_and_gate[..q_proj_dim];
        weights
            .q_proj
            .matmul_bt(input, q_and_gate, 1, hidden, q_proj_dim, &mut scratch.bf16);
        self.lora.apply(layer_idx, "q_proj", input, q_and_gate);

        scratch.split_q_and_gate(num_q_heads, head_dim);

        let input = &scratch.input_tmp[..hidden];
        weights.k_proj.matmul_bt(
            input,
            &mut scratch.k_buf[..kv_dim],
            1,
            hidden,
            kv_dim,
            &mut scratch.bf16,
        );
        self.lora
            .apply(layer_idx, "k_proj", input, &mut scratch.k_buf[..kv_dim]);
        weights.v_proj.matmul_bt(
            input,
            &mut scratch.v_buf[..kv_dim],
            1,
            hidden,
            kv_dim,
            &mut scratch.bf16,
        );
        self.lora
            .apply(layer_idx, "v_proj", input, &mut scratch.v_buf[..kv_dim]);

        let cfg = &self.config;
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
    }

    fn normalize_and_rope(
        &self,
        _weights: &FullAttentionLayerWeights,
        position: usize,
        scratch: &mut ForwardScratch,
        head_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        rope_dim: usize,
        _kv_dim: usize,
    ) {
        for h in 0..num_q_heads {
            let start = h * head_dim;
            self.apply_partial_rope(
                &mut scratch.q_buf[start..start + head_dim],
                position,
                rope_dim,
            );
        }
        for h in 0..num_kv_heads {
            let start = h * head_dim;
            self.apply_partial_rope(
                &mut scratch.k_buf[start..start + head_dim],
                position,
                rope_dim,
            );
        }
    }

    fn compute_attention_context(
        &self,
        kv_cache: &KvCache,
        cache_idx: usize,
        scratch: &mut ForwardScratch,
        cur_seq_len: usize,
        q_dim: usize,
        kv_dim: usize,
        head_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
    ) {
        let groups = num_q_heads / num_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let k_cache = &kv_cache.k[cache_idx];
        let v_cache = &kv_cache.v[cache_idx];

        for qh in 0..num_q_heads {
            let kvh = qh / groups;
            let q_off = qh * head_dim;
            let q = &scratch.q_buf[q_off..q_off + head_dim];

            let scores_start = qh * cur_seq_len;

            for t in 0..cur_seq_len {
                let k_off = t * kv_dim + kvh * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[d] * k_cache[k_off + d];
                }
                scratch.scores[scores_start + t] = dot * scale;
            }

            decode_context_softmax_row(
                &mut scratch.scores[scores_start..scores_start + cur_seq_len],
            );

            let ctx_off = qh * head_dim;
            lattice_compute::attention::decode::accumulate_value_row(
                &mut scratch.context[ctx_off..ctx_off + head_dim],
                &scratch.scores[scores_start..scores_start + cur_seq_len],
                v_cache,
                kv_dim,
                kvh * head_dim,
            );
        }
        let _ = q_dim; // used by caller for gate_z
    }

    /// Apply partial RoPE with STRIDE-HALF (HF rotate_half / MLX traditional=False) pairing.
    /// Pairs are (i, half+i) for i in 0..half. The `mrope_interleaved` flag in config
    /// applies only to multimodal-position interleaving (M-RoPE sections); for 1-D text
    /// positions, Qwen3.5 uses standard stride-half pairing (verified empirically against
    /// MLX nn.RoPE(traditional=False) — diff ~1e-5 with stride-half, ~70 with interleaved).
    /// Only the first `rope_dim` dimensions are rotated.
    pub(crate) fn apply_partial_rope(
        &self,
        head_vec: &mut [f32],
        position: usize,
        rope_dim: usize,
    ) {
        let half = rope_dim / 2;
        let base = position * half;
        for i in 0..half {
            let cos_val = self.rope.cos_at(base + i);
            let sin_val = self.rope.sin_at(base + i);
            let x0 = head_vec[i];
            let x1 = head_vec[half + i];
            head_vec[i] = x0 * cos_val - x1 * sin_val;
            head_vec[half + i] = x0 * sin_val + x1 * cos_val;
        }
    }

    /// Dense SwiGLU FFN step.
    /// Input is read from scratch.ffn_out[..hidden], output written back to scratch.ffn_out[..hidden].
    pub(super) fn dense_ffn_step_from_ffn_out(
        &self,
        dense: &DenseFfnWeights,
        layer_idx: usize,
        scratch: &mut ForwardScratch,
        hidden: usize,
    ) {
        let inter = self.config.intermediate_size;

        scratch.ensure_decode_capacity(
            hidden,
            2 * self.config.full_q_dim(),
            self.config.full_q_dim(),
            inter,
        );
        scratch.input_tmp[..hidden].copy_from_slice(&scratch.ffn_out[..hidden]);
        let input = &scratch.input_tmp[..hidden];

        dense.gate_proj.matmul_bt(
            input,
            &mut scratch.gate_buf[..inter],
            1,
            hidden,
            inter,
            &mut scratch.bf16,
        );
        self.lora.apply(
            layer_idx,
            "gate_proj",
            input,
            &mut scratch.gate_buf[..inter],
        );
        dense.up_proj.matmul_bt(
            input,
            &mut scratch.up_buf[..inter],
            1,
            hidden,
            inter,
            &mut scratch.bf16,
        );
        self.lora
            .apply(layer_idx, "up_proj", input, &mut scratch.up_buf[..inter]);

        silu_inplace(&mut scratch.gate_buf[..inter]);
        elementwise_mul(&mut scratch.gate_buf[..inter], &scratch.up_buf[..inter]);

        scratch.down_input[..inter].copy_from_slice(&scratch.gate_buf[..inter]);
        let down_input = &scratch.down_input[..inter];
        dense.down_proj.matmul_bt(
            down_input,
            &mut scratch.ffn_out[..hidden],
            1,
            inter,
            hidden,
            &mut scratch.bf16,
        );
        self.lora.apply(
            layer_idx,
            "down_proj",
            down_input,
            &mut scratch.ffn_out[..hidden],
        );
    }
}

/// ADR-080 cluster C1: fail-closed softmax normalize for one decode-step
/// attention-score row (`compute_attention_context`'s per-head row over the
/// KV cache, #780). No causal masking here — decode attends to every cached
/// position for the current token, so unlike the prefill row-finalizers this
/// is a plain full-row two-pass softmax with no masked tail.
fn decode_context_softmax_row(row: &mut [f32]) {
    let (max_score, any_nan) = lattice_compute::attention::softmax_row::row_max_and_any_nan(row);
    if lattice_compute::attention::softmax_row::row_fails_closed_pre_exp(max_score, any_nan) {
        row.fill(0.0);
        return;
    }
    let mut sum_exp = 0.0f32;
    for v in row.iter_mut() {
        *v = (*v - max_score).exp();
        sum_exp += *v;
    }
    lattice_compute::attention::softmax_row::finalize_row(row, sum_exp);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_value_qwen_matches_scalar_with_gqa_and_reused_scratch() {
        use crate::value_test_support as support;

        let model = crate::model::qwen35::test_support::tiny_zero_model();
        let cfg = &model.config;
        let mut scratch = ForwardScratch::new();
        for seq_len in [257, 5, 1] {
            let mut cache = support::cache(cfg, seq_len);
            cache.k[1].extend(vec![f32::NAN; cfg.full_kv_dim()]);
            cache.v[1].extend(vec![f32::NAN; cfg.full_kv_dim()]);
            support::reset_scratch(&mut scratch, cfg);
            for (i, q) in scratch.q_buf.iter_mut().enumerate() {
                *q = ((i * 7 + 3) % 19) as f32 * 0.015625;
            }
            model.compute_attention_context(
                &cache,
                1,
                &mut scratch,
                seq_len,
                cfg.full_q_dim(),
                cfg.full_kv_dim(),
                cfg.head_dim,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
            );
            support::assert_context(
                &scratch.context,
                &scratch.scores,
                &cache.v[1],
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                seq_len,
                None,
            );
        }
    }

    /// RED before the fix: the bare `1.0 / sum_exp` had no guard, so a
    /// NaN-poisoned cached score propagated NaN into every lane instead of
    /// failing the row closed.
    #[test]
    fn decode_context_softmax_row_nan_score_fails_closed() {
        let mut row = vec![1.0f32, f32::NAN, 0.5];
        decode_context_softmax_row(&mut row);
        assert!(
            row.iter().all(|&v| v == 0.0),
            "expected all-zero row: {row:?}"
        );
    }

    #[test]
    fn decode_context_softmax_row_pos_inf_score_fails_closed() {
        let mut row = vec![1.0f32, f32::INFINITY, 0.5];
        decode_context_softmax_row(&mut row);
        assert!(
            row.iter().all(|&v| v == 0.0),
            "expected all-zero row: {row:?}"
        );
    }

    #[test]
    fn decode_context_softmax_row_normal_row_sums_to_one() {
        let mut row = vec![1.0f32, 2.0, 3.0, 0.5];
        decode_context_softmax_row(&mut row);
        assert!(row.iter().all(|v| v.is_finite() && *v >= 0.0));
        let sum: f32 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "expected sum ~1.0, got {sum}");
    }
}
