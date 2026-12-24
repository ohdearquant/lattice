//! Shared batched prompt-prefill core for Qwen3.5 hybrid attention.
//!
//! The canonical [`Qwen35Model::generate`] and [`Qwen35Model::generate_streaming`]
//! methods delegate their prompt phase to
//! `Qwen35Model::prefill_tokens_batched_for_generate`. The core advances the
//! full-attention KV cache and GatedDeltaNet recurrent states for the whole prompt
//! before returning the final prompt position's logits.
//!
//! LoRA adapters are applied per-token in all projection steps, matching the
//! decode path. Each `matmul_bt` over the `[seq_len, dim]` batch is followed by
//! `apply_lora_rows` so active adapter deltas reach every token's projection
//! output before downstream processing, while inactive projections skip the row loop.

use crate::attention::gdn::{GatedDeltaNetState, GatedDeltaNetWeights, sigmoid, softplus};
#[cfg(any(test, feature = "serving-support"))]
use crate::model::qwen35::ScoringPrefix;
use crate::model::qwen35::moe::{
    expert_weights, renormalize, router_softmax, select_top_k_of, shared_expert_gate,
};
use crate::model::qwen35::{
    AttentionWeights, CommonLayerWeights, DenseFfnWeights, FeedForwardWeights,
    FullAttentionLayerWeights, KvCache, MoeLayerWeights, Qwen35Model, qwen35_rms_norm, resize,
};
use lattice_arch::qwen35_config::Qwen35Config;
use lattice_compute::attention::flash::{TiledAttentionBuffers, TiledAttentionConfig};
use lattice_compute::forward::cpu::bf16_matmul::Bf16MatmulScratch;
use lattice_compute::forward::cpu::{elementwise_mul, matmul_bt, silu_inplace};
use lattice_compute::lora_hook::apply_lora_rows;
use lattice_inference_core::InferenceError;
use std::ops::Range;

#[path = "batch_prefill_attention.rs"]
mod blocked_attention;

#[path = "batch_prefill_gdn_scan.rs"]
mod gdn_scan;

#[path = "batch_prefill_rows.rs"]
mod packed_rows;
pub(crate) use packed_rows::PackedRowsShape;
#[cfg(test)]
pub(crate) use packed_rows::packed_row_calls;
#[cfg(test)]
pub(crate) use packed_rows::packed_rows_working_set;

#[cfg(test)]
#[path = "batch_prefill_attention_bench.rs"]
mod attention_bench;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct PhaseLayout {
    full: [usize; 5],
    gdn: [usize; 5],
    ffn: [usize; 3],
    /// The mixture-of-experts part of the FFN phase, after `ffn`: router
    /// probabilities, the rows routed to one expert, and that expert's output.
    /// Empty for a dense config.
    moe: [usize; 3],
    len: usize,
}

fn prefill_shape_error() -> InferenceError {
    InferenceError::InvalidInput(
        "batched prefill scratch dimensions exceed addressable storage".into(),
    )
}

fn checked_f32_len(len: usize) -> Result<usize, InferenceError> {
    if len > isize::MAX as usize / size_of::<f32>() {
        return Err(prefill_shape_error());
    }
    Ok(len)
}

fn checked_prefill_product(a: usize, b: usize) -> Result<usize, InferenceError> {
    checked_f32_len(a.checked_mul(b).ok_or_else(prefill_shape_error)?)
}

/// The value of a prefill run with a cancellation check that never returns
/// true, which therefore always finishes.
pub(crate) fn not_cancelled<T>(value: Option<T>) -> Result<T, InferenceError> {
    value.ok_or_else(|| {
        InferenceError::Inference("the batched prefill stopped without being cancelled".into())
    })
}

fn checked_phase_sum(lengths: &[usize]) -> Result<usize, InferenceError> {
    let total = lengths.iter().try_fold(0usize, |total, &len| {
        total.checked_add(len).ok_or_else(prefill_shape_error)
    })?;
    checked_f32_len(total)
}

impl PhaseLayout {
    fn new(cfg: &Qwen35Config, seq_len: usize) -> Result<Self, InferenceError> {
        let q_dim = cfg.checked_full_q_dim()?;
        let kv_dim = cfg.checked_full_kv_dim()?;
        let q_proj_dim = checked_prefill_product(2, q_dim)?;
        let qkv_dim = cfg.checked_linear_qkv_dim()?;
        let output_dim = cfg.checked_linear_output_dim()?;
        // The tiling heuristic considers two 64-row tiles on each side.
        cfg.head_dim
            .checked_mul(256)
            .and_then(|n| n.checked_add(4096))
            .ok_or_else(prefill_shape_error)?;
        let full = [
            checked_prefill_product(seq_len, q_proj_dim)?,
            checked_prefill_product(seq_len, q_dim)?,
            checked_prefill_product(seq_len, kv_dim)?,
            checked_prefill_product(seq_len, kv_dim)?,
            checked_prefill_product(seq_len, q_dim)?,
        ];
        let gdn = [
            checked_prefill_product(seq_len, qkv_dim)?,
            checked_prefill_product(seq_len, output_dim)?,
            checked_prefill_product(seq_len, cfg.linear_num_value_heads())?,
            checked_prefill_product(seq_len, cfg.linear_num_value_heads())?,
            checked_prefill_product(seq_len, output_dim)?,
        ];
        // A mixture-of-experts layer runs its routed and shared experts through the
        // same gate and up rows, so they hold the widest of the three FFN widths.
        let ffn_inter = if cfg.is_moe() {
            cfg.intermediate_size
                .max(cfg.moe_intermediate_size())
                .max(cfg.shared_expert_intermediate_size())
        } else {
            cfg.intermediate_size
        };
        let ffn = [
            checked_prefill_product(seq_len, ffn_inter)?,
            checked_prefill_product(seq_len, ffn_inter)?,
            checked_prefill_product(seq_len, cfg.hidden_size)?,
        ];
        let moe = if cfg.is_moe() {
            [
                checked_prefill_product(seq_len, cfg.num_experts.unwrap_or(0))?,
                checked_prefill_product(seq_len, cfg.hidden_size)?,
                checked_prefill_product(seq_len, cfg.hidden_size)?,
            ]
        } else {
            [0; 3]
        };
        // These allocations remain independent of the mutually exclusive phases.
        for len in [
            cfg.vocab_size,
            qkv_dim,
            output_dim,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
            cfg.head_dim,
        ] {
            checked_f32_len(len)?;
        }
        let len = checked_phase_sum(&full)?
            .max(checked_phase_sum(&gdn)?)
            .max(checked_phase_sum(&[
                checked_phase_sum(&ffn)?,
                checked_phase_sum(&moe)?,
            ])?);
        Ok(Self {
            full,
            gdn,
            ffn,
            moe,
            len,
        })
    }
}

struct PhaseArena {
    values: Vec<f32>,
    layout: PhaseLayout,
}

struct FullPhase<'a> {
    q_batch: &'a mut [f32],
    gate_z_batch: &'a mut [f32],
    k_batch: &'a mut [f32],
    v_batch: &'a mut [f32],
    context_batch: &'a mut [f32],
}

struct GdnPhase<'a> {
    gdn_qkv_batch: &'a mut [f32],
    gdn_z_batch: &'a mut [f32],
    gdn_beta_batch: &'a mut [f32],
    gdn_alpha_batch: &'a mut [f32],
    gdn_out_batch: &'a mut [f32],
}

struct FfnPhase<'a> {
    gate_batch: &'a mut [f32],
    up_batch: &'a mut [f32],
    ffn_batch: &'a mut [f32],
    router_batch: &'a mut [f32],
    expert_in_batch: &'a mut [f32],
    expert_out_batch: &'a mut [f32],
}

impl PhaseArena {
    fn new() -> Self {
        Self {
            values: Vec::new(),
            layout: PhaseLayout::default(),
        }
    }

    fn full(&mut self) -> FullPhase<'_> {
        let [q, gate, k, v, context] = self.layout.full;
        let (q_batch, rest) = self.values.split_at_mut(q);
        let (gate_z_batch, rest) = rest.split_at_mut(gate);
        let (k_batch, rest) = rest.split_at_mut(k);
        let (v_batch, rest) = rest.split_at_mut(v);
        let (context_batch, _) = rest.split_at_mut(context);
        FullPhase {
            q_batch,
            gate_z_batch,
            k_batch,
            v_batch,
            context_batch,
        }
    }

    fn gdn(&mut self) -> GdnPhase<'_> {
        let [qkv, z, beta, alpha, out] = self.layout.gdn;
        let (gdn_qkv_batch, rest) = self.values.split_at_mut(qkv);
        let (gdn_z_batch, rest) = rest.split_at_mut(z);
        let (gdn_beta_batch, rest) = rest.split_at_mut(beta);
        let (gdn_alpha_batch, rest) = rest.split_at_mut(alpha);
        let (gdn_out_batch, _) = rest.split_at_mut(out);
        GdnPhase {
            gdn_qkv_batch,
            gdn_z_batch,
            gdn_beta_batch,
            gdn_alpha_batch,
            gdn_out_batch,
        }
    }

    fn ffn(&mut self) -> FfnPhase<'_> {
        let [gate, up, out] = self.layout.ffn;
        let [router, expert_in, expert_out] = self.layout.moe;
        let (gate_batch, rest) = self.values.split_at_mut(gate);
        let (up_batch, rest) = rest.split_at_mut(up);
        let (ffn_batch, rest) = rest.split_at_mut(out);
        let (router_batch, rest) = rest.split_at_mut(router);
        let (expert_in_batch, rest) = rest.split_at_mut(expert_in);
        let (expert_out_batch, _) = rest.split_at_mut(expert_out);
        FfnPhase {
            gate_batch,
            up_batch,
            ffn_batch,
            router_batch,
            expert_in_batch,
            expert_out_batch,
        }
    }
}

/// Scratch buffers reused across batched prompt prefill.
///
/// Large tensors are stored row-major as flattened `[seq_len, dim]` buffers.
/// Small token-local vectors used inside the GatedDeltaNet recurrence and the
/// tiled attention kernel are also kept here to avoid hot-path allocations.
struct PrefillScratch {
    /// Input projections finish reading these rows before the attention output replaces them.
    hidden: Vec<f32>,
    /// Residual snapshot: `[seq_len, hidden_size]`.
    residual: Vec<f32>,

    // Attention, recurrence, and FFN phases never overlap in the layer schedule.
    phase: PhaseArena,

    // ----- Attention tiling config -----
    /// Tiling configuration for full-attention prompt prefill.
    tiled_config: TiledAttentionConfig,
    /// Reused packed Q/K/V, score and online-softmax tiles.
    tiled_buffers: TiledAttentionBuffers,
    /// Tile buffers for the parallel query tiles, one per pool thread.
    tiled_workers: blocked_attention::WorkerTileBuffers,

    /// Tile scratch for weight matrices held as bf16.
    bf16: Bf16MatmulScratch,

    // ----- Small reusable workspaces -----
    /// Single-token causal-conv output for GatedDeltaNet: `[qkv_dim]`.
    gdn_conv_token: Vec<f32>,
    /// Per-token per-head retrieval output: `[output_dim]`.
    gdn_output_heads: Vec<f32>,
    /// Temporary Q vectors, one per GatedDeltaNet value head: `[value_heads * key_dim]`.
    gdn_q_tmp: Vec<f32>,
    /// Temporary K vectors, one per value head: `[value_heads * key_dim]`.
    gdn_k_tmp: Vec<f32>,
    /// Temporary `S^T @ k` accumulators, one per value head: `[output_dim]`.
    gdn_kv_mem: Vec<f32>,
    /// Temporary update deltas, one per value head: `[output_dim]`.
    gdn_delta: Vec<f32>,
    /// The input rows before each causal-conv block, then the next conv state:
    /// `[(gdn_scan::CONV_BLOCKS + 1) * (conv_kernel - 1) * qkv_dim]`.
    gdn_conv_history: Vec<f32>,
    /// One causal-conv accumulator row per conv block:
    /// `[gdn_scan::CONV_BLOCKS * qkv_dim]`.
    gdn_conv_acc: Vec<f32>,

    /// Each row's routed experts and their weights: `[seq_len, top_k]`.
    moe_routes: Vec<(usize, f32)>,
    /// `(row, weight)` for every routed row, grouped by expert.
    moe_slots: Vec<(usize, f32)>,
    /// Where each expert's group starts in `moe_slots`: `[num_experts + 1]`.
    moe_offsets: Vec<usize>,
}

impl PrefillScratch {
    /// Create an empty scratch arena sized lazily on first use.
    fn new(cfg: &Qwen35Config) -> Self {
        Self {
            hidden: Vec::new(),
            residual: Vec::new(),
            phase: PhaseArena::new(),
            tiled_config: TiledAttentionConfig::new(
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
            ),
            tiled_buffers: TiledAttentionBuffers::default(),
            tiled_workers: blocked_attention::WorkerTileBuffers::default(),
            bf16: Bf16MatmulScratch::default(),
            gdn_conv_token: Vec::new(),
            gdn_output_heads: Vec::new(),
            gdn_q_tmp: Vec::new(),
            gdn_k_tmp: Vec::new(),
            gdn_kv_mem: Vec::new(),
            gdn_delta: Vec::new(),
            gdn_conv_history: Vec::new(),
            gdn_conv_acc: Vec::new(),
            moe_routes: Vec::new(),
            moe_slots: Vec::new(),
            moe_offsets: Vec::new(),
        }
    }

    /// Ensure all scratch tensors can hold a prompt of length `seq_len`.
    fn ensure_capacity(
        &mut self,
        cfg: &Qwen35Config,
        seq_len: usize,
    ) -> Result<(), InferenceError> {
        let layout = PhaseLayout::new(cfg, seq_len)?;
        let token_hidden = checked_prefill_product(seq_len, cfg.hidden_size)?;
        let qkv_dim = cfg.checked_linear_qkv_dim()?;
        let output_dim = cfg.checked_linear_output_dim()?;
        let conv_history = checked_prefill_product(
            checked_prefill_product(cfg.linear_conv_kernel_dim.saturating_sub(1), qkv_dim)?,
            gdn_scan::CONV_BLOCKS + 1,
        )?;
        let conv_acc = checked_prefill_product(qkv_dim, gdn_scan::CONV_BLOCKS)?;
        let value_heads_key_dim =
            checked_prefill_product(cfg.linear_num_value_heads(), cfg.linear_key_head_dim)?;
        // The tile buffers are checked and sized here, after every other shape check and before the
        // first resize below, so a refused shape leaves the whole scratch untouched.
        blocked_attention::prepare_buffers(&self.tiled_config, &mut self.tiled_buffers)?;
        self.tiled_workers
            .prepare(&self.tiled_config, rayon::current_num_threads())?;

        resize(&mut self.hidden, token_hidden);
        resize(&mut self.residual, token_hidden);
        resize(&mut self.phase.values, layout.len);
        self.phase.layout = layout;

        resize(&mut self.gdn_conv_token, qkv_dim);
        resize(&mut self.gdn_output_heads, output_dim);
        resize(&mut self.gdn_q_tmp, value_heads_key_dim);
        resize(&mut self.gdn_k_tmp, value_heads_key_dim);
        resize(&mut self.gdn_kv_mem, output_dim);
        resize(&mut self.gdn_delta, output_dim);
        resize(&mut self.gdn_conv_history, conv_history);
        resize(&mut self.gdn_conv_acc, conv_acc);
        Ok(())
    }
}

type PrefillHistory<'a> = (&'a mut [GatedDeltaNetState], &'a mut KvCache);

impl Qwen35Model {
    /// Batch-process all prompt tokens through the model.
    ///
    /// This is the prompt-phase counterpart to `forward_step()`. It fills the
    /// KV cache for all full-attention layers, advances all GatedDeltaNet
    /// recurrent states through the full prompt, and returns logits for the
    /// final prompt token.
    ///
    /// The prompt continues from the state's current position: with an empty
    /// KV cache (`kv_cache.seq_len == 0`, the generation path) it starts at
    /// position 0; otherwise its tokens take positions `kv_cache.seq_len..`,
    /// attend the cached keys, and advance the recurrent states from where
    /// they are.
    fn prefill_prompt(
        &self,
        prompt_ids: &[u32],
        gdn_states: &mut [GatedDeltaNetState],
        kv_cache: &mut KvCache,
        scratch: &mut PrefillScratch,
        lora: &dyn lattice_compute::lora_hook::LoraHook,
    ) -> Result<Vec<f32>, InferenceError> {
        let logits = self.prefill_prompt_with_cancel(
            prompt_ids,
            Some((gdn_states, kv_cache)),
            scratch,
            lora,
            &mut || false,
        )?;
        not_cancelled(logits)
    }

    /// Ask `should_cancel` before each layer. Discard any partial state on cancellation.
    /// Without history, each layer starts at position zero and retains no state.
    fn prefill_prompt_with_cancel(
        &self,
        prompt_ids: &[u32],
        history: Option<PrefillHistory<'_>>,
        scratch: &mut PrefillScratch,
        lora: &dyn lattice_compute::lora_hook::LoraHook,
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>, InferenceError> {
        if !self.prefill_layers(prompt_ids, history, scratch, lora, should_cancel)? {
            return Ok(None);
        }
        Ok(Some(self.last_position_logits(scratch, prompt_ids.len())))
    }

    /// Advance the recurrent state and any supplied cache, without projecting logits.
    /// Cancellation leaves partial state that the caller must discard.
    fn prefill_layers(
        &self,
        prompt_ids: &[u32],
        history: Option<PrefillHistory<'_>>,
        scratch: &mut PrefillScratch,
        lora: &dyn lattice_compute::lora_hook::LoraHook,
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<bool, InferenceError> {
        let cfg = &self.config;
        let seq_len = prompt_ids.len();
        let hidden = cfg.hidden_size;

        assert!(
            !prompt_ids.is_empty(),
            "prefill_prompt requires a non-empty prompt"
        );
        let mut fresh;
        let (gdn_states, mut kv_cache) = match history {
            Some((states, cache)) => {
                debug_assert_eq!(states.len(), cfg.num_linear_attention_layers());
                (states, Some(cache))
            }
            None => {
                let geometry = crate::attention::gdn::qwen35_gdn_geometry(cfg)?;
                fresh = (cfg.num_linear_attention_layers() != 0)
                    .then(|| GatedDeltaNetState::from_geometry(&geometry));
                (fresh.as_mut_slice(), None)
            }
        };

        scratch.ensure_capacity(cfg, seq_len)?;

        // Embedding lookup for the full prompt.
        for (t, &token_id) in prompt_ids.iter().enumerate() {
            let dst = t * hidden;
            self.weights
                .embed_tokens
                .copy_row_into(token_id as usize, &mut scratch.hidden[dst..dst + hidden]);
        }

        let mut linear_idx = 0usize;
        let mut full_idx = 0usize;

        for layer_i in 0..cfg.num_hidden_layers {
            if should_cancel() {
                return Ok(false);
            }
            let (attn_weights, common) = &self.weights.layers[layer_i];
            self.attention_input_norm(common, scratch, seq_len);

            // Batched attention / recurrent prefill.
            match attn_weights {
                AttentionWeights::Linear(gdn_w) => {
                    // An independent score has no later token that can read a finished layer.
                    let state = if kv_cache.is_none() && linear_idx != 0 {
                        gdn_states[0].reset();
                        &mut gdn_states[0]
                    } else {
                        &mut gdn_states[linear_idx]
                    };
                    self.prefill_linear_attention_layer(
                        gdn_w, state, scratch, seq_len, lora, layer_i,
                    );
                    linear_idx += 1;
                }
                AttentionWeights::Full(full_w) => {
                    self.prefill_full_attention_layer(
                        full_w,
                        full_idx,
                        kv_cache.as_deref_mut(),
                        scratch,
                        seq_len,
                        lora,
                        layer_i,
                    );
                    full_idx += 1;
                }
            }
            self.finish_layer(common, scratch, seq_len, lora, layer_i)?;
        }

        if let Some(cache) = kv_cache {
            cache.seq_len += seq_len;
        }
        Ok(true)
    }

    /// The residual snapshot and pre-attention RMSNorm of `rows` hidden rows.
    fn attention_input_norm(
        &self,
        common: &CommonLayerWeights,
        scratch: &mut PrefillScratch,
        rows: usize,
    ) {
        let hidden = self.config.hidden_size;
        let token_hidden = rows * hidden;
        scratch.residual[..token_hidden].copy_from_slice(&scratch.hidden[..token_hidden]);
        qwen35_rms_norm(
            &mut scratch.hidden[..token_hidden],
            &common.input_layernorm,
            hidden,
            self.config.rms_norm_eps,
        );
    }

    /// The rest of a layer after its attention, over `rows` hidden rows: the
    /// residual add, the post-attention RMSNorm, the FFN and its residual add.
    fn finish_layer(
        &self,
        common: &CommonLayerWeights,
        scratch: &mut PrefillScratch,
        rows: usize,
        lora: &dyn lattice_compute::lora_hook::LoraHook,
        layer_idx: usize,
    ) -> Result<(), InferenceError> {
        let hidden = self.config.hidden_size;
        let token_hidden = rows * hidden;

        for i in 0..token_hidden {
            scratch.residual[i] += scratch.hidden[i];
            scratch.hidden[i] = scratch.residual[i];
        }
        qwen35_rms_norm(
            &mut scratch.hidden[..token_hidden],
            &common.post_attention_layernorm,
            hidden,
            self.config.rms_norm_eps,
        );

        // Batched FFN.
        self.ffn_batch_from_hidden(common, scratch, rows, lora, layer_idx)?;

        // Residual add.
        let ffn = scratch.phase.ffn();
        for i in 0..token_hidden {
            scratch.hidden[i] = scratch.residual[i] + ffn.ffn_batch[i];
        }
        Ok(())
    }

    /// The last-position logits of the hidden states [`Self::prefill_layers`]
    /// left in `scratch` for a `seq_len`-token prompt.
    fn last_position_logits(&self, scratch: &mut PrefillScratch, seq_len: usize) -> Vec<f32> {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let token_hidden = seq_len * hidden;
        let last_hidden = &mut scratch.hidden[(seq_len - 1) * hidden..token_hidden];
        qwen35_rms_norm(
            last_hidden,
            &self.weights.final_norm,
            hidden,
            cfg.rms_norm_eps,
        );
        let mut logits = vec![0.0; cfg.vocab_size];
        self.weights.logits_weight().matmul_bt(
            last_hidden,
            &mut logits,
            1,
            hidden,
            cfg.vocab_size,
            &mut scratch.bf16,
        );
        logits
    }

    /// Batched-prefill entry point for the public `generate` / `generate_streaming`
    /// prefill phase (ADR: public-prefill-delegation).
    ///
    /// Delegates to [`Self::prefill_prompt`], filling `gdn_states` and
    /// `kv_cache` for the whole prompt in one batched pass and returning the
    /// logits for the final prompt position — the same value the serial
    /// `prefill_tokens` loop leaves in `scratch.logits` after its last
    /// iteration (see `prefill_prompt`'s doc comment for why the last-position
    /// projection is equivalent).
    ///
    /// The shape and state checks run *before* `gdn_states` or `kv_cache` is
    /// mutated, so a refused call leaves the state untouched.
    ///
    /// A non-empty `kv_cache` (with `gdn_states` advanced to the same position)
    /// is continued: the prompt's tokens take the positions after the cached
    /// ones. The caller keeps the total within the model's RoPE capacity.
    pub(crate) fn prefill_tokens_batched_for_generate(
        &self,
        prompt_ids: &[u32],
        gdn_states: &mut [GatedDeltaNetState],
        kv_cache: &mut KvCache,
    ) -> Result<Vec<f32>, InferenceError> {
        let mut scratch = self.prepare_batched_prefill(prompt_ids, gdn_states, kv_cache)?;
        self.prefill_prompt(
            prompt_ids,
            gdn_states,
            kv_cache,
            &mut scratch,
            self.lora.as_ref(),
        )
    }

    /// Scores from position zero. No later token can observe this prompt's cache.
    pub(crate) fn prefill_for_score_with_cancel(
        &self,
        prompt_ids: &[u32],
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>, InferenceError> {
        self.prefill_prompt_with_cancel(
            prompt_ids,
            None,
            &mut PrefillScratch::new(&self.config),
            self.lora.as_ref(),
            should_cancel,
        )
    }

    /// [`Self::prefill_tokens_batched_for_generate`], asking `should_cancel`
    /// before each layer. `Ok(None)` means it returned true; `gdn_states` and
    /// `kv_cache` are then partly advanced and must be discarded.
    pub(crate) fn prefill_tokens_batched_for_generate_with_cancel(
        &self,
        prompt_ids: &[u32],
        gdn_states: &mut [GatedDeltaNetState],
        kv_cache: &mut KvCache,
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>, InferenceError> {
        let mut scratch = self.prepare_batched_prefill(prompt_ids, gdn_states, kv_cache)?;
        self.prefill_prompt_with_cancel(
            prompt_ids,
            Some((gdn_states, kv_cache)),
            &mut scratch,
            self.lora.as_ref(),
            should_cancel,
        )
    }

    /// [`Self::prefill_tokens_batched_for_generate_with_cancel`] without the
    /// last-position projection: it advances `gdn_states` and `kv_cache` over
    /// the prompt and computes no logits. `Ok(false)` means `should_cancel`
    /// returned true before a layer.
    pub(crate) fn prefill_tokens_batched_state_only(
        &self,
        prompt_ids: &[u32],
        gdn_states: &mut [GatedDeltaNetState],
        kv_cache: &mut KvCache,
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<bool, InferenceError> {
        let mut scratch = self.prepare_batched_prefill(prompt_ids, gdn_states, kv_cache)?;
        self.prefill_layers(
            prompt_ids,
            Some((gdn_states, kv_cache)),
            &mut scratch,
            self.lora.as_ref(),
            should_cancel,
        )
    }

    /// The checks and allocations every batched prefill entry makes before it
    /// touches `gdn_states` or `kv_cache`. A
    /// cache whose layers do not all hold `kv_cache.seq_len` positions, or a
    /// state count that is not the model's linear-attention layer count, is
    /// refused rather than continued.
    fn prepare_batched_prefill(
        &self,
        prompt_ids: &[u32],
        gdn_states: &[GatedDeltaNetState],
        kv_cache: &mut KvCache,
    ) -> Result<PrefillScratch, InferenceError> {
        let kv_dim = self.check_batched_state(prompt_ids.len(), gdn_states, kv_cache)?;
        let total = kv_cache
            .seq_len
            .checked_add(prompt_ids.len())
            .ok_or_else(prefill_shape_error)?;
        kv_cache.reserve(total, kv_dim);
        Ok(PrefillScratch::new(&self.config))
    }

    /// The checks of [`Self::prepare_batched_prefill`] for `tokens` new tokens
    /// after the given state, which is only read. Returns the key and value
    /// width of a full-attention layer.
    fn check_batched_state(
        &self,
        tokens: usize,
        gdn_states: &[GatedDeltaNetState],
        kv_cache: &KvCache,
    ) -> Result<usize, InferenceError> {
        PhaseLayout::new(&self.config, tokens)?;
        let kv_dim = self.config.checked_full_kv_dim()?;
        let cached = kv_cache
            .seq_len
            .checked_mul(kv_dim)
            .ok_or_else(prefill_shape_error)?;
        if gdn_states.len() != self.config.num_linear_attention_layers()
            || kv_cache.k.len() != self.config.num_full_attention_layers()
            || kv_cache.v.len() != kv_cache.k.len()
            || kv_cache
                .k
                .iter()
                .chain(&kv_cache.v)
                .any(|layer| layer.len() != cached)
        {
            return Err(InferenceError::InvalidInput(format!(
                "batched prefill: the state does not match a {}-position cache over {} linear and {} full attention layers",
                kv_cache.seq_len,
                self.config.num_linear_attention_layers(),
                self.config.num_full_attention_layers()
            )));
        }
        Ok(kv_dim)
    }

    /// Run one full-attention layer over the whole prompt at once.
    fn prefill_full_attention_layer(
        &self,
        weights: &FullAttentionLayerWeights,
        cache_idx: usize,
        kv_cache: Option<&mut KvCache>,
        scratch: &mut PrefillScratch,
        seq_len: usize,
        lora: &dyn lattice_compute::lora_hook::LoraHook,
        layer_idx: usize,
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let q_dim = cfg.full_q_dim();
        let cached_len = kv_cache.as_ref().map_or(0, |cache| cache.seq_len);

        let mut phase = scratch.phase.full();
        self.full_attention_project(
            weights,
            &scratch.hidden[..seq_len * hidden],
            &mut phase,
            &mut scratch.bf16,
            seq_len,
            lora,
            layer_idx,
        );
        self.full_attention_norm_rope(weights, &mut phase, 0..seq_len, cached_len);

        // Only a caller that continues the prompt needs K and V after this layer.
        let (keys, values) = if let Some(cache) = kv_cache {
            let (k, v) = (&mut cache.k[cache_idx], &mut cache.v[cache_idx]);
            debug_assert_eq!(k.len(), cached_len * cfg.full_kv_dim());
            debug_assert_eq!(v.len(), k.len());
            k.extend_from_slice(phase.k_batch);
            v.extend_from_slice(phase.v_batch);
            (k.as_slice(), v.as_slice())
        } else {
            (&*phase.k_batch, &*phase.v_batch)
        };

        // Batched causal attention over every Q head, query tiles in parallel.
        phase.context_batch[..seq_len * q_dim].fill(0.0);
        self.full_attention_context(
            &phase.q_batch[..seq_len * 2 * q_dim],
            keys,
            values,
            &mut phase.context_batch[..seq_len * q_dim],
            seq_len,
            cached_len,
            &scratch.tiled_config,
            &scratch.tiled_buffers,
            &scratch.tiled_workers,
        );

        self.full_attention_output(
            weights,
            &mut phase,
            &mut scratch.hidden[..seq_len * hidden],
            &mut scratch.bf16,
            seq_len,
            lora,
            layer_idx,
        );
    }

    /// The q, k and v projections of `rows` normed hidden rows.
    fn full_attention_project(
        &self,
        weights: &FullAttentionLayerWeights,
        hidden_rows: &[f32],
        phase: &mut FullPhase<'_>,
        bf16: &mut Bf16MatmulScratch,
        rows: usize,
        lora: &dyn lattice_compute::lora_hook::LoraHook,
        layer_idx: usize,
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let q_dim = cfg.full_q_dim();
        let kv_dim = cfg.full_kv_dim();
        let head_dim = cfg.head_dim;
        let num_q_heads = cfg.num_attention_heads;
        let q_proj_dim = 2 * q_dim;

        // Batched projections.
        weights.q_proj.matmul_bt(
            hidden_rows,
            &mut phase.q_batch[..rows * q_proj_dim],
            rows,
            hidden,
            q_proj_dim,
            bf16,
        );
        apply_lora_rows(
            lora,
            layer_idx,
            "q_proj",
            hidden_rows,
            &mut phase.q_batch[..rows * q_proj_dim],
            hidden,
            q_proj_dim,
        );
        weights.k_proj.matmul_bt(
            hidden_rows,
            &mut phase.k_batch[..rows * kv_dim],
            rows,
            hidden,
            kv_dim,
            bf16,
        );
        apply_lora_rows(
            lora,
            layer_idx,
            "k_proj",
            hidden_rows,
            &mut phase.k_batch[..rows * kv_dim],
            hidden,
            kv_dim,
        );
        weights.v_proj.matmul_bt(
            hidden_rows,
            &mut phase.v_batch[..rows * kv_dim],
            rows,
            hidden,
            kv_dim,
            bf16,
        );
        apply_lora_rows(
            lora,
            layer_idx,
            "v_proj",
            hidden_rows,
            &mut phase.v_batch[..rows * kv_dim],
            hidden,
            kv_dim,
        );

        // Unpack interleaved [Q_h, gate_h] blocks into compact Q rows plus a
        // separate gate buffer, matching the decode path exactly.
        for t in 0..rows {
            let row = &mut phase.q_batch[t * q_proj_dim..(t + 1) * q_proj_dim];
            let gate_row = &mut phase.gate_z_batch[t * q_dim..(t + 1) * q_dim];
            for h in 0..num_q_heads {
                let src = h * head_dim * 2;
                let q_dst = h * head_dim;
                let g_dst = h * head_dim;

                gate_row[g_dst..g_dst + head_dim]
                    .copy_from_slice(&row[src + head_dim..src + 2 * head_dim]);
                row.copy_within(src..src + head_dim, q_dst);
            }
        }
    }

    /// Per-head Q/K RMSNorm and partial RoPE of the query and key rows in
    /// `rows`, the first of which sits at `first_position`.
    fn full_attention_norm_rope(
        &self,
        weights: &FullAttentionLayerWeights,
        phase: &mut FullPhase<'_>,
        rows: Range<usize>,
        first_position: usize,
    ) {
        let cfg = &self.config;
        let q_dim = cfg.full_q_dim();
        let kv_dim = cfg.full_kv_dim();
        let head_dim = cfg.head_dim;
        let num_q_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let rope_dim = cfg.rope_dim();
        let q_proj_dim = 2 * q_dim;

        for (offset, t) in rows.enumerate() {
            let position = first_position + offset;
            let q_row = &mut phase.q_batch[t * q_proj_dim..t * q_proj_dim + q_dim];
            for h in 0..num_q_heads {
                let start = h * head_dim;
                qwen35_rms_norm(
                    &mut q_row[start..start + head_dim],
                    &weights.q_norm,
                    head_dim,
                    cfg.rms_norm_eps,
                );
                self.apply_partial_rope(&mut q_row[start..start + head_dim], position, rope_dim);
            }

            let k_row = &mut phase.k_batch[t * kv_dim..(t + 1) * kv_dim];
            for h in 0..num_kv_heads {
                let start = h * head_dim;
                qwen35_rms_norm(
                    &mut k_row[start..start + head_dim],
                    &weights.k_norm,
                    head_dim,
                    cfg.rms_norm_eps,
                );
                self.apply_partial_rope(&mut k_row[start..start + head_dim], position, rope_dim);
            }
        }
    }

    /// Causal attention of `seq_len` query rows over `k` and `v`, which hold
    /// `kv_prefix` earlier positions followed by the rows' own keys.
    fn full_attention_context(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        context: &mut [f32],
        seq_len: usize,
        kv_prefix: usize,
        config: &TiledAttentionConfig,
        buffers: &TiledAttentionBuffers,
        workers: &blocked_attention::WorkerTileBuffers,
    ) {
        let cfg = &self.config;
        let q_dim = cfg.full_q_dim();
        let head_dim = cfg.head_dim;
        let num_q_heads = cfg.num_attention_heads;
        blocked_attention::causal_attention_rows(
            q,
            k,
            v,
            context,
            seq_len,
            kv_prefix,
            2 * q_dim,
            cfg.full_kv_dim(),
            q_dim,
            num_q_heads,
            num_q_heads / cfg.num_key_value_heads,
            head_dim,
            1.0 / (head_dim as f32).sqrt(),
            config,
            buffers,
            workers,
        );
    }

    /// The output gate and output projection of `rows` attention rows.
    fn full_attention_output(
        &self,
        weights: &FullAttentionLayerWeights,
        phase: &mut FullPhase<'_>,
        attn_out: &mut [f32],
        bf16: &mut Bf16MatmulScratch,
        rows: usize,
        lora: &dyn lattice_compute::lora_hook::LoraHook,
        layer_idx: usize,
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let q_dim = cfg.full_q_dim();

        // Output gating.
        for i in 0..rows * q_dim {
            phase.context_batch[i] *= sigmoid(phase.gate_z_batch[i]);
        }

        // Batched output projection.
        weights.o_proj.matmul_bt(
            &phase.context_batch[..rows * q_dim],
            &mut attn_out[..rows * hidden],
            rows,
            q_dim,
            hidden,
            bf16,
        );
        apply_lora_rows(
            lora,
            layer_idx,
            "o_proj",
            &phase.context_batch[..rows * q_dim],
            &mut attn_out[..rows * hidden],
            q_dim,
            hidden,
        );
    }

    /// Run one GatedDeltaNet layer with batched projections and the
    /// recurrence of [`gdn_scan`] over prompt positions.
    fn prefill_linear_attention_layer(
        &self,
        weights: &GatedDeltaNetWeights,
        state: &mut GatedDeltaNetState,
        scratch: &mut PrefillScratch,
        seq_len: usize,
        lora: &dyn lattice_compute::lora_hook::LoraHook,
        layer_idx: usize,
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let value_heads = cfg.linear_num_value_heads();
        let qkv_dim = cfg.linear_qkv_dim();
        let output_dim = cfg.linear_output_dim();

        let mut phase = scratch.phase.gdn();
        self.linear_attention_project(
            weights,
            &scratch.hidden[..seq_len * hidden],
            &mut phase,
            &mut scratch.bf16,
            seq_len,
            lora,
            layer_idx,
        );

        let work = gdn_scan::ScanWork {
            conv_token: &mut scratch.gdn_conv_token[..qkv_dim],
            conv_history: &mut scratch.gdn_conv_history,
            conv_acc: &mut scratch.gdn_conv_acc,
            q: &mut scratch.gdn_q_tmp,
            k: &mut scratch.gdn_k_tmp,
            kv_mem: &mut scratch.gdn_kv_mem,
            delta: &mut scratch.gdn_delta,
            out_head: &mut scratch.gdn_output_heads,
        };
        let rows = gdn_scan::ScanRows {
            qkv: &mut phase.gdn_qkv_batch[..seq_len * qkv_dim],
            z: &mut phase.gdn_z_batch[..seq_len * output_dim],
            beta: &phase.gdn_beta_batch[..seq_len * value_heads],
            alpha: &phase.gdn_alpha_batch[..seq_len * value_heads],
            out: &mut phase.gdn_out_batch[..seq_len * output_dim],
        };
        // The recurrence output, token-major: `[seq_len, output_dim]`.
        #[cfg(not(feature = "gdn-state-observer"))]
        let scan_out = {
            gdn_scan::scan_by_head(cfg, weights, state, seq_len, rows, work);
            &phase.gdn_z_batch[..seq_len * output_dim]
        };
        #[cfg(feature = "gdn-state-observer")]
        let scan_out = {
            gdn_scan::scan_per_token(cfg, weights, state, seq_len, rows, work, layer_idx);
            &phase.gdn_out_batch[..seq_len * output_dim]
        };

        self.linear_attention_output(
            weights,
            scan_out,
            &mut scratch.hidden[..seq_len * hidden],
            &mut scratch.bf16,
            seq_len,
            lora,
            layer_idx,
        );
    }

    /// The input projections of `rows` normed hidden rows of a GatedDeltaNet
    /// layer, with the sigmoid applied to beta.
    fn linear_attention_project(
        &self,
        weights: &GatedDeltaNetWeights,
        hidden_rows: &[f32],
        phase: &mut GdnPhase<'_>,
        bf16: &mut Bf16MatmulScratch,
        rows: usize,
        lora: &dyn lattice_compute::lora_hook::LoraHook,
        layer_idx: usize,
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let value_heads = cfg.linear_num_value_heads();
        let qkv_dim = cfg.linear_qkv_dim();
        let output_dim = cfg.linear_output_dim();

        // Batched projections.
        weights.in_proj_qkv.matmul_bt(
            hidden_rows,
            &mut phase.gdn_qkv_batch[..rows * qkv_dim],
            rows,
            hidden,
            qkv_dim,
            bf16,
        );
        apply_lora_rows(
            lora,
            layer_idx,
            "in_proj_qkv",
            hidden_rows,
            &mut phase.gdn_qkv_batch[..rows * qkv_dim],
            hidden,
            qkv_dim,
        );
        weights.in_proj_z.matmul_bt(
            hidden_rows,
            &mut phase.gdn_z_batch[..rows * output_dim],
            rows,
            hidden,
            output_dim,
            bf16,
        );
        apply_lora_rows(
            lora,
            layer_idx,
            "in_proj_z",
            hidden_rows,
            &mut phase.gdn_z_batch[..rows * output_dim],
            hidden,
            output_dim,
        );
        matmul_bt(
            hidden_rows,
            &weights.in_proj_b,
            &mut phase.gdn_beta_batch[..rows * value_heads],
            rows,
            hidden,
            value_heads,
        );
        apply_lora_rows(
            lora,
            layer_idx,
            "in_proj_b",
            hidden_rows,
            &mut phase.gdn_beta_batch[..rows * value_heads],
            hidden,
            value_heads,
        );
        matmul_bt(
            hidden_rows,
            &weights.in_proj_a,
            &mut phase.gdn_alpha_batch[..rows * value_heads],
            rows,
            hidden,
            value_heads,
        );
        apply_lora_rows(
            lora,
            layer_idx,
            "in_proj_a",
            hidden_rows,
            &mut phase.gdn_alpha_batch[..rows * value_heads],
            hidden,
            value_heads,
        );

        // Sigmoid(beta) exactly as in the decode path.
        for beta in &mut phase.gdn_beta_batch[..rows * value_heads] {
            *beta = sigmoid(*beta);
        }
    }

    /// The output projection of `rows` token-major GatedDeltaNet scan rows.
    fn linear_attention_output(
        &self,
        weights: &GatedDeltaNetWeights,
        scan_out: &[f32],
        attn_out: &mut [f32],
        bf16: &mut Bf16MatmulScratch,
        rows: usize,
        lora: &dyn lattice_compute::lora_hook::LoraHook,
        layer_idx: usize,
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let output_dim = cfg.linear_output_dim();

        // Shared batched output projection.
        weights.out_proj.matmul_bt(
            &scan_out[..rows * output_dim],
            &mut attn_out[..rows * hidden],
            rows,
            output_dim,
            hidden,
            bf16,
        );
        apply_lora_rows(
            lora,
            layer_idx,
            "out_proj",
            &scan_out[..rows * output_dim],
            &mut attn_out[..rows * hidden],
            output_dim,
            hidden,
        );
    }

    /// Batched SwiGLU MLP for all prompt positions in a layer.
    fn ffn_batch_from_hidden(
        &self,
        common: &CommonLayerWeights,
        scratch: &mut PrefillScratch,
        seq_len: usize,
        lora: &dyn lattice_compute::lora_hook::LoraHook,
        layer_idx: usize,
    ) -> Result<(), InferenceError> {
        match &common.ffn {
            FeedForwardWeights::Dense(dense) => {
                self.dense_ffn_batch_from_hidden(dense, scratch, seq_len, lora, layer_idx);
                Ok(())
            }
            FeedForwardWeights::Moe(moe) => self.moe_ffn_batch_from_hidden(moe, scratch, seq_len),
        }
    }

    /// Batched mixture-of-experts FFN for all prompt positions in a layer.
    ///
    /// Every row is routed as the token step routes one token. The rows are
    /// then grouped by expert, so each selected expert's matrices are read once
    /// for all the rows routed to it, and the shared expert runs over every row
    /// at once. A row adds its routed outputs in expert order where the token
    /// step adds them in rank order, so the two agree within rounding.
    fn moe_ffn_batch_from_hidden(
        &self,
        moe: &MoeLayerWeights,
        scratch: &mut PrefillScratch,
        rows: usize,
    ) -> Result<(), InferenceError> {
        let hidden = self.config.hidden_size;
        let num_experts = moe.router.num_experts;
        let top_k = moe.router.num_experts_per_tok;
        let inter = moe.experts.intermediate_size;
        let shared_inter = moe.shared_expert.intermediate_size;
        let token_hidden = rows * hidden;
        let PrefillScratch {
            hidden: input,
            phase,
            moe_routes,
            moe_slots,
            moe_offsets,
            ..
        } = scratch;
        let phase = phase.ffn();
        let probs_len = checked_prefill_product(rows, num_experts)?;
        let inter_len = checked_prefill_product(rows, inter.max(shared_inter))?;
        if phase.router_batch.len() < probs_len
            || phase.gate_batch.len() < inter_len
            || phase.up_batch.len() < inter_len
            || phase.expert_in_batch.len() < token_hidden
            || phase.expert_out_batch.len() < token_hidden
        {
            return Err(prefill_shape_error());
        }
        let input = &input[..token_hidden];

        moe_routes.clear();
        moe_routes.resize(checked_prefill_product(rows, top_k)?, (usize::MAX, 0.0));
        if num_experts > 0 && top_k > 0 {
            let probs = &mut phase.router_batch[..probs_len];
            // One row at a time, the call the token step makes: a router whose
            // probabilities sit close together turns a rounding difference in
            // its logits into a different expert choice.
            for ((row_input, row_probs), selected) in input
                .chunks_exact(hidden)
                .zip(probs.chunks_exact_mut(num_experts))
                .zip(moe_routes.chunks_exact_mut(top_k))
            {
                matmul_bt(
                    row_input,
                    &moe.router.gate,
                    row_probs,
                    1,
                    hidden,
                    num_experts,
                );
                router_softmax(row_probs);
                select_top_k_of(row_probs, selected);
                renormalize(selected);
            }
        }

        // Group the routes by expert, rows ascending within each group. A rank
        // the router left unfilled names no expert, and a rank it gave no
        // weight adds nothing; both are skipped, as the token step skips them,
        // so a non-finite expert output never reaches a row through a zero weight.
        moe_offsets.clear();
        moe_offsets.resize(num_experts + 1, 0);
        for &(expert_id, weight) in moe_routes.iter() {
            if expert_id < num_experts && weight != 0.0 {
                moe_offsets[expert_id + 1] += 1;
            }
        }
        for expert_id in 0..num_experts {
            moe_offsets[expert_id + 1] += moe_offsets[expert_id];
        }
        moe_slots.clear();
        moe_slots.resize(moe_offsets[num_experts], (0, 0.0));
        for (route, &(expert_id, weight)) in moe_routes.iter().enumerate() {
            if expert_id < num_experts && weight != 0.0 {
                moe_slots[moe_offsets[expert_id]] = (route / top_k, weight);
                moe_offsets[expert_id] += 1;
            }
        }
        for expert_id in (1..=num_experts).rev() {
            moe_offsets[expert_id] = moe_offsets[expert_id - 1];
        }
        moe_offsets[0] = 0;

        let out = &mut phase.ffn_batch[..token_hidden];
        out.fill(0.0);
        for expert_id in 0..num_experts {
            let slots = &moe_slots[moe_offsets[expert_id]..moe_offsets[expert_id + 1]];
            if slots.is_empty() {
                continue;
            }
            let count = slots.len();
            for (dst, &(row, _)) in phase.expert_in_batch.chunks_exact_mut(hidden).zip(slots) {
                dst.copy_from_slice(&input[row * hidden..(row + 1) * hidden]);
            }
            let (gate_w, up_w, down_w) = expert_weights(moe, expert_id);
            let expert_in = &phase.expert_in_batch[..count * hidden];
            let gate = &mut phase.gate_batch[..count * inter];
            let up = &mut phase.up_batch[..count * inter];
            matmul_bt(expert_in, gate_w, gate, count, hidden, inter);
            matmul_bt(expert_in, up_w, up, count, hidden, inter);
            silu_inplace(gate);
            elementwise_mul(gate, up);
            let expert_out = &mut phase.expert_out_batch[..count * hidden];
            matmul_bt(gate, down_w, expert_out, count, inter, hidden);
            for (src, &(row, weight)) in expert_out.chunks_exact(hidden).zip(slots) {
                for (o, &v) in out[row * hidden..(row + 1) * hidden].iter_mut().zip(src) {
                    *o += weight * v;
                }
            }
        }

        let shared = &moe.shared_expert;
        let gate = &mut phase.gate_batch[..rows * shared_inter];
        let up = &mut phase.up_batch[..rows * shared_inter];
        matmul_bt(input, &shared.gate_proj, gate, rows, hidden, shared_inter);
        matmul_bt(input, &shared.up_proj, up, rows, hidden, shared_inter);
        silu_inplace(gate);
        elementwise_mul(gate, up);
        let shared_out = &mut phase.expert_out_batch[..token_hidden];
        matmul_bt(
            gate,
            &shared.down_proj,
            shared_out,
            rows,
            shared_inter,
            hidden,
        );
        for ((o_row, s_row), x_row) in out
            .chunks_exact_mut(hidden)
            .zip(shared_out.chunks_exact(hidden))
            .zip(input.chunks_exact(hidden))
        {
            let shared_gate = shared_expert_gate(x_row, &shared.shared_expert_gate);
            for (o, &v) in o_row.iter_mut().zip(s_row) {
                *o += shared_gate * v;
            }
        }
        Ok(())
    }

    /// Batched dense SwiGLU FFN for all prompt positions in a layer.
    fn dense_ffn_batch_from_hidden(
        &self,
        dense: &DenseFfnWeights,
        scratch: &mut PrefillScratch,
        seq_len: usize,
        lora: &dyn lattice_compute::lora_hook::LoraHook,
        layer_idx: usize,
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;

        let phase = scratch.phase.ffn();

        dense.gate_proj.matmul_bt(
            &scratch.hidden[..seq_len * hidden],
            &mut phase.gate_batch[..seq_len * inter],
            seq_len,
            hidden,
            inter,
            &mut scratch.bf16,
        );
        apply_lora_rows(
            lora,
            layer_idx,
            "gate_proj",
            &scratch.hidden[..seq_len * hidden],
            &mut phase.gate_batch[..seq_len * inter],
            hidden,
            inter,
        );
        dense.up_proj.matmul_bt(
            &scratch.hidden[..seq_len * hidden],
            &mut phase.up_batch[..seq_len * inter],
            seq_len,
            hidden,
            inter,
            &mut scratch.bf16,
        );
        apply_lora_rows(
            lora,
            layer_idx,
            "up_proj",
            &scratch.hidden[..seq_len * hidden],
            &mut phase.up_batch[..seq_len * inter],
            hidden,
            inter,
        );

        silu_inplace(&mut phase.gate_batch[..seq_len * inter]);
        elementwise_mul(
            &mut phase.gate_batch[..seq_len * inter],
            &phase.up_batch[..seq_len * inter],
        );

        dense.down_proj.matmul_bt(
            &phase.gate_batch[..seq_len * inter],
            &mut phase.ffn_batch[..seq_len * hidden],
            seq_len,
            inter,
            hidden,
            &mut scratch.bf16,
        );
        apply_lora_rows(
            lora,
            layer_idx,
            "down_proj",
            &phase.gate_batch[..seq_len * inter],
            &mut phase.ffn_batch[..seq_len * hidden],
            inter,
            hidden,
        );
    }
}

/// Causal tiled attention for one logical query head over a batched prompt.
///
/// The inputs are strided row-major matrices:
///
/// - `q`: `[seq_len, q_stride]`
/// - `k`: `[kv_prefix + seq_len, kv_stride]`, the cached prefix first
/// - `v`: `[kv_prefix + seq_len, kv_stride]`
/// - `output`: `[seq_len, out_stride]`
///
/// Query row `i` sits at position `kv_prefix + i` and attends key rows
/// `0..=kv_prefix + i`. `q_head_offset` and `kv_head_offset` select the per-head slices inside those
/// row-major buffers. The function performs an online-softmax attention pass so
/// it never materializes a `[seq_len, seq_len]` score matrix.
#[cfg(test)]
fn causal_tiled_attention_head(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output: &mut [f32],
    seq_len: usize,
    kv_prefix: usize,
    q_stride: usize,
    kv_stride: usize,
    out_stride: usize,
    q_head_offset: usize,
    kv_head_offset: usize,
    head_dim: usize,
    scale: f32,
    config: &TiledAttentionConfig,
    buffers: &mut TiledAttentionBuffers,
) {
    blocked_attention::causal_attention_head(
        q,
        k,
        v,
        output,
        seq_len,
        kv_prefix,
        q_stride,
        kv_stride,
        out_stride,
        q_head_offset,
        kv_head_offset,
        head_dim,
        scale,
        config,
        buffers,
    );
}

/// Local copy of the private causal depthwise conv1d used by GatedDeltaNet.
#[cfg(any(test, feature = "gdn-state-observer"))]
fn apply_causal_conv1d_prefill(
    new_input: &[f32],
    conv_buffer: &mut [f32],
    conv_weight: &[f32],
    output: &mut [f32],
    conv_dim: usize,
    kernel_size: usize,
) {
    let buf_len = kernel_size.saturating_sub(1);

    for ch in 0..conv_dim {
        let mut sum = 0.0f32;
        let w_offset = ch * kernel_size;

        for t in 0..buf_len {
            sum += conv_buffer[ch * buf_len + t] * conv_weight[w_offset + t];
        }
        sum += new_input[ch] * conv_weight[w_offset + buf_len];
        output[ch] = sum;

        for t in 0..buf_len.saturating_sub(1) {
            conv_buffer[ch * buf_len + t] = conv_buffer[ch * buf_len + t + 1];
        }
        if buf_len > 0 {
            conv_buffer[ch * buf_len + buf_len - 1] = new_input[ch];
        }
    }
}

/// Local copy of the private GatedDeltaNet decay gate computation.
#[inline]
fn compute_decay_gate_prefill(a_log: f32, alpha: f32, dt_bias: f32) -> f32 {
    // Clamp exp(a_log) to finite (mirror gdn.rs compute_decay_gate): a_log>~88 -> +inf,
    // inf*0 (softplus underflow) = NaN poisons the recurrent state.
    let a = a_log.exp().min(f32::MAX);
    let sp = softplus_prefill(alpha + dt_bias);
    (-a * sp).exp()
}

/// Numerically stable softplus used by `compute_decay_gate_prefill()`.
#[inline]
fn softplus_prefill(x: f32) -> f32 {
    softplus(x)
}

/// A single CPU serving source's independent option scorer.
/// The slot never holds a prompt prefix, a KV cache or recurrent state.
#[cfg(any(test, feature = "serving-support"))]
#[doc(hidden)]
pub struct CpuOptionScorer {
    model: std::sync::Arc<Qwen35Model>,
    slot: std::sync::Mutex<Option<Box<PrefillScratch>>>,
}

#[cfg(any(test, feature = "serving-support"))]
impl CpuOptionScorer {
    /// Bind the lazy workspace to one immutable model and its geometry.
    pub fn new(model: std::sync::Arc<Qwen35Model>) -> Self {
        Self {
            model,
            slot: std::sync::Mutex::new(None),
        }
    }

    /// The source model, also used for generation and shared prefixes.
    pub fn model(&self) -> &Qwen35Model {
        &self.model
    }

    const RETAIN_BYTES: usize = 256 * 1024 * 1024;

    fn capacity(s: &PrefillScratch) -> Result<usize, InferenceError> {
        checked_phase_sum(&[
            s.phase.values.capacity(),
            s.hidden.capacity(),
            s.residual.capacity(),
        ])
    }

    fn fits(s: &PrefillScratch, bytes: usize) -> bool {
        Self::capacity(s).is_ok_and(|n| n <= bytes / size_of::<f32>())
    }

    fn row_layout(&self, tokens: usize) -> Result<(usize, usize, usize), InferenceError> {
        let cfg = &self.model.config;
        let hidden = checked_prefill_product(tokens, cfg.hidden_size)?;
        let phase = PhaseLayout::new(cfg, tokens)?.len;
        Ok((phase, hidden, checked_phase_sum(&[phase, hidden, hidden])?))
    }

    /// Prepare a shared prefix, releasing idle independent storage before a large prefill.
    pub fn prepare_shared_prefix(
        &self,
        rows: &[(&[u32], &[u32])],
        cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Option<ScoringPrefix>>, InferenceError> {
        self.prepare_shared_bounded(rows, cancel, Self::RETAIN_BYTES)
    }

    pub(crate) fn prepare_shared_bounded(
        &self,
        rows: &[(&[u32], &[u32])],
        cancel: &mut dyn FnMut() -> bool,
        bytes: usize,
    ) -> Result<Option<Option<ScoringPrefix>>, InferenceError> {
        self.model
            .prepare_shared_scoring_prefix(rows, cancel, |longest| {
                let Ok(mut slot) = self.slot.try_lock() else {
                    return;
                };
                let Some(s) = slot.as_deref() else { return };
                let (Ok(idle), Ok((_, _, next))) = (Self::capacity(s), self.row_layout(longest))
                else {
                    return;
                };
                // A shared batch cannot borrow this slot. Leave room for the longest
                // row and never keep more than half the budget idle alongside it.
                if idle.saturating_add(idle.max(next)) > bytes / size_of::<f32>() {
                    *slot = None;
                }
            })
    }

    /// Reserve capacity for independent rows in this request, without prefilling any row.
    pub fn reserve_rows(&self, lengths: impl Iterator<Item = usize>) {
        self.reserve_bounded(lengths, Self::RETAIN_BYTES);
    }

    fn reserve_bounded(&self, mut lengths: impl Iterator<Item = usize>, bytes: usize) {
        let Some(first) = lengths.next() else { return };
        let Some(longest) = lengths.try_fold(first, |n, k| (k != 0).then_some(n.max(k))) else {
            return;
        };
        let cfg = &self.model.config;
        if first == 0 || longest <= first || cfg.is_moe() || longest > self.model.max_context() {
            return;
        }
        let Ok((phase, hidden, total)) = self.row_layout(longest) else {
            return;
        };
        if total > bytes / size_of::<f32>() {
            return;
        }
        let Ok(mut slot) = self.slot.try_lock() else {
            return;
        };
        if slot.as_ref().is_some_and(|s| s.hidden.capacity() >= hidden) {
            return;
        }
        // Retire the smaller allocation first. Unused rows need no initialization on cancellation.
        *slot = None;
        let mut s = Box::new(PrefillScratch::new(cfg));
        if s.phase.values.try_reserve_exact(phase).is_ok()
            && s.hidden.try_reserve_exact(hidden).is_ok()
            && s.residual.try_reserve_exact(hidden).is_ok()
            && Self::fits(&s, bytes)
        {
            *slot = Some(s);
        }
    }

    /// Score a row from position zero, with the normal per-layer cancellation checks.
    pub fn score(
        &self,
        prompt: &[u32],
        letters: &[u32],
        cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Option<lattice_compute::option_scoring::OptionScores>, InferenceError> {
        self.score_bounded(prompt, letters, cancel, Self::RETAIN_BYTES)
    }

    fn score_bounded(
        &self,
        prompt: &[u32],
        letters: &[u32],
        cancel: &mut dyn FnMut() -> bool,
        retain_bytes: usize,
    ) -> Result<Option<lattice_compute::option_scoring::OptionScores>, InferenceError> {
        use std::sync::TryLockError;

        let model = self.model();
        let cfg = &model.config;
        let mut fresh = || model.score_option_letters_batched_with_cancel(prompt, letters, cancel);
        if cfg.is_moe() {
            return fresh();
        }
        let mut slot = match self.slot.try_lock() {
            Ok(slot) => slot,
            Err(TryLockError::WouldBlock) => return fresh(),
            Err(TryLockError::Poisoned(error)) => {
                self.slot.clear_poison();
                error.into_inner()
            }
        };
        model.check_option_scoring_input(prompt, letters)?;
        let needed = checked_prefill_product(prompt.len(), cfg.hidden_size)?;
        // All three row arrays scale with the same token count for this model.
        // Drop an undersized set before allocation so a one-row increase cannot double it.
        let mut scratch = slot
            .take()
            .filter(|s| s.hidden.capacity() >= needed)
            .unwrap_or_else(|| Box::new(PrefillScratch::new(cfg)));
        let logits = model.prefill_prompt_with_cancel(
            prompt,
            None,
            &mut scratch,
            model.lora.as_ref(),
            cancel,
        )?;
        if Self::fits(&scratch, retain_bytes) {
            *slot = Some(scratch);
        }
        let Some(logits) = logits else {
            return Ok(None);
        };
        lattice_compute::option_scoring::option_scores_from_logits(&logits, letters).map(Some)
    }

    /// Reserved capacity in prompt tokens, for integration tests.
    #[cfg(feature = "test-utils")]
    pub fn retained_tokens(&self) -> Option<usize> {
        self.slot
            .try_lock()
            .ok()?
            .as_ref()?
            .hidden
            .capacity()
            .checked_div(self.model.config.hidden_size)
    }
}

#[cfg(test)]
#[path = "batch_prefill_scratch_tests.rs"]
mod scratch_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::gdn::require_qwen35_gdn_geometry;
    use crate::model::qwen35::{ForwardScratch, ModelWeights};
    use lattice_arch::qwen35_config::LayerType;
    use lattice_compute::lora_hook::LoraHook;
    use lattice_tokenizer::bpe::BpeTokenizer;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    #[test]
    fn test_softplus_prefill_matches_gdn_softplus() {
        for i in 0..=3200 {
            let x = -40.0 + i as f32 * 0.025;
            assert_eq!(
                softplus_prefill(x).to_bits(),
                softplus(x).to_bits(),
                "softplus_prefill({x}) diverges from gdn::softplus"
            );
        }
    }

    /// Verify that batched prompt prefill matches the legacy token-by-token path.
    #[test]
    fn test_prefill_matches_sequential() {
        let cfg = tiny_test_config();
        let model = build_random_model(cfg.clone(), 0x1234_5678_9abc_def0);

        let prompt_ids = vec![1, 7, 3, 9, 4, 2, 5, 6, 8];

        let (seq_logits, seq_states, seq_kv) = run_sequential_prefill(&model, &prompt_ids);
        let (batch_logits, batch_states, batch_kv) = run_batched_prefill(&model, &prompt_ids);

        assert_eq!(seq_kv.seq_len, batch_kv.seq_len);
        assert_eq!(seq_kv.seq_len, prompt_ids.len());

        assert_allclose("logits", &seq_logits, &batch_logits, 1e-5);

        assert_eq!(seq_kv.k.len(), batch_kv.k.len());
        assert_eq!(seq_kv.v.len(), batch_kv.v.len());
        for i in 0..seq_kv.k.len() {
            assert_eq!(seq_kv.k[i].len(), batch_kv.k[i].len());
            assert_eq!(seq_kv.v[i].len(), batch_kv.v[i].len());
            assert_allclose(&format!("kv.k[{i}]"), &seq_kv.k[i], &batch_kv.k[i], 1e-5);
            assert_allclose(&format!("kv.v[{i}]"), &seq_kv.v[i], &batch_kv.v[i], 1e-5);
        }

        assert_eq!(seq_states.len(), batch_states.len());
        for i in 0..seq_states.len() {
            assert_allclose(
                &format!("state[{i}].s_matrices"),
                &seq_states[i].s_matrices,
                &batch_states[i].s_matrices,
                1e-5,
            );
            assert_allclose(
                &format!("state[{i}].conv_buffer"),
                &seq_states[i].conv_buffer,
                &batch_states[i].conv_buffer,
                1e-5,
            );
        }
    }

    #[test]
    fn test_prefill_matches_sequential_untied_lm_head() {
        let mut cfg = tiny_test_config();
        cfg.tie_word_embeddings = false;

        let mut model = build_random_model(cfg.clone(), 0xBEEF_FACE_1234_5678);
        let lm_head = random_vec(&mut 0xDEAD_C0DE_u64, cfg.vocab_size * cfg.hidden_size, 0.02);
        model.weights.lm_head = Some(lm_head.into());

        let prompt_ids = vec![1, 7, 3, 9, 4, 2, 5, 6, 8];
        let (seq_logits, _, _) = run_sequential_prefill(&model, &prompt_ids);
        let (batch_logits, _, _) = run_batched_prefill(&model, &prompt_ids);

        assert_allclose("untied_lm_head_logits", &seq_logits, &batch_logits, 1e-5);
    }

    /// [`build_random_model`] with every layer's FFN replaced by `experts`
    /// routed experts, `per_token` of them per token, beside a shared expert.
    fn build_random_moe_model(
        seed: u64,
        experts: usize,
        per_token: usize,
        inter: usize,
    ) -> Qwen35Model {
        use crate::model::qwen35::{MoeRouter, RoutedExperts, SharedExpert};
        let mut cfg = tiny_test_config();
        cfg.num_experts = Some(experts);
        cfg.num_experts_per_tok = Some(per_token);
        cfg.moe_intermediate_size = Some(inter);
        cfg.shared_expert_intermediate_size = Some(inter);
        let mut model = build_random_model(cfg, seed);
        let h = model.config.hidden_size;
        let mut rng = seed.rotate_left(29) | 1;
        for (_, common) in &mut model.weights.layers {
            common.ffn = FeedForwardWeights::Moe(MoeLayerWeights {
                router: MoeRouter::new(
                    random_vec(&mut rng, experts * h, 0.5),
                    experts,
                    per_token,
                    h,
                )
                .expect("router"),
                experts: RoutedExperts::new(
                    random_vec(&mut rng, experts * 2 * inter * h, 0.05),
                    random_vec(&mut rng, experts * h * inter, 0.05),
                    experts,
                    h,
                    inter,
                )
                .expect("experts"),
                shared_expert: SharedExpert::new(
                    random_vec(&mut rng, inter * h, 0.05),
                    random_vec(&mut rng, inter * h, 0.05),
                    random_vec(&mut rng, h * inter, 0.05),
                    random_vec(&mut rng, h, 0.5),
                    h,
                    inter,
                )
                .expect("shared expert"),
            });
        }
        model
    }

    #[test]
    fn moe_option_scores_use_fresh_scratch() {
        let scorer = CpuOptionScorer::new(Arc::new(build_random_moe_model(742, 8, 2, 48)));
        scorer.reserve_rows([2, 9].into_iter());
        assert!(scorer.slot.lock().unwrap().is_none());
        let row = &[2, 3, 5, 7];
        let labels = &[1, 3];
        let expected = scorer
            .model()
            .score_option_letters_batched(row, labels)
            .unwrap();
        assert_eq!(
            scorer.score(row, labels, &mut || false).unwrap(),
            Some(expected)
        );
        assert!(scorer.slot.lock().unwrap().is_none());
    }

    #[test]
    fn moe_batched_ffn_matches_the_token_step_row_by_row() {
        let (experts, per_token, inter) = (8, 2, 48);
        let model = build_random_moe_model(0x0E0E_1234_5678_9ABC, experts, per_token, inter);
        let cfg = &model.config;
        let hidden = cfg.hidden_size;
        let rows = 37;
        let (_, common) = &model.weights.layers[0];
        let FeedForwardWeights::Moe(moe) = &common.ffn else {
            panic!("fixture uses MoE FFNs")
        };
        let mut scratch = PrefillScratch::new(cfg);
        scratch.ensure_capacity(cfg, rows).expect("capacity");
        let input = random_vec(&mut 0x7777_1234_u64, rows * hidden, 1.0);
        scratch.hidden[..rows * hidden].copy_from_slice(&input);
        model
            .ffn_batch_from_hidden(common, &mut scratch, rows, model.lora.as_ref(), 0)
            .expect("MoE FFN");
        let batched = scratch.phase.ffn().ffn_batch[..rows * hidden].to_vec();
        let routes = scratch.moe_routes.clone();

        let mut used = BTreeSet::new();
        let mut token = ForwardScratch::new();
        for row in 0..rows {
            token.ffn_out = input[row * hidden..(row + 1) * hidden].to_vec();
            token.input_tmp = vec![0.0; hidden];
            token.expert_out = vec![0.0; hidden];
            token.gate_buf = vec![0.0; inter];
            token.up_buf = vec![0.0; inter];
            token.down_input = vec![0.0; inter];
            crate::model::qwen35::moe::moe_ffn_step(moe, &mut token, hidden);
            used.extend(token.router_selected[..per_token].iter().map(|&(id, _)| id));
            let route_bits = |routes: &[(usize, f32)]| -> Vec<(usize, u32)> {
                routes.iter().map(|&(id, w)| (id, w.to_bits())).collect()
            };
            assert_eq!(
                route_bits(&token.router_selected[..per_token]),
                route_bits(&routes[row * per_token..(row + 1) * per_token]),
                "row {row}: the batched router must choose and weigh like the token step"
            );
            assert_allclose(
                &format!("row {row}"),
                &token.ffn_out[..hidden],
                &batched[row * hidden..(row + 1) * hidden],
                1e-6,
            );
        }
        assert!(
            used.len() > per_token,
            "the rows must spread over several experts, used {used:?}"
        );
    }

    #[test]
    fn moe_batched_prefill_matches_sequential() {
        let model = build_random_moe_model(0xfeed_face_cafe_beef, 6, 2, 40);
        assert!(model.config.is_moe());
        for len in [1, 9, 70] {
            let prompt: Vec<u32> = (0..len)
                .map(|index| ((index * 11 + 5) % model.config.vocab_size) as u32)
                .collect();
            let (seq_logits, seq_states, seq_kv) = run_sequential_prefill(&model, &prompt);
            let (batch_logits, batch_states, batch_kv) = run_batched_prefill(&model, &prompt);
            assert_eq!(batch_kv.seq_len, len);
            assert!(seq_logits.iter().any(|value| value.abs() > 1e-8));
            assert_allclose("moe logits", &seq_logits, &batch_logits, 1e-5);
            for i in 0..seq_kv.k.len() {
                assert_allclose("moe kv.k", &seq_kv.k[i], &batch_kv.k[i], 1e-5);
                assert_allclose("moe kv.v", &seq_kv.v[i], &batch_kv.v[i], 1e-5);
            }
            for i in 0..seq_states.len() {
                assert_allclose(
                    "moe gdn state",
                    &seq_states[i].s_matrices,
                    &batch_states[i].s_matrices,
                    1e-5,
                );
                assert_allclose(
                    "moe gdn convolution",
                    &seq_states[i].conv_buffer,
                    &batch_states[i].conv_buffer,
                    1e-5,
                );
            }
        }
    }

    /// A router whose logits are all non-finite drops the routed experts for
    /// that token and keeps the shared expert, in the batch as in the token step.
    #[test]
    fn moe_batched_prefill_drops_the_routed_experts_of_a_non_finite_router_row() {
        let mut model = build_random_moe_model(0x0BAD_2047_1357_9BDF, 4, 2, 32);
        let FeedForwardWeights::Moe(moe) = &mut model.weights.layers[1].1.ffn else {
            panic!("fixture uses MoE FFNs")
        };
        moe.router.gate.fill(f32::NAN);
        let prompt = [1, 7, 3, 9, 4, 2, 5];
        let (seq_logits, _, _) = run_sequential_prefill(&model, &prompt);
        let (batch_logits, _, _) = run_batched_prefill(&model, &prompt);
        assert_allclose("non-finite router logits", &seq_logits, &batch_logits, 1e-5);
    }

    /// A router row that fails closed gives every route zero weight, and a
    /// route with no weight is skipped: a non-finite routed expert behind it
    /// leaves the logits exactly as finite experts do, in the batch as in the
    /// token step.
    #[test]
    fn moe_prefill_skips_a_non_finite_expert_behind_a_zero_weight_route() {
        let build = |experts: Option<f32>| {
            let mut model = build_random_moe_model(0x0BAD_2047_1357_9BDF, 4, 2, 32);
            let FeedForwardWeights::Moe(moe) = &mut model.weights.layers[1].1.ffn else {
                panic!("fixture uses MoE FFNs")
            };
            moe.router.gate.fill(f32::NAN);
            if let Some(value) = experts {
                moe.experts.gate_up_proj.fill(value);
                moe.experts.down_proj.fill(value);
            }
            model
        };
        let prompt = [1, 7, 3, 9, 4, 2, 5];
        let finite = build(None);
        let (expected_batch, _, _) = run_batched_prefill(&finite, &prompt);
        let (expected_seq, _, _) = run_sequential_prefill(&finite, &prompt);
        assert!(expected_batch.iter().all(|value| value.is_finite()));
        for poison in [f32::NAN, f32::INFINITY] {
            let poisoned = build(Some(poison));
            let (batch, _, _) = run_batched_prefill(&poisoned, &prompt);
            let (seq, _, _) = run_sequential_prefill(&poisoned, &prompt);
            assert_eq!(batch, expected_batch, "batched prefill, experts {poison}");
            assert_eq!(seq, expected_seq, "token step, experts {poison}");
        }
    }

    /// A non-trivial LoRA hook that adds a fixed delta to a specific (layer, module) pair.
    struct FixedDeltaLoraHook {
        target_layer: usize,
        target_module: &'static str,
        delta: f32,
    }

    struct InactiveLoraHook;

    impl LoraHook for InactiveLoraHook {
        fn apply(&self, _layer_idx: usize, _module: &str, _x: &[f32], _output: &mut [f32]) {
            panic!("inactive projection must not call apply")
        }

        fn is_active(&self, _layer_idx: usize, _module: &str) -> bool {
            false
        }
    }

    #[test]
    fn inactive_lora_projections_skip_every_row() {
        let cfg = tiny_test_config();
        let mut model = build_random_model(cfg, 0xdead_beef_cafe_4321);
        let prompt_ids = [1, 7, 3, 9, 4];
        let (expected, _, _) = run_batched_prefill(&model, &prompt_ids);
        model.lora = Box::new(InactiveLoraHook);
        let (actual, _, _) = run_batched_prefill(&model, &prompt_ids);
        assert_eq!(actual, expected);
    }

    #[test]
    fn final_norm_only_changes_the_last_prompt_row() {
        let cfg = tiny_test_config();
        let mut model = build_random_model(cfg.clone(), 0xdead_beef_cafe_5678);
        for (attention, common) in &mut model.weights.layers {
            match attention {
                AttentionWeights::Linear(weights) => {
                    weights.out_proj.as_f32_mut().unwrap().fill(0.0)
                }
                AttentionWeights::Full(weights) => weights.o_proj.as_f32_mut().unwrap().fill(0.0),
            }
            let FeedForwardWeights::Dense(weights) = &mut common.ffn else {
                panic!("fixture uses dense FFNs")
            };
            weights.down_proj.as_f32_mut().unwrap().fill(0.0);
        }
        let prompt_ids = [1, 7, 3, 9, 4];
        let hidden = cfg.hidden_size;
        let expected: Vec<f32> = prompt_ids
            .iter()
            .flat_map(|&id| {
                let start = id as usize * hidden;
                model.weights.embed_tokens.as_f32().unwrap()[start..start + hidden]
                    .iter()
                    .copied()
            })
            .collect();
        let last_start = (prompt_ids.len() - 1) * hidden;
        let mut normalized = expected.clone();
        qwen35_rms_norm(
            &mut normalized,
            &model.weights.final_norm,
            hidden,
            cfg.rms_norm_eps,
        );
        assert_ne!(&normalized[..last_start], &expected[..last_start]);
        let mut gdn_states: Vec<_> = (0..cfg.num_linear_attention_layers())
            .map(|_| GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(&cfg)))
            .collect();
        let mut kv_cache = KvCache::new(cfg.num_full_attention_layers());
        kv_cache.reserve(prompt_ids.len(), cfg.full_kv_dim());
        let mut scratch = PrefillScratch::new(&cfg);
        model
            .prefill_prompt(
                &prompt_ids,
                &mut gdn_states,
                &mut kv_cache,
                &mut scratch,
                model.lora.as_ref(),
            )
            .expect("prefill");
        assert_eq!(&scratch.hidden[..last_start], &expected[..last_start]);
        assert_allclose(
            "final normalized row",
            &scratch.hidden[last_start..prompt_ids.len() * hidden],
            &normalized[last_start..],
            1e-7,
        );
    }

    impl lattice_compute::lora_hook::LoraHook for FixedDeltaLoraHook {
        fn apply(&self, layer_idx: usize, module: &str, _x: &[f32], output: &mut [f32]) {
            if layer_idx == self.target_layer && module == self.target_module {
                for v in output.iter_mut() {
                    *v += self.delta;
                }
            }
        }
    }

    #[test]
    fn test_lora_hook_changes_prefill_output() {
        let cfg = tiny_test_config();
        let mut model = build_random_model(cfg.clone(), 0xdead_beef_cafe_1234);

        let prompt_ids = vec![1, 7, 3, 9, 4];

        let (baseline_logits, _, _) = run_batched_prefill(&model, &prompt_ids);

        model.lora = Box::new(FixedDeltaLoraHook {
            target_layer: 0,
            target_module: "gate_proj",
            delta: 1.0,
        });

        let (lora_logits, _, _) = run_batched_prefill(&model, &prompt_ids);

        assert_eq!(baseline_logits.len(), lora_logits.len());
        let any_different = baseline_logits
            .iter()
            .zip(lora_logits.iter())
            .any(|(a, b)| (a - b).abs() > 1e-6);
        assert!(
            any_different,
            "LoRA hook should change batch prefill logits but all values are identical"
        );
    }

    #[test]
    fn test_lora_hook_changes_decode_output() {
        let cfg = tiny_test_config();
        let mut model = build_random_model(cfg.clone(), 0xfeed_1234_abcd_5678);

        let token_id = 3u32;
        let position = 0usize;
        let num_linear = cfg.num_linear_attention_layers();
        let num_full = cfg.num_full_attention_layers();

        let baseline_logits = {
            let mut gdn_states: Vec<GatedDeltaNetState> = (0..num_linear)
                .map(|_| GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(&cfg)))
                .collect();
            let mut kv_cache = KvCache::new(num_full);
            let mut scratch = ForwardScratch::new();
            model.forward_step(
                token_id,
                position,
                &mut gdn_states,
                &mut kv_cache,
                &mut scratch,
            );
            scratch.logits[..cfg.vocab_size].to_vec()
        };

        model.lora = Box::new(FixedDeltaLoraHook {
            target_layer: 0,
            target_module: "gate_proj",
            delta: 1.0,
        });

        let lora_logits = {
            let mut gdn_states: Vec<GatedDeltaNetState> = (0..num_linear)
                .map(|_| GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(&cfg)))
                .collect();
            let mut kv_cache = KvCache::new(num_full);
            let mut scratch = ForwardScratch::new();
            model.forward_step(
                token_id,
                position,
                &mut gdn_states,
                &mut kv_cache,
                &mut scratch,
            );
            scratch.logits[..cfg.vocab_size].to_vec()
        };

        assert_eq!(baseline_logits.len(), lora_logits.len());
        let any_different = baseline_logits
            .iter()
            .zip(lora_logits.iter())
            .any(|(a, b)| (a - b).abs() > 1e-6);
        assert!(
            any_different,
            "LoRA hook should change decode logits but all values are identical"
        );
    }

    #[test]
    fn test_lora_hook_prefill_decode_agreement() {
        let cfg = tiny_test_config();
        let mut model = build_random_model(cfg.clone(), 0x1111_2222_3333_4444);

        model.lora = Box::new(FixedDeltaLoraHook {
            target_layer: 0,
            target_module: "gate_proj",
            delta: 0.5,
        });

        let prompt_ids = vec![1, 7, 3, 9, 4, 2, 5, 6, 8];

        let (seq_logits, _, _) = run_sequential_prefill(&model, &prompt_ids);
        let (batch_logits, _, _) = run_batched_prefill(&model, &prompt_ids);

        assert_allclose("lora_prefill_logits", &seq_logits, &batch_logits, 1e-5);
    }

    type CallLog = BTreeMap<(usize, String), Vec<(Vec<u32>, usize)>>;

    struct SpyHook(Arc<Mutex<CallLog>>);

    impl LoraHook for SpyHook {
        fn apply(&self, layer: usize, module: &str, x: &[f32], output: &mut [f32]) {
            self.0
                .lock()
                .unwrap()
                .entry((layer, module.into()))
                .or_default()
                .push((x.iter().map(|v| v.to_bits()).collect(), output.len()));
        }
    }

    fn check_projection_reads(cfg: &Qwen35Config, log: &Mutex<CallLog>, tokens: usize) {
        let mut log = log.lock().unwrap();
        let h = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        for (layer, kind) in cfg.layer_types.iter().enumerate() {
            let mut take = |name: &str, input: usize, output: usize| {
                let rows = log
                    .remove(&(layer, name.to_owned()))
                    .unwrap_or_else(|| panic!("missing layer {layer} {name}"));
                assert_eq!(rows.len(), tokens, "layer {layer} {name}");
                rows.into_iter()
                    .map(|(row, width)| {
                        assert_eq!((row.len(), width), (input, output), "layer {layer} {name}");
                        row
                    })
                    .collect::<Vec<_>>()
            };
            match kind {
                LayerType::FullAttention => {
                    let q = cfg.full_q_dim();
                    let kv = cfg.full_kv_dim();
                    let rows = take("q_proj", h, 2 * q);
                    assert_eq!(rows, take("k_proj", h, kv), "early overwrite before K");
                    assert_eq!(rows, take("v_proj", h, kv), "early overwrite before V");
                    take("o_proj", q, h);
                }
                LayerType::LinearAttention => {
                    let dim = cfg.linear_output_dim();
                    let heads = cfg.linear_num_value_heads();
                    let rows = take("in_proj_qkv", h, cfg.linear_qkv_dim());
                    assert_eq!(rows, take("in_proj_z", h, dim), "early overwrite before Z");
                    assert_eq!(
                        rows,
                        take("in_proj_b", h, heads),
                        "early overwrite before beta"
                    );
                    assert_eq!(
                        rows,
                        take("in_proj_a", h, heads),
                        "early overwrite before alpha"
                    );
                    take("out_proj", dim, h);
                }
            }
            assert_eq!(take("gate_proj", h, ff), take("up_proj", h, ff));
            take("down_proj", ff, h);
        }
        assert!(log.is_empty(), "unexpected projections");
    }

    #[test]
    fn test_batch_prefill_lora_hook_invoked_at_every_projection() {
        let cfg = tiny_test_config();
        let mut model = build_random_model(cfg.clone(), 0xABCD_EF01_CAFE_1234);
        let calls = Arc::new(Mutex::new(CallLog::new()));
        model.lora = Box::new(SpyHook(Arc::clone(&calls)));

        let prompt = [1, 7, 3, 9, 4];
        let (_, states, cache) = run_batched_prefill(&model, &prompt);
        check_projection_reads(&cfg, &calls, prompt.len());

        let suffixes = [&prompt[..2], &prompt[2..]];
        model
            .prefill_rows_after_state_with_cancel(&states, &cache, &suffixes, &mut || false)
            .unwrap()
            .expect("no cancellation");
        check_projection_reads(&cfg, &calls, prompt.len());
    }

    /// Compare prompt prefill throughput for the sequential and batched paths.
    ///
    /// Run with:
    ///
    /// `cargo test --release bench_prefill_vs_sequential -- --nocapture --ignored`
    #[test]
    #[ignore = "release-mode manual performance bench"]
    fn bench_prefill_vs_sequential() {
        let cfg = benchmark_config();
        let model = build_random_model(cfg.clone(), 0xface_cafe_dead_beef);

        let prompt_lengths = [16usize, 32, 64, 128, 256];
        println!(
            "{:>6} | {:>14} | {:>14} | {:>8}",
            "tokens", "sequential tok/s", "batched tok/s", "speedup"
        );
        println!("{}", "-".repeat(54));

        for &prompt_len in &prompt_lengths {
            let prompt_ids: Vec<u32> = (0..prompt_len)
                .map(|i| ((i * 7 + 3) % (cfg.vocab_size - 1)) as u32)
                .collect();

            let iters = if prompt_len <= 64 { 8 } else { 4 };

            // Warmup.
            let _ = run_sequential_prefill(&model, &prompt_ids);
            let _ = run_batched_prefill(&model, &prompt_ids);

            let seq_start = Instant::now();
            for _ in 0..iters {
                let _ = run_sequential_prefill(&model, &prompt_ids);
            }
            let seq_elapsed = seq_start.elapsed();

            let batch_start = Instant::now();
            for _ in 0..iters {
                let _ = run_batched_prefill(&model, &prompt_ids);
            }
            let batch_elapsed = batch_start.elapsed();

            let total_tokens = (prompt_len * iters) as f64;
            let seq_tok_s = total_tokens / seq_elapsed.as_secs_f64();
            let batch_tok_s = total_tokens / batch_elapsed.as_secs_f64();
            let speedup = batch_tok_s / seq_tok_s;

            println!("{prompt_len:>6} | {seq_tok_s:>14.2} | {batch_tok_s:>14.2} | {speedup:>7.2}x");
        }
    }

    /// Execute the legacy token-by-token prompt prefill path.
    pub(super) fn run_sequential_prefill(
        model: &Qwen35Model,
        prompt_ids: &[u32],
    ) -> (Vec<f32>, Vec<GatedDeltaNetState>, KvCache) {
        let cfg = &model.config;
        let mut gdn_states: Vec<GatedDeltaNetState> = (0..cfg.num_linear_attention_layers())
            .map(|_| GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(cfg)))
            .collect();
        let mut kv_cache = KvCache::new(cfg.num_full_attention_layers());
        let mut scratch = ForwardScratch::new();

        for (pos, &token_id) in prompt_ids.iter().enumerate() {
            model.forward_step(token_id, pos, &mut gdn_states, &mut kv_cache, &mut scratch);
            if pos < prompt_ids.len() - 1 {
                kv_cache.seq_len += 1;
            }
        }
        kv_cache.seq_len = prompt_ids.len();

        (
            scratch.logits[..cfg.vocab_size].to_vec(),
            gdn_states,
            kv_cache,
        )
    }

    /// Execute the batched prompt prefill path under test.
    fn run_batched_prefill(
        model: &Qwen35Model,
        prompt_ids: &[u32],
    ) -> (Vec<f32>, Vec<GatedDeltaNetState>, KvCache) {
        let cfg = &model.config;
        let mut gdn_states: Vec<GatedDeltaNetState> = (0..cfg.num_linear_attention_layers())
            .map(|_| GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(cfg)))
            .collect();
        let mut kv_cache = KvCache::new(cfg.num_full_attention_layers());

        let kv_dim = cfg.full_kv_dim();
        for i in 0..cfg.num_full_attention_layers() {
            kv_cache.k[i].reserve(prompt_ids.len() * kv_dim);
            kv_cache.v[i].reserve(prompt_ids.len() * kv_dim);
        }

        let mut scratch = PrefillScratch::new(cfg);
        let logits = model
            .prefill_prompt(
                prompt_ids,
                &mut gdn_states,
                &mut kv_cache,
                &mut scratch,
                model.lora.as_ref(),
            )
            .expect("batched dense prefill should succeed");

        (logits, gdn_states, kv_cache)
    }

    /// Assert that two float slices are equal within an absolute tolerance.
    pub(super) fn assert_allclose(name: &str, lhs: &[f32], rhs: &[f32], tol: f32) {
        assert_eq!(
            lhs.len(),
            rhs.len(),
            "{name}: mismatched lengths ({} vs {})",
            lhs.len(),
            rhs.len()
        );
        for (i, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "{name}: non-finite value at index {i}: lhs={a}, rhs={b}"
            );
            let diff = (a - b).abs();
            if diff > tol {
                panic!(
                    "{name}: mismatch at index {i}: lhs={a:.8}, rhs={b:.8}, diff={diff:.8}, tol={tol:.8}"
                );
            }
        }
    }

    #[test]
    fn allclose_rejects_nonfinite_attention_parity_operands() {
        for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for (lhs, rhs) in [
                ([nonfinite], [1.0]),
                ([1.0], [nonfinite]),
                ([nonfinite], [nonfinite]),
            ] {
                assert!(
                    std::panic::catch_unwind(|| {
                        assert_allclose("nonfinite control", &lhs, &rhs, 1e-5)
                    })
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn test_prefill_blocked_attention_crosses_tiles() {
        let cfg = tiny_test_config();
        let model = build_random_model(cfg.clone(), 0x1234_5678_9abc_def0);
        for len in [65, 97, 129] {
            let prompt: Vec<u32> = (0..len)
                .map(|index| ((index * 7 + 3) % cfg.vocab_size) as u32)
                .collect();
            let (seq_logits, seq_states, seq_kv) = run_sequential_prefill(&model, &prompt);
            let (batch_logits, batch_states, batch_kv) = run_batched_prefill(&model, &prompt);
            assert_eq!(seq_kv.seq_len, len);
            assert_eq!(batch_kv.seq_len, len);
            assert!(seq_logits.iter().any(|value| value.abs() > 1e-8));
            assert_allclose("blocked logits", &seq_logits, &batch_logits, 1e-5);
            assert_eq!(seq_kv.k.len(), batch_kv.k.len());
            assert_eq!(seq_kv.v.len(), batch_kv.v.len());
            for i in 0..seq_kv.k.len() {
                assert_allclose("blocked kv.k", &seq_kv.k[i], &batch_kv.k[i], 1e-5);
                assert_allclose("blocked kv.v", &seq_kv.v[i], &batch_kv.v[i], 1e-5);
            }
            assert_eq!(seq_states.len(), batch_states.len());
            for i in 0..seq_states.len() {
                assert_allclose(
                    "blocked gdn state",
                    &seq_states[i].s_matrices,
                    &batch_states[i].s_matrices,
                    1e-5,
                );
                assert_allclose(
                    "blocked gdn convolution",
                    &seq_states[i].conv_buffer,
                    &batch_states[i].conv_buffer,
                    1e-5,
                );
            }
        }
    }

    /// Small model configuration used by the correctness test.
    pub(super) fn tiny_test_config() -> Qwen35Config {
        make_test_config(64, 128, 97, 8)
    }

    /// Moderately sized synthetic model used by the benchmark.
    fn benchmark_config() -> Qwen35Config {
        make_test_config(256, 768, 4096, 24)
    }

    /// Build a compact synthetic Qwen-style configuration for tests.
    fn make_test_config(
        hidden_size: usize,
        intermediate_size: usize,
        vocab_size: usize,
        num_hidden_layers: usize,
    ) -> Qwen35Config {
        let num_attention_heads = hidden_size / 16;
        let head_dim = 16;
        let num_key_value_heads = (num_attention_heads / 2).max(1);
        let linear_num_heads = hidden_size / 16;
        let linear_key_dim = 16;
        let linear_value_dim = 16;
        let full_attention_interval = 4;
        let layer_types = compute_test_layer_types(num_hidden_layers, full_attention_interval);

        Qwen35Config {
            hidden_size,
            num_hidden_layers,
            vocab_size,
            intermediate_size,
            rms_norm_eps: 1e-6,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            rope_parameters: None,
            linear_num_key_heads: linear_num_heads,
            linear_num_value_heads: Some(linear_num_heads),
            linear_key_head_dim: linear_key_dim,
            linear_value_head_dim: linear_value_dim,
            linear_conv_kernel_dim: 4,
            num_experts: None,
            num_experts_per_tok: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            output_router_logits: false,
            router_aux_loss_coef: None,
            tie_word_embeddings: true,
            full_attention_interval,
            layer_types,
            layer_mask: vec![true; num_hidden_layers],
            eos_token_id: (vocab_size - 1) as u32,
            max_position_embeddings: 1024,
            mtp_num_hidden_layers: 0,
            mtp_use_dedicated_embeddings: false,
            quarot_rotation_seed: None,
            vision_config: None,
            image_token_id: None,
            video_token_id: None,
            vision_start_token_id: None,
            vision_end_token_id: None,
        }
    }

    /// Recreate the `[linear, linear, linear, full]` layer schedule.
    fn compute_test_layer_types(num_layers: usize, interval: usize) -> Vec<LayerType> {
        (0..num_layers)
            .map(|i| {
                if (i + 1) % interval == 0 {
                    LayerType::FullAttention
                } else {
                    LayerType::LinearAttention
                }
            })
            .collect()
    }

    /// Construct a synthetic model with deterministic random weights.
    pub(super) fn build_random_model(cfg: Qwen35Config, seed: u64) -> Qwen35Model {
        let mut rng = seed.max(1);

        let embed_tokens = random_vec(&mut rng, cfg.vocab_size * cfg.hidden_size, 0.02);
        let final_norm = random_vec(&mut rng, cfg.hidden_size, 0.02);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer_type in &cfg.layer_types {
            let common = CommonLayerWeights {
                input_layernorm: random_vec(&mut rng, cfg.hidden_size, 0.02),
                post_attention_layernorm: random_vec(&mut rng, cfg.hidden_size, 0.02),
                ffn: crate::model::qwen35::FeedForwardWeights::Dense(
                    crate::model::qwen35::DenseFfnWeights {
                        gate_proj: random_vec(
                            &mut rng,
                            cfg.intermediate_size * cfg.hidden_size,
                            0.02,
                        )
                        .into(),
                        up_proj: random_vec(
                            &mut rng,
                            cfg.intermediate_size * cfg.hidden_size,
                            0.02,
                        )
                        .into(),
                        down_proj: random_vec(
                            &mut rng,
                            cfg.hidden_size * cfg.intermediate_size,
                            0.02,
                        )
                        .into(),
                    },
                ),
            };

            let attn = match layer_type {
                LayerType::LinearAttention => {
                    let qkv_dim = cfg.linear_qkv_dim();
                    let output_dim = cfg.linear_output_dim();
                    let num_heads = cfg.linear_num_key_heads;
                    let kernel = cfg.linear_conv_kernel_dim;

                    AttentionWeights::Linear(GatedDeltaNetWeights {
                        in_proj_qkv: random_vec(&mut rng, qkv_dim * cfg.hidden_size, 0.02).into(),
                        in_proj_qkv_rows: qkv_dim,
                        in_proj_qkv_cols: cfg.hidden_size,
                        in_proj_z: random_vec(&mut rng, output_dim * cfg.hidden_size, 0.02).into(),
                        in_proj_z_rows: output_dim,
                        in_proj_z_cols: cfg.hidden_size,
                        in_proj_b: random_vec(&mut rng, num_heads * cfg.hidden_size, 0.02),
                        in_proj_b_rows: num_heads,
                        in_proj_b_cols: cfg.hidden_size,
                        in_proj_a: random_vec(&mut rng, num_heads * cfg.hidden_size, 0.02),
                        in_proj_a_rows: num_heads,
                        in_proj_a_cols: cfg.hidden_size,
                        a_log: random_vec(&mut rng, num_heads, 0.02),
                        dt_bias: random_vec(&mut rng, num_heads, 0.02),
                        conv1d_weight: random_vec(&mut rng, qkv_dim * kernel, 0.02),
                        conv_dim: qkv_dim,
                        kernel_size: kernel,
                        norm_weight: random_vec(&mut rng, output_dim, 0.02),
                        out_proj: random_vec(&mut rng, cfg.hidden_size * output_dim, 0.02).into(),
                        out_proj_rows: cfg.hidden_size,
                        out_proj_cols: output_dim,
                    })
                }
                LayerType::FullAttention => {
                    let q_dim = cfg.full_q_dim();
                    let kv_dim = cfg.full_kv_dim();
                    let q_proj_dim = 2 * q_dim;

                    AttentionWeights::Full(FullAttentionLayerWeights {
                        q_proj: random_vec(&mut rng, q_proj_dim * cfg.hidden_size, 0.02).into(),
                        k_proj: random_vec(&mut rng, kv_dim * cfg.hidden_size, 0.02).into(),
                        v_proj: random_vec(&mut rng, kv_dim * cfg.hidden_size, 0.02).into(),
                        o_proj: random_vec(&mut rng, cfg.hidden_size * q_dim, 0.02).into(),
                        q_norm: random_vec(&mut rng, cfg.head_dim, 0.02),
                        k_norm: random_vec(&mut rng, cfg.head_dim, 0.02),
                    })
                }
            };

            layers.push((attn, common));
        }

        let rope = crate::model::qwen35::cpu_rope_table(&cfg);

        Qwen35Model {
            load_report: Default::default(),
            config: cfg,
            weights: ModelWeights {
                embed_tokens: embed_tokens.into(),
                lm_head: None,
                final_norm,
                layers,
            },
            tokenizer: dummy_tokenizer(),
            rope,
            lora: Box::new(lattice_compute::lora_hook::NoopLoraHook),
        }
    }

    /// Fill a vector with deterministic uniform noise in `[-scale, scale]`.
    fn random_vec(rng: &mut u64, len: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push((next_u32(rng) as f32 / u32::MAX as f32 * 2.0 - 1.0) * scale);
        }
        out
    }

    /// Advance the tiny xorshift RNG used by the synthetic weight builder.
    fn next_u32(state: &mut u64) -> u32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        (x >> 32) as u32
    }

    /// Minimal byte-level BPE tokenizer parsed from a string — no temp file, no
    /// cross-test races.
    fn dummy_tokenizer() -> BpeTokenizer {
        let json = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true },
  "post_processor": null,
  "decoder": { "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true },
  "model": {
    "type": "BPE",
    "dropout": null,
    "unk_token": "<unk>",
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": false,
    "byte_fallback": false,
    "ignore_merges": false,
    "vocab": { "<unk>": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, " ": 6 },
    "merges": []
  }
}"#;
        BpeTokenizer::from_tokenizer_json_str(json).expect("test tokenizer parses")
    }

    /// ADR-080 C1 (#780): RED before the fix, `running_sum.max(f32::MIN_POSITIVE)`
    /// silently replaced a NaN running denominator with a tiny positive
    /// finite value, turning `1.0 / running_sum` into an enormous
    /// (~8.5e37) finite number and exploding the output row into huge
    /// finite garbage instead of failing closed to zero. Query row 0
    /// (self-attends only, K0 finite) must stay clean and non-degenerate;
    /// query row 2 (causally attends to the NaN-poisoned K1) must fail
    /// closed to an exact-zero row.
    #[test]
    fn causal_tiled_attention_head_nan_key_fails_closed() {
        let head_dim = 4;
        let seq_len = 3;
        let q_stride = head_dim;
        let kv_stride = head_dim;
        let out_stride = head_dim;

        // Q rows all [1,0,0,0] so score(qi, ki) reduces to scale * K[ki][0].
        let q = [1.0f32, 0.0, 0.0, 0.0].repeat(seq_len);
        let mut k = vec![0.0f32; seq_len * head_dim];
        k[0] = 1.0; // K0: finite
        k[head_dim] = f32::NAN; // K1: poison
        k[2 * head_dim] = 0.5; // K2: finite
        let mut v = vec![0.0f32; seq_len * head_dim];
        v[0] = 10.0; // V0
        v[head_dim] = 20.0; // V1
        v[2 * head_dim] = 30.0; // V2

        let mut output = vec![1.0f32; seq_len * out_stride]; // nonzero: prove overwrite
        let config = TiledAttentionConfig::new(1, 1, head_dim);
        let mut buffers = TiledAttentionBuffers::default();
        blocked_attention::prepare_buffers(&config, &mut buffers).unwrap();

        causal_tiled_attention_head(
            &q,
            &k,
            &v,
            &mut output,
            seq_len,
            0,
            q_stride,
            kv_stride,
            out_stride,
            0,
            0,
            head_dim,
            1.0,
            &config,
            &mut buffers,
        );

        let row0 = &output[0..head_dim];
        assert!(
            (row0[0] - 10.0).abs() < 1e-4 && row0[1..].iter().all(|&v| v == 0.0),
            "query 0 (self-attends only) must be unaffected: {row0:?}"
        );
        let row2 = &output[2 * out_stride..2 * out_stride + head_dim];
        assert!(
            row2.iter().all(|&v| v == 0.0),
            "query 2 (causally attends to the NaN-poisoned position 1) must \
             fail closed to exact zero, got {row2:?}"
        );
    }
}
