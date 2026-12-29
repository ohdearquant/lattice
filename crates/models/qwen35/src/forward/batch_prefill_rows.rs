//! Several continuations of one cached model state, run as one batch.
//!
//! A decision request scores rows that share a prompt prefix: the prefix is
//! prefilled once and each row continues it by a few tokens. Scored one at a
//! time, every row reads all of the model's weights however short it is. Here
//! the rows' tokens are stacked, so each projection and feed-forward matrix is
//! read once for all of them. Only the steps that mix positions run row by
//! row: each linear-attention layer's recurrence starts from a copy of that
//! layer's prefix state, and each row's queries attend the prefix keys and the
//! row's own keys. No row reads another row's positions.

use super::{PhaseLayout, PrefillScratch, checked_prefill_product, gdn_scan, prefill_shape_error};
use crate::attention::gdn::{GatedDeltaNetState, GatedDeltaNetWeightsView};
use crate::model::qwen35::{
    AttentionView, FullAttentionLayerWeights, KvCache, Qwen35Model, qwen35_rms_norm,
};
use lattice_arch::qwen35_config::Qwen35Config;
use lattice_compute::lora_hook::LoraHook;
use lattice_inference_core::InferenceError;
use std::ops::Range;

/// The row lengths a packed batch's working set depends on: the token total,
/// the longest row and the row count. A batch grows by one row with
/// [`Self::with_row`], so finding where a batch ends costs one step per row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PackedRowsShape {
    tokens: usize,
    longest: usize,
    rows: usize,
}

impl PackedRowsShape {
    /// One row of `len` tokens.
    pub(crate) fn of_row(len: usize) -> Self {
        Self {
            tokens: len,
            longest: len,
            rows: 1,
        }
    }

    /// These rows and one more of `len` tokens, or `None` when a count
    /// overflows.
    pub(crate) fn with_row(self, len: usize) -> Option<Self> {
        Some(Self {
            tokens: self.tokens.checked_add(len)?,
            longest: self.longest.max(len),
            rows: self.rows.checked_add(1)?,
        })
    }

    /// The admission budget for these rows after a `cached_len`-position state, or `None`
    /// when the count overflows or the batch is beyond any buffer.
    ///
    /// Allow for per-token activations, one linear-attention layer's state,
    /// one full-attention layer's keys and values for the longest row, the
    /// read-out and any expert routes. The fixed workspaces for attention
    /// tiles and recurrence are excluded.
    pub(crate) fn working_set(&self, cfg: &Qwen35Config, cached_len: usize) -> Option<usize> {
        let Self {
            tokens,
            longest,
            rows,
        } = *self;
        packed_working_set(cfg, cached_len, tokens, longest, rows)
    }
}

/// [`PackedRowsShape::working_set`] for rows of `suffix_lens` tokens.
#[cfg(test)]
pub(crate) fn packed_rows_working_set(
    cfg: &Qwen35Config,
    cached_len: usize,
    suffix_lens: &[usize],
) -> Option<usize> {
    let tokens = suffix_lens
        .iter()
        .try_fold(0usize, |total, &len| total.checked_add(len))?;
    let longest = suffix_lens.iter().copied().max().unwrap_or(0);
    packed_working_set(cfg, cached_len, tokens, longest, suffix_lens.len())
}

// The head scan transposes its result into z before the next scan can reuse
// the output. The observer consumes the entire output in token order.
fn scan_rows(tokens: usize, longest: usize) -> usize {
    if cfg!(feature = "gdn-state-observer") {
        tokens
    } else {
        longest.min(tokens.div_ceil(2))
    }
}

fn packed_working_set(
    cfg: &Qwen35Config,
    cached_len: usize,
    tokens: usize,
    longest: usize,
    rows: usize,
) -> Option<usize> {
    // Preserve admission and projection sizes even when the live scan is smaller.
    let phase = PhaseLayout::new(cfg, tokens).ok()?.len;
    // Keep the third allowance to preserve batch boundaries and their rounding.
    let token_rows = tokens.checked_mul(cfg.hidden_size)?.checked_mul(3)?;
    let state = cfg
        .linear_num_value_heads()
        .checked_mul(cfg.linear_key_head_dim)?
        .checked_mul(cfg.linear_value_head_dim)?
        .checked_add(
            cfg.linear_qkv_dim()
                .checked_mul(cfg.linear_conv_kernel_dim.saturating_sub(1))?,
        )?;
    let row_kv = cached_len
        .checked_add(longest)?
        .checked_mul(cfg.full_kv_dim())?
        .checked_mul(2)?;
    let readout = rows.checked_mul(cfg.hidden_size.checked_add(cfg.vocab_size)?)?;
    // `moe_routes` and `moe_slots` hold one entry per route, `moe_offsets` one
    // per expert and one more.
    let routes = if cfg.is_moe() {
        tokens
            .checked_mul(cfg.num_experts_per_tok.unwrap_or(0))?
            .checked_mul(2 * size_of::<(usize, f32)>())?
            .checked_add(
                cfg.num_experts
                    .unwrap_or(0)
                    .checked_add(1)?
                    .checked_mul(size_of::<usize>())?,
            )?
    } else {
        0
    };
    [phase, token_rows, state, row_kv, readout]
        .iter()
        .try_fold(0usize, |total, &len| total.checked_add(len))?
        .checked_mul(size_of::<f32>())?
        .checked_add(routes)
}

/// Row counts of prefix batches since this thread's last observation.
#[cfg(test)]
pub(crate) fn take_scoring_batches() -> Vec<usize> {
    tests::BATCHES.take()
}

/// Capacities of the per-token and per-row buffers each prefix batch ran in, since this
/// thread's last observation.
#[cfg(test)]
pub(crate) fn take_scoring_capacities() -> Vec<[usize; 5]> {
    tests::CAPACITIES.take()
}

/// Buffer sets made for prefix batches since this thread's last observation.
#[cfg(test)]
pub(crate) fn take_scoring_buffer_sets() -> usize {
    tests::BUFFER_SETS.take()
}

/// One full-attention layer's keys, or values, for the prefix and a row of `longest` tokens.
fn row_kv_len(kv_dim: usize, cached_len: usize, longest: usize) -> Result<usize, InferenceError> {
    checked_prefill_product(
        cached_len
            .checked_add(longest)
            .ok_or_else(prefill_shape_error)?,
        kv_dim,
    )
}

/// The buffers packed batches run in, kept from one batch of a request to the next.
///
/// An allocator may keep a large block's pages resident after the block is freed. A request
/// that freed its buffers after every batch could then hold several batches' worth at once.
pub(crate) struct PackedRowsScratch {
    prefill: PrefillScratch,
    /// One full-attention layer's prefix keys, then the keys of the row in progress.
    row_k: Vec<f32>,
    /// The values beside `row_k`.
    row_v: Vec<f32>,
    /// The recurrence state of the row in progress.
    row_state: Option<GatedDeltaNetState>,
}

impl PackedRowsScratch {
    /// Empty buffers, sized by the first batch that runs in them.
    fn new(cfg: &Qwen35Config) -> Self {
        #[cfg(test)]
        tests::BUFFER_SETS.set(tests::BUFFER_SETS.get() + 1);
        Self {
            prefill: PrefillScratch::new(cfg),
            row_k: Vec::new(),
            row_v: Vec::new(),
            row_state: None,
        }
    }

    /// Buffers with room for the largest of `batches` after a `cached_len`-position state, so
    /// that no batch moves one. Reserved room is not written until a batch needs it.
    ///
    /// # Errors
    ///
    /// The shape refusals of the batched prefill.
    pub(crate) fn for_batches(
        cfg: &Qwen35Config,
        cached_len: usize,
        batches: impl Iterator<Item = PackedRowsShape>,
    ) -> Result<Self, InferenceError> {
        let (mut phase, mut tokens, mut longest) = (0, 0, 0);
        for batch in batches {
            let scan = scan_rows(batch.tokens, batch.longest);
            phase = phase.max(PhaseLayout::with_scan_rows(cfg, batch.tokens, scan)?.len);
            tokens = tokens.max(batch.tokens);
            longest = longest.max(batch.longest);
        }
        let hidden = checked_prefill_product(tokens, cfg.hidden_size)?;
        let kv_dim = if cfg.num_full_attention_layers() == 0 {
            0
        } else {
            cfg.checked_full_kv_dim()?
        };
        let row_kv = row_kv_len(kv_dim, cached_len, longest)?;

        let mut scratch = Self::new(cfg);
        scratch.prefill.phase.values.reserve_exact(phase);
        scratch.prefill.hidden.reserve_exact(hidden);
        scratch.prefill.residual.reserve_exact(hidden);
        scratch.row_k.reserve_exact(row_kv);
        scratch.row_v.reserve_exact(row_kv);
        Ok(scratch)
    }
}

impl Qwen35Model {
    /// The final-position logits of each of `suffixes`, every one continuing
    /// the state in `gdn_states` and `kv_cache`, row-major
    /// `[suffixes.len(), vocab_size]`. The state is read, never advanced.
    ///
    /// Each row's logits match a batched prefill of that suffix alone on a
    /// copy of the state within floating-point rounding: the row-by-row steps
    /// run the same kernels over the same rows, and the stacked matrix
    /// products round differently only because they block more rows together.
    ///
    /// `should_cancel` is asked before each layer; `Ok(None)` means it
    /// returned true.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an empty suffix or a mismatched state, and the
    /// shape refusals of the batched prefill.
    pub(crate) fn prefill_rows_after_state_with_cancel(
        &self,
        gdn_states: &[GatedDeltaNetState],
        kv_cache: &KvCache,
        suffixes: &[&[u32]],
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>, InferenceError> {
        self.prefill_rows_in_scratch(
            &mut PackedRowsScratch::new(&self.config),
            gdn_states,
            kv_cache,
            suffixes,
            should_cancel,
        )
    }

    /// [`Self::prefill_rows_after_state_with_cancel`] in the caller's buffers. What an earlier
    /// batch left in them is never read.
    pub(crate) fn prefill_rows_in_scratch(
        &self,
        scratch: &mut PackedRowsScratch,
        gdn_states: &[GatedDeltaNetState],
        kv_cache: &KvCache,
        suffixes: &[&[u32]],
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>, InferenceError> {
        #[cfg(test)]
        tests::BATCHES.with_borrow_mut(|batches| batches.push(suffixes.len()));
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let mut ranges: Vec<Range<usize>> = Vec::with_capacity(suffixes.len());
        let mut tokens = 0usize;
        for suffix in suffixes {
            if suffix.is_empty() {
                return Err(InferenceError::InvalidInput(
                    "packed row prefill: every row needs at least one token".into(),
                ));
            }
            let start = tokens;
            tokens = tokens
                .checked_add(suffix.len())
                .ok_or_else(prefill_shape_error)?;
            ranges.push(start..tokens);
        }
        let kv_dim = self.check_batched_state(tokens, gdn_states, kv_cache)?;
        if ranges.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let cached_len = kv_cache.seq_len;
        let longest = ranges.iter().map(|r| r.end - r.start).max().unwrap_or(0);
        let kv_dim = if kv_cache.k.is_empty() { 0 } else { kv_dim };
        let row_kv = row_kv_len(kv_dim, cached_len, longest)?;
        let last_len = checked_prefill_product(ranges.len(), hidden)?;
        let readout_len = checked_prefill_product(ranges.len(), cfg.vocab_size)?;

        let PackedRowsScratch {
            prefill: scratch,
            row_k,
            row_v,
            row_state,
        } = scratch;
        scratch.ensure_capacity_for_scan(cfg, tokens, scan_rows(tokens, longest))?;
        for row in [&mut *row_k, &mut *row_v] {
            row.clear();
            row.reserve_exact(row_kv);
        }
        #[cfg(test)]
        tests::CAPACITIES.with_borrow_mut(|seen| {
            seen.push([
                scratch.phase.values.capacity(),
                scratch.hidden.capacity(),
                scratch.residual.capacity(),
                row_k.capacity(),
                row_v.capacity(),
            ]);
        });

        for (t, &token_id) in suffixes.iter().copied().flatten().enumerate() {
            let dst = t * hidden;
            self.weights
                .embed_tokens
                .copy_row_into(token_id as usize, &mut scratch.hidden[dst..dst + hidden]);
        }

        let lora = self.lora.as_ref();
        let mut linear_idx = 0usize;
        let mut full_idx = 0usize;
        for layer_i in 0..cfg.num_hidden_layers {
            if should_cancel() {
                return Ok(None);
            }
            let (attn_weights, common) = &self.weights.layers[layer_i];
            self.attention_input_norm(common, scratch, tokens);
            match attn_weights.view() {
                AttentionView::Linear(gdn_w) => {
                    self.rows_linear_attention_layer(
                        &gdn_w,
                        &gdn_states[linear_idx],
                        row_state,
                        scratch,
                        &ranges,
                        lora,
                        layer_i,
                    );
                    linear_idx += 1;
                }
                AttentionView::Full(full_w) => {
                    self.rows_full_attention_layer(
                        full_w,
                        (&kv_cache.k[full_idx], &kv_cache.v[full_idx]),
                        (&mut *row_k, &mut *row_v),
                        scratch,
                        cached_len,
                        &ranges,
                        lora,
                        layer_i,
                    );
                    full_idx += 1;
                }
            }
            self.finish_layer(common, scratch, tokens, lora, layer_i)?;
        }

        if ranges.len() == 1 {
            return Ok(Some(self.last_position_logits(scratch, tokens)));
        }
        let mut last = vec![0.0f32; last_len];
        for (row, range) in last.chunks_exact_mut(hidden).zip(&ranges) {
            let end = range.end * hidden;
            row.copy_from_slice(&scratch.hidden[end - hidden..end]);
            qwen35_rms_norm(row, &self.weights.final_norm, hidden, cfg.rms_norm_eps);
        }
        let mut logits = vec![0.0f32; readout_len];
        self.weights.logits_weight().matmul_bt(
            &last,
            &mut logits,
            ranges.len(),
            hidden,
            cfg.vocab_size,
            &mut scratch.bf16,
        );
        Ok(Some(logits))
    }

    /// One GatedDeltaNet layer over the stacked rows: the projections once,
    /// then each row's recurrence from a copy of the layer's prefix state.
    fn rows_linear_attention_layer(
        &self,
        weights: &GatedDeltaNetWeightsView<'_>,
        prefix_state: &GatedDeltaNetState,
        row_state: &mut Option<GatedDeltaNetState>,
        scratch: &mut PrefillScratch,
        ranges: &[Range<usize>],
        lora: &dyn LoraHook,
        layer_idx: usize,
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let value_heads = cfg.linear_num_value_heads();
        let qkv_dim = cfg.linear_qkv_dim();
        let output_dim = cfg.linear_output_dim();
        let tokens = ranges.last().map_or(0, |r| r.end);

        let mut phase = scratch.phase.gdn();
        self.linear_attention_project(
            weights,
            &scratch.hidden[..tokens * hidden],
            &mut phase,
            &mut scratch.bf16,
            tokens,
            lora,
            layer_idx,
        );
        for range in ranges {
            let state = start_from(row_state, prefix_state);
            let limit = scan_rows(tokens, range.len());
            for start in range.clone().step_by(limit) {
                let len = limit.min(range.end - start);
                let end = start + len;
                let dst = if cfg!(feature = "gdn-state-observer") {
                    start
                } else {
                    0
                };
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
                    qkv: &mut phase.gdn_qkv_batch[start * qkv_dim..end * qkv_dim],
                    z: &mut phase.gdn_z_batch[start * output_dim..end * output_dim],
                    beta: &phase.gdn_beta_batch[start * value_heads..end * value_heads],
                    alpha: &phase.gdn_alpha_batch[start * value_heads..end * value_heads],
                    out: &mut phase.gdn_out_batch[dst * output_dim..(dst + len) * output_dim],
                };
                #[cfg(not(feature = "gdn-state-observer"))]
                gdn_scan::scan_by_head(cfg, weights, state, len, rows, work);
                #[cfg(feature = "gdn-state-observer")]
                gdn_scan::scan_per_token(cfg, weights, state, len, rows, work, layer_idx);
            }
        }
        #[cfg(not(feature = "gdn-state-observer"))]
        let scan_out = &phase.gdn_z_batch[..tokens * output_dim];
        #[cfg(feature = "gdn-state-observer")]
        let scan_out = &phase.gdn_out_batch[..tokens * output_dim];
        self.linear_attention_output(
            weights,
            scan_out,
            &mut scratch.hidden[..tokens * hidden],
            &mut scratch.bf16,
            tokens,
            lora,
            layer_idx,
        );
    }

    /// One full-attention layer over the stacked rows: the projections once,
    /// then each row's queries over the prefix keys followed by its own.
    fn rows_full_attention_layer(
        &self,
        weights: &FullAttentionLayerWeights,
        prefix: (&[f32], &[f32]),
        row_kv: (&mut Vec<f32>, &mut Vec<f32>),
        scratch: &mut PrefillScratch,
        cached_len: usize,
        ranges: &[Range<usize>],
        lora: &dyn LoraHook,
        layer_idx: usize,
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let q_dim = cfg.full_q_dim();
        let kv_dim = cfg.full_kv_dim();
        let q_proj_dim = 2 * q_dim;
        let tokens = ranges.last().map_or(0, |r| r.end);
        let (prefix_k, prefix_v) = prefix;
        let (row_k, row_v) = row_kv;

        let mut phase = scratch.phase.full();
        self.full_attention_project(
            weights,
            &scratch.hidden[..tokens * hidden],
            &mut phase,
            &mut scratch.bf16,
            tokens,
            lora,
            layer_idx,
        );
        row_k.clear();
        row_k.extend_from_slice(prefix_k);
        row_v.clear();
        row_v.extend_from_slice(prefix_v);
        let cached = prefix_k.len();
        phase.context_batch[..tokens * q_dim].fill(0.0);
        for range in ranges {
            // Every row's first token sits at the position after the prefix.
            self.full_attention_norm_rope(weights, &mut phase, range.clone(), cached_len);
            row_k.truncate(cached);
            row_v.truncate(cached);
            row_k.extend_from_slice(&phase.k_batch[range.start * kv_dim..range.end * kv_dim]);
            row_v.extend_from_slice(&phase.v_batch[range.start * kv_dim..range.end * kv_dim]);
            self.full_attention_context(
                &phase.q_batch[range.start * q_proj_dim..range.end * q_proj_dim],
                row_k,
                row_v,
                &mut phase.context_batch[range.start * q_dim..range.end * q_dim],
                range.end - range.start,
                cached_len,
                &scratch.tiled_config,
                &scratch.tiled_buffers,
                &scratch.tiled_workers,
            );
        }
        self.full_attention_output(
            weights,
            &mut phase,
            &mut scratch.hidden[..tokens * hidden],
            &mut scratch.bf16,
            tokens,
            lora,
            layer_idx,
        );
    }
}

/// `slot` holding a copy of `prefix`: the state a row's recurrence starts
/// from. Every linear-attention layer has the same geometry, so one slot
/// serves them all.
fn start_from<'a>(
    slot: &'a mut Option<GatedDeltaNetState>,
    prefix: &GatedDeltaNetState,
) -> &'a mut GatedDeltaNetState {
    let state = slot.get_or_insert_with(|| prefix.clone());
    state.s_matrices.copy_from_slice(&prefix.s_matrices);
    state.conv_buffer.copy_from_slice(&prefix.conv_buffer);
    state
}

#[cfg(test)]
mod tests {
    use super::super::tests::{build_random_model, tiny_test_config};
    use super::*;
    use crate::attention::gdn::require_qwen35_gdn_geometry;
    use std::cell::{Cell, RefCell};

    thread_local! {
        pub(crate) static BUFFER_SETS: Cell<usize> = const { Cell::new(0) };
        pub(crate) static BATCHES: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
        pub(crate) static CAPACITIES: RefCell<Vec<[usize; 5]>> =
            const { RefCell::new(Vec::new()) };
    }

    /// The state after a batched prefill of `prefix` from a fresh state.
    pub(crate) fn prefix_state(
        model: &Qwen35Model,
        prefix: &[u32],
    ) -> (Vec<GatedDeltaNetState>, KvCache) {
        let cfg = &model.config;
        let mut states: Vec<GatedDeltaNetState> = (0..cfg.num_linear_attention_layers())
            .map(|_| GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(cfg)))
            .collect();
        let mut kv = KvCache::new(cfg.num_full_attention_layers());
        model
            .prefill_tokens_batched_for_generate(prefix, &mut states, &mut kv)
            .expect("prefix prefill");
        (states, kv)
    }

    /// Each suffix prefilled alone on its own copy of the state.
    fn one_at_a_time(
        model: &Qwen35Model,
        states: &[GatedDeltaNetState],
        kv: &KvCache,
        suffixes: &[&[u32]],
    ) -> Vec<Vec<f32>> {
        let kv_dim = model.config.full_kv_dim();
        suffixes
            .iter()
            .map(|suffix| {
                let mut row_states = states.to_vec();
                let mut row_kv = kv.fork(kv.seq_len + suffix.len(), kv_dim);
                model
                    .prefill_tokens_batched_for_generate(suffix, &mut row_states, &mut row_kv)
                    .expect("row prefill")
            })
            .collect()
    }

    /// The largest difference between two rows over the larger row's scale.
    fn relative_diff(packed: &[f32], alone: &[f32]) -> f32 {
        assert_eq!(packed.len(), alone.len());
        assert!(packed.iter().chain(alone).all(|v| v.is_finite()));
        let scale = alone.iter().map(|v| v.abs()).fold(1e-6_f32, f32::max);
        packed
            .iter()
            .zip(alone)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max)
            / scale
    }

    fn suffixes_of(lens: &[usize], vocab: usize) -> Vec<Vec<u32>> {
        lens.iter()
            .enumerate()
            .map(|(row, &len)| {
                (0..len)
                    .map(|t| ((row * 31 + t * 7 + 5) % vocab) as u32)
                    .collect()
            })
            .collect()
    }

    /// Packed rows of unequal lengths, one of them crossing an attention query
    /// tile, against each row run alone. A row that read another row's keys or
    /// started its recurrence from another row's state would fail here.
    #[test]
    fn packed_rows_match_each_row_run_alone() {
        let cfg = tiny_test_config();
        let model = build_random_model(cfg.clone(), 0x7061_636b_6564_0001);
        let prefix: Vec<u32> = (0..12)
            .map(|t| ((t * 11 + 2) % cfg.vocab_size) as u32)
            .collect();
        let (states, kv) = prefix_state(&model, &prefix);
        let owned = suffixes_of(&[1, 5, 3, 70, 2, 9], cfg.vocab_size);
        let suffixes: Vec<&[u32]> = owned.iter().map(Vec::as_slice).collect();

        let packed = model
            .prefill_rows_after_state_with_cancel(&states, &kv, &suffixes, &mut || false)
            .expect("packed rows")
            .expect("not cancelled");
        let alone = one_at_a_time(&model, &states, &kv, &suffixes);

        assert_eq!(packed.len(), suffixes.len() * cfg.vocab_size);
        for (row, (packed_row, alone_row)) in
            packed.chunks_exact(cfg.vocab_size).zip(&alone).enumerate()
        {
            let diff = relative_diff(packed_row, alone_row);
            assert!(diff <= 1e-4, "row {row}: relative difference {diff:e}");
        }
        // The rows differ from one another, so a row answering with another
        // row's logits cannot pass.
        for pair in alone.windows(2) {
            assert!(relative_diff(&pair[0], &pair[1]) > 1e-3);
        }
        // The state is only read.
        let (fresh_states, fresh_kv) = prefix_state(&model, &prefix);
        assert_eq!(kv.seq_len, fresh_kv.seq_len);
        for (a, b) in states.iter().zip(&fresh_states) {
            assert_eq!(a.s_matrices, b.s_matrices);
            assert_eq!(a.conv_buffer, b.conv_buffer);
        }
        assert_eq!(kv.k, fresh_kv.k);
        assert_eq!(kv.v, fresh_kv.v);
    }

    #[test]
    fn packed_rows_refuse_an_empty_row_and_answer_no_rows_with_nothing() {
        let cfg = tiny_test_config();
        let model = build_random_model(cfg, 0x7061_636b_6564_0002);
        let (states, kv) = prefix_state(&model, &[1, 2, 3]);
        let rows: [&[u32]; 2] = [&[4, 5], &[]];
        let refused =
            model.prefill_rows_after_state_with_cancel(&states, &kv, &rows, &mut || false);
        assert!(matches!(refused, Err(InferenceError::InvalidInput(_))));
        let none = model
            .prefill_rows_after_state_with_cancel(&states, &kv, &[], &mut || false)
            .expect("no rows");
        assert_eq!(none, Some(Vec::new()));
    }

    #[test]
    fn packed_rows_stop_when_cancelled() {
        let cfg = tiny_test_config();
        let model = build_random_model(cfg, 0x7061_636b_6564_0003);
        let (states, kv) = prefix_state(&model, &[1, 2, 3]);
        let mut asked = 0;
        let out = model
            .prefill_rows_after_state_with_cancel(&states, &kv, &[&[4], &[5, 6]], &mut || {
                asked += 1;
                asked > 2
            })
            .expect("cancel is not an error");
        assert_eq!(out, None);
        assert_eq!(asked, 3);
    }

    #[test]
    fn packed_scan_preserves_batch_admission() {
        let mut cfg = tiny_test_config();
        cfg.hidden_size = 1024;
        cfg.intermediate_size = 3584;
        cfg.vocab_size = 248320;
        cfg.num_attention_heads = 8;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 256;
        cfg.linear_num_key_heads = 16;
        cfg.linear_num_value_heads = Some(16);
        cfg.linear_key_head_dim = 128;
        cfg.linear_value_head_dim = 128;
        for (tokens, longest, rows, budget, saved) in [
            (4473, 391, 12, 255_646_848, 18_893_952),
            (4692, 391, 12, 267_336_192, 19_819_008),
            (2737, 391, 7, 157_999_232, 11_561_088),
            (6466, 6466, 1, 375_937_280, 26_484_736),
        ] {
            let shape = PackedRowsShape {
                tokens,
                longest,
                rows,
            };
            assert_eq!(shape.working_set(&cfg, 538), Some(budget));
            let full = PhaseLayout::new(&cfg, tokens).unwrap();
            let limit = scan_rows(tokens, longest);
            let packed = PhaseLayout::with_scan_rows(&cfg, tokens, limit).unwrap();
            if cfg!(feature = "gdn-state-observer") {
                assert_eq!(packed, full);
            } else {
                assert_eq!((full.len - packed.len) * size_of::<f32>(), saved);
                assert_eq!(packed.gdn[4], limit * cfg.linear_output_dim());
                assert_eq!(&packed.gdn[..4], &full.gdn[..4]);
            }
        }
    }

    #[cfg(not(feature = "gdn-state-observer"))]
    #[test]
    fn packed_scan_keeps_convolution_and_recurrence_across_the_split() {
        let mut cfg = super::super::tests::make_test_config(32, 32, 97, 1);
        cfg.max_position_embeddings = 8192;
        let model = build_random_model(cfg.clone(), 0x5ca1);
        let (states, _) = prefix_state(&model, &[1, 4, 9, 16, 25]);
        let AttentionView::Linear(weights) = &model.weights.layers[0].0.view() else {
            panic!("expected linear attention");
        };
        let lora = model.lora.as_ref();
        for n in [2, 3, 2047, 2048, 2049, 3233, 4095, 4096, 4097, 6466] {
            let mut full = PrefillScratch::new(&cfg);
            let mut packed = PrefillScratch::new(&cfg);
            full.ensure_capacity(&cfg, n).unwrap();
            packed
                .ensure_capacity_for_scan(&cfg, n, scan_rows(n, n))
                .unwrap();
            for (i, x) in full.hidden.iter_mut().enumerate() {
                *x = (i % 101) as f32 * 0.01 - 0.5;
            }
            packed.hidden.copy_from_slice(&full.hidden);
            let mut expected = states[0].clone();
            model.prefill_linear_attention_layer(weights, &mut expected, &mut full, n, lora, 0);
            let mut actual = None;
            let range = 0..n;
            model.rows_linear_attention_layer(
                weights,
                &states[0],
                &mut actual,
                &mut packed,
                std::slice::from_ref(&range),
                lora,
                0,
            );
            let actual = actual.unwrap();
            let check = |name: &str, a: &[f32], b: &[f32]| {
                assert_eq!(a.len(), b.len());
                assert!(
                    a.iter()
                        .zip(b)
                        .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
                    "{name}, length {n}"
                );
            };
            check("conv", &expected.conv_buffer, &actual.conv_buffer);
            check("state", &expected.s_matrices, &actual.s_matrices);
            check("hidden", &full.hidden, &packed.hidden);
            let full = full.phase.gdn();
            let packed = packed.phase.gdn();
            check("convolved", full.gdn_qkv_batch, packed.gdn_qkv_batch);
            check("transposed", full.gdn_z_batch, packed.gdn_z_batch);
        }
    }

    #[test]
    fn the_working_set_grows_with_rows_and_with_the_prefix() {
        let cfg = tiny_test_config();
        let one = packed_rows_working_set(&cfg, 16, &[4]).expect("one row");
        let two = packed_rows_working_set(&cfg, 16, &[4, 4]).expect("two rows");
        let longer_prefix = packed_rows_working_set(&cfg, 64, &[4]).expect("longer prefix");
        assert!(one > 0);
        assert!(two > one);
        assert!(longer_prefix > one);
        // The read-out alone is a row of logits per row.
        assert!(two - one >= cfg.vocab_size * size_of::<f32>());
        assert_eq!(packed_rows_working_set(&cfg, 16, &[usize::MAX, 1]), None);
    }

    #[test]
    fn a_shape_grown_row_by_row_counts_each_prefix_of_the_rows() {
        let cfg = tiny_test_config();
        let lens = [3, 1, 70, 2, 70, 9, 1];
        for cached_len in [0, 16, 300] {
            let mut shape = PackedRowsShape::of_row(lens[0]);
            for end in 1..=lens.len() {
                if end > 1 {
                    shape = shape.with_row(lens[end - 1]).expect("no overflow");
                }
                assert_eq!(
                    shape.working_set(&cfg, cached_len),
                    packed_rows_working_set(&cfg, cached_len, &lens[..end]),
                    "{end} rows after {cached_len} positions"
                );
            }
        }
        assert_eq!(PackedRowsShape::of_row(usize::MAX).with_row(1), None);
    }
}
