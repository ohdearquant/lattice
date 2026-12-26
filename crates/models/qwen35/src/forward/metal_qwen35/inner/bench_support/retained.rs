//! Three isolated histories over one loaded model and its scratch buffers.
use super::super::prefix_cache::capture::Snapshot;
use super::*;
use lattice_compute::kv_cache::{CrossTurnSlotId, PrefixReuseMode};

struct History {
    kv: MetalKvCache,
    recurrent: MetalGdnState,
    prefix: MetalCrossTurnPrefixCache,
    hidden: Vec<f32>,
    hidden_at: Option<usize>,
}

impl History {
    fn empty(state: &MetalQwen35State) -> Self {
        let engine = &state.engine;
        let cfg = &engine.config;
        Self {
            kv: MetalKvCache::new(
                &engine.device,
                state.session.kv_cache.k_bufs.len(),
                cfg.full_kv_dim(),
                state.session.kv_cache.max_cache_len,
                state.use_kv_f16,
            ),
            recurrent: MetalGdnState::new(&engine.device, cfg, state.session.gdn_gpu_state.len()),
            prefix: MetalCrossTurnPrefixCache::default(),
            hidden: Vec::new(),
            hidden_at: None,
        }
    }

    fn exchange(&mut self, state: &mut MetalQwen35State) {
        std::mem::swap(&mut state.session.kv_cache, &mut self.kv);
        std::mem::swap(&mut state.session.gdn_gpu_state, &mut self.recurrent);
        std::mem::swap(&mut state.cross_turn_prefix_cache, &mut self.prefix);
        std::mem::swap(&mut state.session.last_pre_final_hidden, &mut self.hidden);
        std::mem::swap(&mut state.session.last_hidden_cursor, &mut self.hidden_at);
    }
}

fn history_bytes(state: &MetalQwen35State) -> (u64, u64) {
    let kv = &state.session.kv_cache;
    let reserved = kv
        .k_bufs
        .iter()
        .chain(&kv.v_bufs)
        .map(|b| b.length())
        .sum::<u64>();
    let recurrent = state
        .session
        .gdn_gpu_state
        .layers()
        .map(|l| l.conv_buffer().length() + l.s_matrix().length())
        .sum::<u64>();
    (reserved, recurrent)
}

/// Owns both the state and its spare histories. A history never moves to another engine.
pub struct ThreeHistories {
    state: MetalQwen35State,
    spare: [History; 2],
}

impl ThreeHistories {
    /// Check the expected live KV and recurrent bytes before reserving either spare.
    pub fn new(state: MetalQwen35State, kv: u64, recurrent: u64) -> Option<Self> {
        if history_bytes(&state) != (kv, recurrent)
            || state.session.position() != 0
            || state.prompt_checkpoint_stats().budget_bytes != 0
            || state.session.mtp_active
            || state.session.capture_final_hidden
            || state.lora.is_some()
            || state.engine.has_moe_layer
        {
            return None;
        }
        let spare = std::array::from_fn(|_| History::empty(&state));
        Some(Self { state, spare })
    }

    /// Activate one of the three physical histories until the visit ends.
    pub fn visit(&mut self, index: usize) -> Option<HistoryVisit<'_>> {
        let parked = if index == 0 {
            None
        } else {
            let history = self.spare.get_mut(index - 1)?;
            history.exchange(&mut self.state);
            Some(history)
        };
        Some(HistoryVisit {
            state: &mut self.state,
            parked,
        })
    }
}

/// Exclusive access to one conversation without exposing a replaceable model.
pub struct HistoryVisit<'a> {
    state: &'a mut MetalQwen35State,
    parked: Option<&'a mut History>,
}

impl Drop for HistoryVisit<'_> {
    fn drop(&mut self) {
        if let Some(other) = self.parked.take() {
            other.exchange(self.state);
        }
    }
}

impl HistoryVisit<'_> {
    /// Live KV and recurrent buffer lengths in bytes.
    pub fn layout(&self) -> (u64, u64) {
        history_bytes(self.state)
    }

    /// Return owned snapshot and token capacity only for the exact requested history.
    pub fn retained(
        &self,
        slot: CrossTurnSlotId,
        len: usize,
        checkpoints: &[usize],
    ) -> Option<u64> {
        let entry = self.state.cross_turn_prefix_cache.get(slot)?;
        if self.state.session.position() != len
            || entry.generic.represented_len != len
            || !entry
                .checkpoints
                .iter()
                .map(|cp| cp.len)
                .eq(checkpoints.iter().copied())
        {
            return None;
        }
        let (_, gdn) = self.layout();
        let ids = entry.generic.token_ids.capacity();
        if ids > self.state.max_context().saturating_mul(2) {
            return None;
        }
        let host_bytes = |snapshot: &crate::attention::gdn::GdnSnapshot| {
            snapshot
                .iter()
                .map(|(s, conv)| ((s.capacity() + conv.capacity()) * size_of::<f32>()) as u64)
                .sum::<u64>()
        };
        let cuts = entry.checkpoints.iter().map(|cp| match &cp.snapshot {
            Snapshot::Host(snapshot) => host_bytes(snapshot),
            Snapshot::Shared(packed) => packed.allocated_bytes(),
        });
        std::iter::once(host_bytes(&entry.gdn_snapshot))
            .chain(cuts)
            .try_fold((ids * size_of::<u32>()) as u64, |total, bytes| {
                (bytes == gdn).then_some(total + bytes)
            })
    }

    /// Query the production planner without mutating either the slot or the prompt.
    pub fn plan(
        &self,
        slot: CrossTurnSlotId,
        tokenizer: &BpeTokenizer,
        ids: &[u32],
    ) -> PrefixReuseMode {
        let meta = self.state.cross_turn_metadata(tokenizer);
        self.state.plan_cross_turn_reuse(slot, &meta, ids).mode
    }

    /// Discard this conversation before a full-prefill reference.
    pub fn clear(&mut self) {
        self.state.clear_cross_turn_prefix_cache();
        self.state.reset_state();
    }

    /// Execute one cache-aware turn and return the same output as a single history.
    ///
    /// # Errors
    /// Propagates preflight, prefill, and decoding errors from the model.
    pub fn generate(
        self,
        slot: CrossTurnSlotId,
        ids: Vec<u32>,
        tokenizer: &BpeTokenizer,
        config: &GenerateConfig,
        emit: impl FnMut(&str, u32) -> bool,
        cancelled: impl FnMut() -> bool,
    ) -> Result<CachedGenerateOutput, lattice_inference_core::InferenceError> {
        self.state
            .generate_streaming_with_prefix_cache_ids_with_trace(
                slot, ids, tokenizer, config, emit, cancelled,
            )
            .map(|(result, _)| result)
    }
}
