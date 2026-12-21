use super::*;

// ---------------------------------------------------------------------------
// Owned prompt checkpoints (ADR-118)
// ---------------------------------------------------------------------------

/// **Unstable**: counters and charged bytes of the prompt checkpoint store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptCheckpointStats {
    /// Checkpoints currently held.
    pub checkpoints: usize,
    /// Bytes charged to the held checkpoints: the K and V buffers' allocation
    /// lengths, the GDN state's element bytes and the stored token ids.
    pub charged_bytes: usize,
    /// The byte budget set by [`MetalQwen35State::set_prompt_checkpoint_budget`].
    pub budget_bytes: usize,
    /// Requests that restored a checkpoint.
    pub restores: u64,
    /// Requests that looked up a checkpoint while the budget was nonzero and
    /// found none.
    pub misses: u64,
}

/// **Unstable**: what the most recent restore copied and how long it took.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptCheckpointRestore {
    /// Prefix tokens restored; the request prefilled only the tokens after them.
    pub len: usize,
    /// Bytes copied back into the live KV buffers and GDN state.
    pub bytes: usize,
    /// Wall time of the copy, excluding the suffix prefill.
    pub elapsed: std::time::Duration,
}

/// One prefilled prefix and a private copy of everything needed to resume
/// from its last token.
pub(super) struct PromptCheckpoint {
    ids: Vec<u32>,
    /// Per full-attention layer, rows `[0, ids.len())` of the live K buffer.
    k: Vec<Buffer>,
    /// Per full-attention layer, rows `[0, ids.len())` of the live V buffer.
    v: Vec<Buffer>,
    gdn: crate::attention::gdn::GdnSnapshot,
    kv_f16: bool,
    charged_bytes: usize,
    last_use: u64,
}

/// The session's prompt checkpoints, bounded by a caller-set byte budget
/// (zero by default, which stores nothing).
///
/// A checkpoint owns its KV rows, so changes to the live buffers leave it
/// intact. Loading or unloading an adapter or switching the GDN prefill scan
/// clears the store.
#[derive(Default)]
pub(super) struct PromptCheckpointStore {
    entries: Vec<PromptCheckpoint>,
    budget_bytes: usize,
    charged_bytes: usize,
    clock: u64,
    restores: u64,
    misses: u64,
    last_restore: Option<PromptCheckpointRestore>,
}

impl std::fmt::Debug for PromptCheckpointStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PromptCheckpointStore")
            .field("checkpoints", &self.entries.len())
            .field("budget_bytes", &self.budget_bytes)
            .field("charged_bytes", &self.charged_bytes)
            .field("restores", &self.restores)
            .field("misses", &self.misses)
            .finish()
    }
}

impl PromptCheckpointStore {
    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.charged_bytes = 0;
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Evict least recently used checkpoints until at most `limit` bytes are charged.
    fn evict_to(&mut self, limit: usize) {
        while self.charged_bytes > limit {
            let Some(oldest) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_use)
                .map(|(i, _)| i)
            else {
                break;
            };
            let evicted = self.entries.swap_remove(oldest);
            self.charged_bytes -= evicted.charged_bytes;
        }
    }

    /// Index of the longest checkpoint whose ids are a strict prefix of `ids`.
    fn longest_strict_prefix(&self, ids: &[u32]) -> Option<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.ids.len() < ids.len() && ids.starts_with(&e.ids))
            .max_by_key(|(_, e)| e.ids.len())
            .map(|(i, _)| i)
    }
}

impl MetalQwen35State {
    /// **Unstable**: set the byte budget of the prompt checkpoint store (ADR-118).
    ///
    /// Zero, the default, stores nothing and disables lookup. Lowering the
    /// budget evicts the least recently used checkpoints until the store fits.
    pub fn set_prompt_checkpoint_budget(&mut self, bytes: usize) {
        let store = &mut self.cross_turn_prefix_cache.prompt_checkpoints;
        store.budget_bytes = bytes;
        store.evict_to(bytes);
    }

    /// **Unstable**: the store's counters and charged bytes.
    pub fn prompt_checkpoint_stats(&self) -> PromptCheckpointStats {
        let store = &self.cross_turn_prefix_cache.prompt_checkpoints;
        PromptCheckpointStats {
            checkpoints: store.entries.len(),
            charged_bytes: store.charged_bytes,
            budget_bytes: store.budget_bytes,
            restores: store.restores,
            misses: store.misses,
        }
    }

    /// **Unstable**: what the most recent restore copied and how long it took.
    pub fn last_prompt_checkpoint_restore(&self) -> Option<PromptCheckpointRestore> {
        self.cross_turn_prefix_cache.prompt_checkpoints.last_restore
    }

    /// **Unstable**: drop every stored prompt checkpoint. The budget and counters stay.
    pub fn clear_prompt_checkpoints(&mut self) {
        self.cross_turn_prefix_cache.prompt_checkpoints.clear();
    }

    /// **Unstable**: prefill `prompt_ids` from an empty session and store the
    /// result as a prompt checkpoint (ADR-118).
    ///
    /// A later `generate` or `generate_streaming` request whose ids start with
    /// these ids and continue past them restores the checkpoint and prefills
    /// only the rest. Requests that draft with the MTP head do not look up
    /// checkpoints.
    ///
    /// A zero budget returns `Ok(false)`. A duplicate only updates recency
    /// and returns `Ok(true)`. Neither changes the live state.
    /// With a nonzero budget, a new prefix stays live after prefill. If it
    /// exceeds the budget, the call returns `Ok(false)`. Otherwise insertion
    /// evicts the least recently used checkpoints as needed.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for empty ids or ids containing an image, video or
    /// vision-boundary token id, and any error the prefill returns. No
    /// checkpoint is stored on error.
    pub fn store_prompt_checkpoint(
        &mut self,
        prompt_ids: &[u32],
    ) -> Result<bool, lattice_inference_core::InferenceError> {
        use lattice_inference_core::InferenceError;

        if prompt_ids.is_empty() {
            return Err(InferenceError::InvalidInput(
                "store_prompt_checkpoint: prompt_ids is empty".into(),
            ));
        }
        let cfg = &self.engine.config;
        for vision_id in [
            cfg.image_token_id,
            cfg.video_token_id,
            cfg.vision_start_token_id,
            cfg.vision_end_token_id,
        ]
        .into_iter()
        .flatten()
        {
            if prompt_ids.contains(&vision_id) {
                return Err(InferenceError::InvalidInput(format!(
                    "store_prompt_checkpoint: prompt_ids contain vision token id {vision_id}; \
                     a checkpoint holds text-only prefixes"
                )));
            }
        }
        let budget = self.cross_turn_prefix_cache.prompt_checkpoints.budget_bytes;
        if budget == 0 {
            return Ok(false);
        }
        let store = &mut self.cross_turn_prefix_cache.prompt_checkpoints;
        if let Some(existing) = store.entries.iter().position(|e| e.ids == prompt_ids) {
            let now = store.tick();
            store.entries[existing].last_use = now;
            return Ok(true);
        }

        self.reset_state();
        self.try_forward_prefill(prompt_ids)?;
        let Some(mut checkpoint) = self.capture_prompt_checkpoint(prompt_ids)? else {
            return Ok(false);
        };
        if checkpoint.charged_bytes > budget {
            return Ok(false);
        }
        let store = &mut self.cross_turn_prefix_cache.prompt_checkpoints;
        store.evict_to(budget - checkpoint.charged_bytes);
        checkpoint.last_use = store.tick();
        store.charged_bytes += checkpoint.charged_bytes;
        store.entries.push(checkpoint);
        Ok(true)
    }

    /// Copy the live KV rows `[0, prompt_ids.len())` and the GDN state.
    /// A prefix whose payload cannot fit stays live without allocating a copy.
    pub(super) fn capture_prompt_checkpoint(
        &self,
        prompt_ids: &[u32],
    ) -> Result<Option<PromptCheckpoint>, lattice_inference_core::InferenceError> {
        use lattice_inference_core::InferenceError;

        let len = prompt_ids.len();
        let kv = &self.session.kv_cache;
        if kv.seq_len != len {
            return Err(InferenceError::PrefixCache(format!(
                "store_prompt_checkpoint: kv seq_len {} != prefix length {len}",
                kv.seq_len
            )));
        }
        let elem = if self.use_kv_f16 { 2 } else { 4 };
        let row_bytes = len * kv.kv_dim * elem;
        // Compare the payload to the entire budget since older entries can be evicted.
        // The caller still checks actual allocation lengths before any eviction.
        let budget = self.cross_turn_prefix_cache.prompt_checkpoints.budget_bytes;
        let id_bytes = std::mem::size_of_val(prompt_ids);
        let kv_bytes = std::iter::repeat_n(row_bytes, kv.k_bufs.len() + kv.v_bufs.len());
        let gdn_bytes = self.session.gdn_gpu_state.layers().flat_map(|layer| {
            [
                layer.s_matrix().length() as usize,
                layer.conv_buffer().length() as usize,
            ]
        });
        if std::iter::once(id_bytes)
            .chain(kv_bytes)
            .chain(gdn_bytes)
            .try_fold(budget, usize::checked_sub)
            .is_none()
        {
            return Ok(None);
        }
        let copy = |live: &Buffer, label: &str| -> Buffer {
            let owned = self
                .engine
                .device
                .new_buffer(row_bytes as u64, MTLResourceOptions::StorageModeShared);
            owned.set_label(label);
            // SAFETY: both buffers are StorageModeShared, the prefill that wrote
            // `live` has completed (its logits were read back), `live` holds
            // `max_cache_len * kv_dim` elements with `len <= max_cache_len`, and
            // `owned` was allocated with exactly `row_bytes`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    live.contents() as *const u8,
                    owned.contents() as *mut u8,
                    row_bytes,
                );
            }
            owned
        };
        let k: Vec<Buffer> = kv
            .k_bufs
            .iter()
            .enumerate()
            .map(|(i, b)| copy(b, &format!("prompt_checkpoint_k_{i}")))
            .collect();
        let v: Vec<Buffer> = kv
            .v_bufs
            .iter()
            .enumerate()
            .map(|(i, b)| copy(b, &format!("prompt_checkpoint_v_{i}")))
            .collect();
        let gdn = self.snapshot_gdn_states_checked()?;
        let buffer_bytes: usize = k.iter().chain(v.iter()).map(|b| b.length() as usize).sum();
        let charged_bytes = buffer_bytes + gdn_snapshot_bytes(&gdn) + id_bytes;
        Ok(Some(PromptCheckpoint {
            ids: prompt_ids.to_vec(),
            k,
            v,
            gdn,
            kv_f16: self.use_kv_f16,
            charged_bytes,
            last_use: 0,
        }))
    }

    /// Restore the longest stored checkpoint that is a strict prefix of
    /// `prompt_ids` into a freshly reset session, and return its length; 0
    /// when the budget is zero or nothing matches. The caller prefills
    /// `prompt_ids[len..]` from position `len`.
    ///
    /// # Errors
    ///
    /// `UnsupportedModel` before lookup for a multi-token MoE prompt without LoRA.
    /// `PrefixCache` when the matching checkpoint was copied from a KV cache
    /// of another element type or layer count, or its GDN state does not fit
    /// this session. The checkpoint stays stored.
    pub(crate) fn restore_prompt_checkpoint(
        &mut self,
        prompt_ids: &[u32],
    ) -> Result<usize, lattice_inference_core::InferenceError> {
        use lattice_inference_core::InferenceError;

        if self.cross_turn_prefix_cache.prompt_checkpoints.budget_bytes == 0 {
            return Ok(0);
        }
        // A one-token suffix would bypass the full prompt's batched MoE check.
        self.check_prefill_moe_batched_unsupported("try_forward_prefill", prompt_ids.len())?;
        let store = &mut self.cross_turn_prefix_cache.prompt_checkpoints;
        let Some(index) = store.longest_strict_prefix(prompt_ids) else {
            store.misses += 1;
            return Ok(0);
        };
        let mut checkpoint = store.entries.swap_remove(index);
        let result = self.copy_prompt_checkpoint_into_live(&checkpoint);
        let store = &mut self.cross_turn_prefix_cache.prompt_checkpoints;
        match result {
            Ok(restore) => {
                checkpoint.last_use = store.tick();
                store.restores += 1;
                store.last_restore = Some(restore);
                store.entries.push(checkpoint);
                Ok(restore.len)
            }
            Err(e) => {
                store.entries.push(checkpoint);
                Err(InferenceError::PrefixCache(format!(
                    "restore_prompt_checkpoint: {e}"
                )))
            }
        }
    }

    fn copy_prompt_checkpoint_into_live(
        &mut self,
        checkpoint: &PromptCheckpoint,
    ) -> Result<PromptCheckpointRestore, lattice_inference_core::InferenceError> {
        use lattice_inference_core::InferenceError;

        let started = std::time::Instant::now();
        let len = checkpoint.ids.len();
        let kv = &self.session.kv_cache;
        if checkpoint.kv_f16 != self.use_kv_f16 {
            return Err(InferenceError::PrefixCache(format!(
                "checkpoint KV element type is {}, the live cache's is {}",
                if checkpoint.kv_f16 { "f16" } else { "f32" },
                if self.use_kv_f16 { "f16" } else { "f32" }
            )));
        }
        if checkpoint.k.len() != kv.k_bufs.len() || checkpoint.v.len() != kv.v_bufs.len() {
            return Err(InferenceError::PrefixCache(format!(
                "checkpoint holds {} full-attention layers, the live cache {}",
                checkpoint.k.len(),
                kv.k_bufs.len()
            )));
        }
        if len > kv.max_cache_len {
            return Err(InferenceError::PrefixCache(format!(
                "checkpoint length {len} exceeds max_cache_len {}",
                kv.max_cache_len
            )));
        }
        let elem = if self.use_kv_f16 { 2 } else { 4 };
        let row_bytes = len * kv.kv_dim * elem;
        self.validate_gdn_restore_snapshot(&checkpoint.gdn)?;
        let mut bytes = 0usize;
        let kv = &self.session.kv_cache;
        for (owned, live) in checkpoint
            .k
            .iter()
            .zip(&kv.k_bufs)
            .chain(checkpoint.v.iter().zip(&kv.v_bufs))
        {
            if owned.length() as usize != row_bytes {
                return Err(InferenceError::PrefixCache(format!(
                    "checkpoint buffer holds {} bytes, expected {row_bytes}",
                    owned.length()
                )));
            }
            // SAFETY: both buffers are StorageModeShared, no command buffer is in
            // flight (the session was just reset and nothing has been encoded),
            // `owned` holds exactly `row_bytes` (checked above), and `live` holds
            // `max_cache_len * kv_dim` elements with `len <= max_cache_len`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    owned.contents() as *const u8,
                    live.contents() as *mut u8,
                    row_bytes,
                );
            }
            bytes += row_bytes;
        }
        self.restore_gdn_states_validated(&checkpoint.gdn);
        bytes += gdn_snapshot_bytes(&checkpoint.gdn);
        self.session.set_position(len);
        Ok(PromptCheckpointRestore {
            len,
            bytes,
            elapsed: started.elapsed(),
        })
    }
}

fn gdn_snapshot_bytes(snapshot: &crate::attention::gdn::GdnSnapshot) -> usize {
    snapshot
        .iter()
        .map(|(s, conv)| {
            std::mem::size_of_val(s.as_slice()) + std::mem::size_of_val(conv.as_slice())
        })
        .sum()
}
