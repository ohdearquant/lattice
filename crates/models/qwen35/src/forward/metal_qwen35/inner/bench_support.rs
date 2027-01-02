use super::*;

#[cfg(feature = "serving-support")]
mod retained;
#[cfg(feature = "serving-support")]
pub use retained::{HistoryVisit, ThreeHistories};

/// Enable counters and check which attention pipeline a 60-row follow-up selects.
pub fn enable_path_proof(state: &mut MetalQwen35State) -> bool {
    let matrix = state.prefill_attention_matrix(60, 10_060).is_some();
    assert_eq!(
        matrix, state.engine.prefill_matrix,
        "requested matrix path unavailable"
    );
    for (base, rows) in [
        (9996, 4),
        (10000, 16),
        (10000, 64),
        (10000, 256),
        (9986, 26),
        (9986, 74),
        (9986, 266),
    ] {
        let end = base + rows;
        for (n, keys) in [(rows - 4, end - 4), (4, end)] {
            if n != 0 {
                assert_eq!(
                    state.prefill_attention_matrix(n, keys).is_some(),
                    matrix,
                    "attention at {n}/{keys}"
                );
            }
        }
    }
    state.path_proof_enabled = true;
    matrix
}

#[derive(Clone, Copy, Debug)]
pub enum LmHeadBenchRoute {
    Full,
    BlockArgmax,
    BlockTopK { local_k: u32 },
}

#[derive(Clone, Copy, Debug)]
pub struct LmHeadBenchOutput {
    pub marker: u32,
}

pub struct LmHeadBenchFixture {
    pub(super) state: MetalQwen35State,
}

impl LmHeadBenchFixture {
    pub fn new(state: MetalQwen35State) -> Self {
        Self { state }
    }

    /// Runs one real forward step so `session.activations.hidden`
    /// holds a live hidden state before timing starts — `run_once`
    /// then measures only the head dispatch, not
    /// embedding/attention/MLP.
    pub fn prepare_hidden_for_bench(&mut self, token_id: u32, position: usize) {
        let _ = self.state.forward_step(token_id, position);
    }

    /// Dispatches the real head route once and reads back a minimal
    /// marker to force GPU completion — mirrors what
    /// `LATTICE_DECODE_PROFILE`'s head timing observes in
    /// production. Panics after resetting the session if Metal fails.
    pub fn run_once(&mut self, route: LmHeadBenchRoute) -> LmHeadBenchOutput {
        let (gpu_route, topk) = match route {
            LmHeadBenchRoute::Full => (GpuTopkRoute::CpuFallback, 0usize),
            LmHeadBenchRoute::BlockArgmax => (GpuTopkRoute::BlockArgmax, 1usize),
            LmHeadBenchRoute::BlockTopK { local_k } => {
                (GpuTopkRoute::BlockTopK { local_k }, local_k as usize)
            }
        };
        self.state.session.compact_route = gpu_route;
        self.state.session.compact_topk = topk;

        let cfg = self.state.engine.config.clone();
        let mut prof = StepProfile::default();
        // Raw pointer breaks the borrow chain, matching the
        // production fused-command-buffer path above: `cmd` is
        // ref-counted by Metal and outlives the `engine.queue`
        // borrow, and `encode_final_head` needs `&mut self` for
        // session state but never touches `engine.queue`.
        let cmd = unsafe {
            &*(self.state.engine.queue.new_command_buffer() as *const metal::CommandBufferRef)
        };
        let enc = cmd.new_compute_command_encoder();
        let which = self
            .state
            .encode_final_head(enc, &cfg, false, &mut prof, false);
        enc.end_encoding();
        if let Err(error) = self.state.session.commands.submit(cmd, "bench.head") {
            self.state.reset_state();
            panic!("{error}");
        }

        let marker = match which {
            Some(slot) => {
                // SAFETY: command buffer completed above via
                // `wait_until_completed`; `topk` candidates were
                // written into the ping-pong scratch buffer this
                // dispatch just selected via `slot`.
                let candidates = unsafe { self.state.read_topk_candidates(slot, topk) };
                candidates.first().map(|c| c.token_id).unwrap_or(0)
            }
            None => {
                // SAFETY: command buffer completed above via
                // `wait_until_completed`; `logits[0]` was written by
                // the full-route GEMV this dispatch just issued.
                let logit = unsafe { read_buffer(&self.state.session.activations.logits, 1) }[0];
                logit.to_bits()
            }
        };
        LmHeadBenchOutput { marker }
    }
}

/// Per-chunk GDN/non-GDN wall-clock dispatch time, in milliseconds, for the
/// #175 harness (`bin/bench_gdn_prefill_ab.rs`). `gdn_ms` covers only the
/// isolated recurrence dispatch (chunked C32 family or serial
/// conv1d+recurrence); `non_gdn_ms` covers everything else in the same
/// `max_prefill`-sized chunk (embedding excluded — see
/// [`forward_prefill_gdn_isolated_chunk`]'s doc comment).
#[derive(Clone, Copy, Debug, Default)]
pub struct GdnIsolatedChunkTiming {
    pub gdn_ms: f64,
    pub non_gdn_ms: f64,
    pub num_gdn_layers: usize,
}

impl GdnIsolatedChunkTiming {
    pub fn total_ms(&self) -> f64 {
        self.gdn_ms + self.non_gdn_ms
    }

    pub fn accumulate(&mut self, other: &GdnIsolatedChunkTiming) {
        self.gdn_ms += other.gdn_ms;
        self.non_gdn_ms += other.non_gdn_ms;
        self.num_gdn_layers += other.num_gdn_layers;
    }
}

/// #175 harness entry point. Runs ONE `max_prefill`-sized prefill chunk
/// (`token_ids.len() <= max_prefill(state)`) with GDN recurrence dispatch
/// isolated into its own command buffer(s) (see
/// `MetalQwen35State::forward_prefill_chunk_gdn_isolated`'s doc comment for
/// exactly what changed vs the production dispatch path — nothing GDN-kernel
/// -related). Returns wall-clock GDN vs non-GDN dispatch time for this chunk.
///
/// For prompts longer than `max_prefill`, the caller must drive the chunking
/// loop itself (mirrors `forward_prefill_impl`'s production chunking):
///
/// ```ignore
/// state.set_gdn_chunked(chunked);
/// state.reset_state();
/// let mut total = GdnIsolatedChunkTiming::default();
/// let mp = max_prefill(&state);
/// let mut start = 0usize;
/// for chunk in token_ids.chunks(mp) {
///     let timing = forward_prefill_gdn_isolated_chunk(&mut state, chunk, start)?;
///     total.accumulate(&timing);
///     start += chunk.len();
/// }
/// ```
///
/// # Errors
///
/// Returns [`lattice_inference_core::InferenceError::InvalidInput`] before cache
/// invalidation or GPU dispatch when `start_pos` is not the live cursor,
/// a token is out of range, the chunk is empty or too large, or its range
/// exceeds session capacity.
pub fn forward_prefill_gdn_isolated_chunk(
    state: &mut MetalQwen35State,
    token_ids: &[u32],
    start_pos: usize,
) -> Result<GdnIsolatedChunkTiming, lattice_inference_core::InferenceError> {
    preflight_bench_prefill(
        state,
        "bench_support::forward_prefill_gdn_isolated_chunk",
        token_ids,
        start_pos,
    )?;
    Ok(state
        .forward_prefill_chunk_gdn_isolated(token_ids, start_pos, &[])?
        .0)
}

/// One (GDN layer, value head) target for a [`GdnLayerCapture`] read —
/// gdn175 S1b real-activation revalidation of the chunkwise WY/DPLR oracle
/// (`gdn_chunk_ref.rs`) against a real Qwen3.5-0.8B prefill. `linear_idx` is
/// the 0-based index among GDN ("linear_attention") layers ONLY — the same
/// counter `forward_prefill_chunk_gdn_isolated` increments once per GDN
/// layer it processes, NOT the absolute index into `layer_types`.
#[derive(Clone, Copy, Debug)]
pub struct GdnCaptureRequest {
    pub linear_idx: usize,
    pub value_head: usize,
}

/// Captured per-token chunkwise-scan inputs for one (GDN layer, value
/// head), de-chunked to `[length, dim]` token order (see
/// `MetalQwen35State::capture_gdn_chunk_scratch`'s doc comment for the
/// read-site safety argument and the de-chunking layout proof). `log_alpha`
/// is RAW (per-token, natural-log, NOT cumulative) — the S1b oracle feed
/// transform `alpha[t] = exp(log_alpha[t])` is the caller's job, never
/// `gamma`/cumulative log-alpha (see gdn175 S1b spec: feeding either would
/// double-apply the decay the oracle's own `chunkwise_gdn` recomputes
/// internally).
#[derive(Clone, Debug)]
pub struct GdnLayerCapture {
    pub linear_idx: usize,
    pub value_head: usize,
    pub length: usize,
    pub dk: usize,
    pub dv: usize,
    pub q: Vec<f32>,         // [length, dk]
    pub k: Vec<f32>,         // [length, dk]
    pub v: Vec<f32>,         // [length, dv]
    pub beta: Vec<f32>,      // [length]
    pub log_alpha: Vec<f32>, // [length], raw natural-log per-token decay
}

/// S1b variant of [`forward_prefill_gdn_isolated_chunk`]: identical
/// dispatch, plus a read-only capture of real per-token GDN-layer
/// recurrence inputs for each requested (layer, head) target. Capture
/// cannot perturb the measured/production dispatch — see
/// `MetalQwen35State::capture_gdn_chunk_scratch`'s doc comment.
///
/// # Errors
///
/// Returns the same pre-dispatch input errors as
/// [`forward_prefill_gdn_isolated_chunk`].
pub fn forward_prefill_gdn_isolated_chunk_capture(
    state: &mut MetalQwen35State,
    token_ids: &[u32],
    start_pos: usize,
    capture: &[GdnCaptureRequest],
) -> Result<(GdnIsolatedChunkTiming, Vec<GdnLayerCapture>), lattice_inference_core::InferenceError>
{
    preflight_bench_prefill(
        state,
        "bench_support::forward_prefill_gdn_isolated_chunk_capture",
        token_ids,
        start_pos,
    )?;
    state.forward_prefill_chunk_gdn_isolated(token_ids, start_pos, capture)
}

/// The model's vocab size, exposed so harness bins can validate token ids
/// before entering a measured region. Each forward helper also validates
/// token ids in its preflight because the embedding copy is an unsafe read
/// indexed by token id.
pub fn vocab_size(state: &MetalQwen35State) -> usize {
    state.engine.config.vocab_size
}

/// First out-of-vocab token id, if any: `Some((index, id))` where
/// `id as usize >= vocab`. Pure scan, factored out for testability.
pub fn first_out_of_vocab(token_ids: &[u32], vocab: usize) -> Option<(usize, u32)> {
    token_ids
        .iter()
        .enumerate()
        .find(|&(_, &id)| id as usize >= vocab)
        .map(|(i, &id)| (i, id))
}

fn preflight_bench_prefill(
    state: &mut MetalQwen35State,
    entry_point: &str,
    token_ids: &[u32],
    start_pos: usize,
) -> Result<(), lattice_inference_core::InferenceError> {
    if token_ids.is_empty() {
        return Err(lattice_inference_core::InferenceError::InvalidInput(
            format!("{entry_point}: token_ids must not be empty"),
        ));
    }
    if token_ids.len() > state.session.max_prefill {
        return Err(lattice_inference_core::InferenceError::InvalidInput(
            format!(
                "{entry_point}: chunk length {} exceeds max_prefill {}",
                token_ids.len(),
                state.session.max_prefill
            ),
        ));
    }
    state.check_forward_token_ids(entry_point, token_ids)?;
    state.check_forward_range_capacity(start_pos, token_ids.len(), false)?;
    state.check_live_cursor(entry_point, start_pos)?;
    state.cross_turn_prefix_cache.clear();
    Ok(())
}

/// True iff this state's config supports the chunked GDN prefill path.
/// Harness bins must hard-fail when this is false rather than proceed: a
/// state with `set_gdn_chunked(true)` but no support would otherwise run
/// the serial recurrence while the harness labels the arm "chunked".
pub fn gdn_chunked_prefill_supported(state: &MetalQwen35State) -> bool {
    MetalQwen35State::supports_gdn_chunked_prefill(&state.engine.config)
}

/// The session's `max_prefill` (single-command-buffer chunk cap; 512 for all
/// current configs, `max_cache_len.min(512)`) — the caller-side chunking loop
/// for [`forward_prefill_gdn_isolated_chunk`] must split prompts on this
/// boundary exactly as the production `forward_prefill_impl` does.
pub fn max_prefill(state: &MetalQwen35State) -> usize {
    state.session.max_prefill
}

/// Production-path calibration entry point for the #175 harness. Runs ONE
/// `max_prefill`-sized prefill chunk through the real, unmodified
/// [`MetalQwen35State::forward_prefill_batched_chunk`] dispatch — single
/// command buffer, no per-layer command-buffer splits — the same path
/// `forward_prefill_impl` uses in production. This exists so the isolated
/// harness's per-layer-split measurement can be anchored against an
/// unmodified-dispatch total, rather than against a stale prior number: the
/// isolated method's own command-buffer splits add CPU<->GPU sync overhead
/// that a total-vs-total comparison must not include.
///
/// `all_positions=true` (writes full-attention K/V rows and advances GDN
/// state for every token in `token_ids`, matching
/// `forward_prefill_chunk_gdn_isolated`'s contract) and `emit_logits=false`
/// (skips the terminal RMSNorm/lm_head/top-k tail, again matching the
/// isolated path, so the two measurements cover comparable work — see
/// `forward_prefill_chunk_gdn_isolated`'s doc comment for why omitting the
/// tail does not bias a serial-vs-chunked ratio).
///
/// Returns nothing: unlike the isolated path, production dispatch is a
/// single command buffer per chunk (one commit + `wait_until_completed`
/// already inside `forward_prefill_batched_chunk`), so the caller times the
/// call from outside with a plain CPU `Instant` — no internal
/// instrumentation is needed or added.
///
/// # Errors
///
/// Returns the same pre-dispatch input errors as
/// [`forward_prefill_gdn_isolated_chunk`].
pub fn forward_prefill_production_chunk(
    state: &mut MetalQwen35State,
    token_ids: &[u32],
    start_pos: usize,
) -> Result<(), lattice_inference_core::InferenceError> {
    preflight_bench_prefill(
        state,
        "bench_support::forward_prefill_production_chunk",
        token_ids,
        start_pos,
    )?;
    let _ = state.forward_prefill_batched_chunk(token_ids, start_pos, true, false, false)?;
    Ok(())
}

/// Issue #1336 harness support (`bin/bench_vision_prefill_ab.rs`): a
/// checkpoint-shaped multimodal-prefill fixture sized to a
/// caller-chosen visual-row count, generalizing the
/// `#[cfg(test)]`-only `vision_gate_fixture` (fixed at 4 rows,
/// adequate for a correctness gate but too short for the
/// terminal-head-skip saving to be a measurable fraction of total
/// prefill time). `t=1`, a square merged grid with
/// `side_merged = ceil(sqrt(num_visual_rows_target))`, so the actual
/// row count returned may exceed the target slightly (rounded up to
/// the next square); the harness reports the actual count.
///
/// Per-lane-varying (not per-row-constant) synthetic content, same
/// reasoning as `vision_gate_fixture`: a constant vector is
/// invariant under Qwen3.5's RMSNorm one layer in. Real pixel
/// content is not required here — the emit_head optimization gates
/// the decoder's terminal RMSNorm + lm_head dispatch only, which is
/// insensitive to what values the injected embedding carries, only
/// to its shape (see this bin's module doc for the corollary: this
/// harness does not include ViT/merger cost).
pub fn vision_prefill_fixture(
    cfg: &Qwen35Config,
    num_visual_rows_target: usize,
    seed: f32,
) -> Result<crate::vision::multimodal::Qwen35VisionRequest, String> {
    let vision_cfg = cfg
        .vision_config
        .as_ref()
        .ok_or_else(|| "checkpoint carries no vision_config".to_string())?;
    let image_token_id = cfg
        .image_token_id
        .ok_or_else(|| "checkpoint carries no image_token_id".to_string())?;
    let merge = vision_cfg.spatial_merge_size;
    if merge == 0 {
        return Err("checkpoint vision_config.spatial_merge_size is 0".to_string());
    }
    let rows_target = num_visual_rows_target.max(1);
    let side_merged = (rows_target as f64).sqrt().ceil() as usize;
    let side_merged = side_merged.max(1);
    let grid = crate::vision::qwen35_vit::GridThw {
        t: 1,
        h: side_merged * merge,
        w: side_merged * merge,
    };
    let num_rows = (grid.t * grid.h * grid.w) / (merge * merge);

    let mut input_ids = vec![10u32, 11];
    input_ids.extend(std::iter::repeat_n(image_token_id, num_rows));
    input_ids.push(12);

    let mut post_merger_rows = vec![0.0f32; num_rows * cfg.hidden_size];
    for (i, v) in post_merger_rows.iter_mut().enumerate() {
        *v = seed + 0.01 * ((i % 97) as f32 - 48.0);
    }

    Ok(crate::vision::multimodal::Qwen35VisionRequest {
        input_ids,
        image_grids: vec![grid],
        post_merger_rows,
        image_token_id,
        spatial_merge_size: merge,
        decoder_hidden_size: cfg.hidden_size,
    })
}

/// Issue #1336 harness support: runs one multimodal prefill over
/// `request`, selecting `emit_head` per position exactly the way
/// `generate_multimodal_vision_impl` does in production
/// (`pos == last_prefill_pos`) when `always_emit_head=false`, or
/// forcing it `true` at every position (the pre-#1336 baseline
/// shape) when `always_emit_head=true`. Both arms call the same
/// `forward_step_mrope`/`forward_step_injected_mrope` functions the
/// production path calls — same code, same binary, differing only
/// in this flag — mirroring
/// `generate_multimodal_vision_emit_head_skip_matches_always_emit_reference`'s
/// `run_prefill` closure.
///
/// Returns the final logits. Like [`forward_prefill_production_chunk`], every
/// `forward_step_mrope`/`forward_step_injected_mrope` call already
/// waits for its own command buffer before returning, so the caller
/// times the call from outside with a plain CPU `Instant` — no
/// internal instrumentation is needed or added. `state` must already
/// be freshly reset (`state.reset_state()`) by the caller.
pub fn run_multimodal_prefill(
    state: &mut MetalQwen35State,
    request: &crate::vision::multimodal::Qwen35VisionRequest,
    cfg: &Qwen35Config,
    always_emit_head: bool,
) -> Result<Vec<f32>, String> {
    let prompt_len = request.input_ids.len();
    state
        .check_forward_range_capacity(0, prompt_len, false)
        .map_err(|e| e.to_string())?;
    let (_positions, tables) = request
        .build_mrope_tables(cfg)
        .map_err(|e| format!("build_mrope_tables: {e}"))?;
    let mut visual_row = 0usize;
    let mut last_logits = Vec::new();
    for (pos, &token_id) in request.input_ids.iter().enumerate() {
        let cos_sin = Some((tables.cos[pos].as_slice(), tables.sin[pos].as_slice()));
        let emit_head = always_emit_head || pos + 1 == prompt_len;
        if token_id == request.image_token_id {
            let row_start = visual_row * request.decoder_hidden_size;
            let row_end = row_start + request.decoder_hidden_size;
            let row = &request.post_merger_rows[row_start..row_end];
            visual_row += 1;
            last_logits = state
                .forward_step_injected_mrope(
                    row,
                    pos,
                    cos_sin,
                    emit_head,
                    crate::forward::signpost::Scope::NotDecode,
                )
                .map_err(|e| e.to_string())?;
        } else {
            last_logits = state
                .forward_step_mrope(
                    token_id,
                    pos,
                    cos_sin,
                    emit_head,
                    crate::forward::signpost::Scope::NotDecode,
                )
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(last_logits)
}

/// One partition size's result from [`decode_attention_partition_sweep`].
#[derive(Clone, Debug)]
pub struct DecodeAttnPartitionResult {
    pub partition_tokens: u32,
    pub num_partitions: u32,
    /// GPU span of each timed command buffer (partial and reduce for every
    /// layer), in milliseconds, one entry per round.
    pub gpu_ms: Vec<f64>,
    /// Largest absolute difference between layer 0's attention output and an
    /// f64 CPU reference over the same inputs.
    pub max_abs_diff_vs_cpu: f64,
    /// Largest absolute difference between layer 0's attention output and the
    /// output of the first partition size in the list.
    pub max_abs_diff_vs_first: f32,
}

fn sweep_xorshift(state: &mut u32) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    (x as f32 / u32::MAX as f32) - 0.5
}

/// Times the partitioned decode-attention kernels at several partition sizes
/// on synthetic inputs shaped by `cfg`'s full-attention layers.
///
/// The pipelines come from the production builder for `cfg`, and the partial
/// kernel is selected by the same rule as `dispatch_decode_attention`; the
/// buffer bindings match that function's partitioned branch, with the
/// partition size passed as the kernel's runtime argument. Each timed command
/// buffer encodes partial and reduce for every full-attention layer of `cfg`,
/// each layer with its own K/V buffers, so one sample covers the decode
/// attention of a whole step rather than one layer re-reading a warm cache.
/// No model weights are needed. Rounds visit the partition sizes in a rotated
/// order so a drift in machine state does not land on one size.
///
/// # Errors
///
/// Returns an error for an unsupported shape, an empty or zero partition list,
/// a cache that fits the direct kernel, zero rounds, a config without
/// full-attention layers, a missing Metal device, a pipeline that fails to
/// build, or unavailable GPU timestamps.
pub fn decode_attention_partition_sweep(
    cfg: &Qwen35Config,
    cache_len: u32,
    kv_f16: bool,
    partitions: &[u32],
    rounds: usize,
) -> Result<Vec<DecodeAttnPartitionResult>, String> {
    objc::rc::autoreleasepool(|| {
        decode_attention_partition_sweep_dispatch(cfg, cache_len, kv_f16, partitions, rounds)
    })
}

fn decode_attention_partition_sweep_dispatch(
    cfg: &Qwen35Config,
    cache_len: u32,
    kv_f16: bool,
    partitions: &[u32],
    rounds: usize,
) -> Result<Vec<DecodeAttnPartitionResult>, String> {
    let to_u32 = |value: usize, name: &str| {
        u32::try_from(value).map_err(|_| format!("{name} {value} does not fit u32"))
    };
    let head_dim = to_u32(cfg.head_dim, "head_dim")?;
    let num_q_heads = to_u32(cfg.num_attention_heads, "num_attention_heads")?;
    let num_kv_heads = to_u32(cfg.num_key_value_heads, "num_key_value_heads")?;
    let layers = cfg.num_full_attention_layers();
    let q_dim = num_q_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "q_dim overflow".to_string())?;
    let kv_dim = num_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "kv_dim overflow".to_string())?;
    validate_flash_decode_shape(
        head_dim as usize,
        num_q_heads as usize,
        num_kv_heads as usize,
        q_dim as usize,
        kv_dim as usize,
    )?;
    if partitions.is_empty() || partitions.contains(&0) {
        return Err("partition sizes must be a non-empty list of positive values".into());
    }
    if (cache_len as usize) <= METAL_FLASH_DIRECT_MAX_TOKENS {
        return Err(format!(
            "cache_len {cache_len} fits the direct kernel (<= {METAL_FLASH_DIRECT_MAX_TOKENS}); \
             the partitioned path is not used there"
        ));
    }
    if rounds == 0 {
        return Err("rounds must be positive".into());
    }
    if layers == 0 {
        return Err("config has no full-attention layers".into());
    }

    let device = metal::Device::system_default().ok_or_else(|| "no Metal device".to_string())?;
    let queue = lattice_metal_runtime::command_queue(&device).map_err(|error| error.to_string())?;
    let pipelines = build_pipelines(&device, cfg)?;
    let partial = super::dispatch::select_decode_partial(
        kv_f16,
        num_q_heads,
        num_kv_heads,
        &pipelines.decode_attn_partial,
        &pipelines.decode_attn_partial_gqa4,
        &pipelines.decode_attn_partial_f16,
        &pipelines.decode_attn_partial_f16_gqa4,
    );
    let reduce = &pipelines.decode_attn_reduce;

    let shared = metal::MTLResourceOptions::StorageModeShared;
    let elem_bytes: u64 = if kv_f16 { 2 } else { 4 };
    let kv_elems = cache_len as usize * kv_dim as usize;
    let min_partition = partitions.iter().copied().min().unwrap_or(1);
    let max_partitions = cache_len.div_ceil(min_partition);
    let q_buf = device.new_buffer(u64::from(q_dim) * 4, shared);
    let out_buf = device.new_buffer(u64::from(q_dim) * 4, shared);
    let partials_buf = device.new_buffer(
        u64::from(max_partitions) * u64::from(num_q_heads) * u64::from(head_dim + 2) * 4,
        shared,
    );

    let mut rng: u32 = 0x9E37_79B9;
    let q_host: Vec<f32> = (0..q_dim).map(|_| sweep_xorshift(&mut rng)).collect();
    // SAFETY: q_buf is a fresh StorageModeShared buffer of q_dim f32 values and
    // no command buffer has been submitted yet.
    unsafe { write_buffer(&q_buf, &q_host) };
    let mut kv_bufs = Vec::with_capacity(layers);
    let mut layer0_host: Option<(Vec<f32>, Vec<f32>)> = None;
    for layer in 0..layers {
        let k_host: Vec<f32> = (0..kv_elems).map(|_| sweep_xorshift(&mut rng)).collect();
        let v_host: Vec<f32> = (0..kv_elems).map(|_| sweep_xorshift(&mut rng)).collect();
        let k_buf = device.new_buffer(kv_elems as u64 * elem_bytes, shared);
        let v_buf = device.new_buffer(kv_elems as u64 * elem_bytes, shared);
        // SAFETY: both buffers are fresh StorageModeShared allocations of
        // kv_elems elements of the element type written here, and no command
        // buffer has been submitted yet.
        unsafe {
            if kv_f16 {
                let k_dst = std::slice::from_raw_parts_mut(k_buf.contents() as *mut u16, kv_elems);
                let v_dst = std::slice::from_raw_parts_mut(v_buf.contents() as *mut u16, kv_elems);
                for (dst, src) in k_dst.iter_mut().zip(&k_host) {
                    *dst = lattice_weights::f16_weights::F16::from_f32(*src).0;
                }
                for (dst, src) in v_dst.iter_mut().zip(&v_host) {
                    *dst = lattice_weights::f16_weights::F16::from_f32(*src).0;
                }
            } else {
                write_buffer(&k_buf, &k_host);
                write_buffer(&v_buf, &v_host);
            }
        }
        if layer == 0 {
            let round_kv = |data: Vec<f32>| -> Vec<f32> {
                if kv_f16 {
                    data.into_iter()
                        .map(|x| lattice_weights::f16_weights::F16::from_f32(x).to_f32())
                        .collect()
                } else {
                    data
                }
            };
            layer0_host = Some((round_kv(k_host), round_kv(v_host)));
        }
        kv_bufs.push((k_buf, v_buf));
    }
    let (k0, v0) = layer0_host.ok_or_else(|| "layer 0 inputs missing".to_string())?;

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let encode = |enc: &metal::ComputeCommandEncoderRef,
                  k_buf: &metal::Buffer,
                  v_buf: &metal::Buffer,
                  partition_tokens: u32| {
        let num_partitions = cache_len.div_ceil(partition_tokens);
        enc.set_compute_pipeline_state(partial);
        enc.set_buffer(0, Some(&q_buf), 0);
        enc.set_buffer(1, Some(k_buf), 0);
        enc.set_buffer(2, Some(v_buf), 0);
        enc.set_buffer(3, Some(&partials_buf), 0);
        enc.set_bytes(4, 4, &cache_len as *const u32 as *const _);
        enc.set_bytes(5, 4, &head_dim as *const u32 as *const _);
        enc.set_bytes(6, 4, &num_q_heads as *const u32 as *const _);
        enc.set_bytes(7, 4, &num_kv_heads as *const u32 as *const _);
        enc.set_bytes(8, 4, &q_dim as *const u32 as *const _);
        enc.set_bytes(9, 4, &kv_dim as *const u32 as *const _);
        enc.set_bytes(10, 4, &scale as *const f32 as *const _);
        enc.set_bytes(11, 4, &partition_tokens as *const u32 as *const _);
        enc.dispatch_thread_groups(
            metal::MTLSize::new(u64::from(num_kv_heads), u64::from(num_partitions), 1),
            metal::MTLSize::new(256, 1, 1),
        );
        enc.set_compute_pipeline_state(reduce);
        enc.set_buffer(0, Some(&partials_buf), 0);
        enc.set_buffer(1, Some(&out_buf), 0);
        enc.set_bytes(2, 4, &num_q_heads as *const u32 as *const _);
        enc.set_bytes(3, 4, &num_kv_heads as *const u32 as *const _);
        enc.set_bytes(4, 4, &num_partitions as *const u32 as *const _);
        enc.dispatch_thread_groups(
            metal::MTLSize::new(u64::from(num_kv_heads), 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
    };

    let reference = decode_attention_cpu_reference(
        &q_host,
        &k0,
        &v0,
        cache_len as usize,
        head_dim as usize,
        num_q_heads as usize,
        num_kv_heads as usize,
        f64::from(scale),
    );

    let commands = crate::forward::metal_command::Commands::default();
    let mut results = Vec::with_capacity(partitions.len());
    let mut first_out: Option<Vec<f32>> = None;
    for &partition_tokens in partitions {
        let out = objc::rc::autoreleasepool(|| {
            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            encode(enc, &kv_bufs[0].0, &kv_bufs[0].1, partition_tokens);
            enc.end_encoding();
            commands
                .submit(cmd, "bench.check")
                .map_err(|e| format!("partition {partition_tokens}: {e}"))?;
            // SAFETY: the command buffer completed above, and out_buf holds q_dim
            // f32 values written by the reduce kernel.
            Ok::<_, String>(unsafe { read_buffer(&out_buf, q_dim as usize) })
        })?;
        if let Some(lane) = out.iter().position(|value| !value.is_finite()) {
            return Err(format!(
                "partition {partition_tokens}: output lane {lane} is not finite ({})",
                out[lane]
            ));
        }
        let max_abs_diff_vs_cpu = out
            .iter()
            .zip(&reference)
            .map(|(&g, &r)| (f64::from(g) - r).abs())
            .fold(0.0f64, f64::max);
        let max_abs_diff_vs_first = match &first_out {
            Some(first) => out
                .iter()
                .zip(first)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max),
            None => 0.0,
        };
        if first_out.is_none() {
            first_out = Some(out);
        }
        results.push(DecodeAttnPartitionResult {
            partition_tokens,
            num_partitions: cache_len.div_ceil(partition_tokens),
            gpu_ms: Vec::with_capacity(rounds),
            max_abs_diff_vs_cpu,
            max_abs_diff_vs_first,
        });
    }

    for round in 0..rounds {
        for offset in 0..partitions.len() {
            let index = (round + offset) % partitions.len();
            let partition_tokens = partitions[index];
            let ms = objc::rc::autoreleasepool(|| {
                let cmd = queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                for (k_buf, v_buf) in &kv_bufs {
                    encode(enc, k_buf, v_buf, partition_tokens);
                }
                enc.end_encoding();
                commands
                    .submit(cmd, "bench.sweep")
                    .map_err(|e| e.to_string())?;
                lattice_metal_runtime::measurement::completed_command_buffer_gpu_ms(cmd)
                    .map_err(|e| e.to_string())
            })?;
            results[index].gpu_ms.push(ms);
        }
    }
    Ok(results)
}

/// f64 reference for grouped-query decode attention over a flat
/// `[cache_len, num_kv_heads * head_dim]` K/V layout.
#[allow(clippy::too_many_arguments)]
fn decode_attention_cpu_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cache_len: usize,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    scale: f64,
) -> Vec<f64> {
    let kv_dim = num_kv_heads * head_dim;
    let group = num_q_heads / num_kv_heads;
    let mut out = vec![0.0f64; num_q_heads * head_dim];
    let mut scores = vec![0.0f64; cache_len];
    for qh in 0..num_q_heads {
        let kvh = qh / group;
        let q_row = &q[qh * head_dim..(qh + 1) * head_dim];
        let mut max_score = f64::NEG_INFINITY;
        for (t, score) in scores.iter_mut().enumerate() {
            let k_row = &k[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
            let dot: f64 = q_row
                .iter()
                .zip(k_row)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            *score = dot * scale;
            max_score = max_score.max(*score);
        }
        let mut denom = 0.0f64;
        for score in scores.iter_mut() {
            *score = (*score - max_score).exp();
            denom += *score;
        }
        let out_row = &mut out[qh * head_dim..(qh + 1) * head_dim];
        for (t, &weight) in scores.iter().enumerate() {
            let v_row = &v[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
            for (o, &x) in out_row.iter_mut().zip(v_row) {
                *o += weight * f64::from(x);
            }
        }
        for o in out_row.iter_mut() {
            *o /= denom;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::first_out_of_vocab;

    #[test]
    fn first_out_of_vocab_accepts_in_range() {
        assert_eq!(first_out_of_vocab(&[0, 1, 99], 100), None);
        assert_eq!(first_out_of_vocab(&[], 100), None);
    }

    #[test]
    fn first_out_of_vocab_finds_first_offender() {
        // Two offenders; the FIRST (index 1) must be reported.
        assert_eq!(first_out_of_vocab(&[5, 200, 300], 100), Some((1, 200)));
    }

    #[test]
    fn first_out_of_vocab_rejects_id_equal_to_vocab() {
        // vocab_size itself is out of range (valid ids are 0..vocab_size).
        assert_eq!(first_out_of_vocab(&[100], 100), Some((0, 100)));
    }
}
