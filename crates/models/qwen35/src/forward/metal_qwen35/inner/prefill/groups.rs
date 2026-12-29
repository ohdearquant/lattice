use super::super::MetalMtpSession;
use super::super::{MetalQwen35State, QuantFormat};
use lattice_inference_core::InferenceError;
use lattice_metal_runtime::measurement::completed_command_buffer_gpu_ms;
use metal::{CommandBufferRef, ComputeCommandEncoderRef};
use std::cell::Cell;
use std::time::Instant;

#[derive(Clone, Copy)]
pub(in super::super) enum Group {
    GdnIn,
    GdnCore,
    GdnOut,
    AttentionIn,
    Attention,
    AttentionOut,
    Mlp,
    Head,
}

#[derive(Clone, Copy, Default)]
struct Totals {
    counts: [usize; 8],
    ms: [f64; 8],
}

thread_local! {
    static TRACE: Cell<Option<Totals>> = const { Cell::new(None) };
}

// Scope the trace to a single synchronous prefill on this thread. A refusal
// or unwind must not enable command-buffer splits on subsequent requests.
struct Trace;

impl Drop for Trace {
    fn drop(&mut self) {
        TRACE.set(None);
    }
}

pub(in super::super) struct Chunk<'a> {
    commands: &'a super::super::Commands,
    next_command: &'a dyn Fn() -> &'a CommandBufferRef,
    pub(in super::super) command: &'a CommandBufferRef,
    pub(in super::super) active: bool,
}

impl<'a> Chunk<'a> {
    pub(in super::super) fn new(
        next_command: &'a dyn Fn() -> &'a CommandBufferRef,
        command: &'a CommandBufferRef,
        commands: &'a super::super::Commands,
    ) -> Self {
        Self {
            next_command,
            commands,
            command,
            active: TRACE.get().is_some(),
        }
    }

    pub(in super::super) fn split(
        &mut self,
        enc: &'a ComputeCommandEncoderRef,
        group: Group,
    ) -> Result<&'a ComputeCommandEncoderRef, InferenceError> {
        if !self.active {
            return Ok(enc);
        }
        enc.end_encoding();
        self.commands.submit(self.command, "prefill.group")?;
        self.record(group);
        let next = (self.next_command)();
        self.command = next;
        Ok(next.new_compute_command_encoder())
    }

    pub(in super::super) fn record(&self, group: Group) {
        if self.active
            && let Some(mut totals) = TRACE.get()
        {
            let i = group as usize;
            totals.counts[i] += 1;
            totals.ms[i] += completed_command_buffer_gpu_ms(self.command).unwrap_or(f64::NAN);
            TRACE.set(Some(totals));
        }
    }
}

impl Totals {
    fn validate(&self, chunks: usize) -> Result<usize, InferenceError> {
        let (g, a) = (18 * chunks, 6 * chunks);
        if self.counts != [g, g, g, a, a, a, 24 * chunks, 1]
            || self.ms.iter().any(|&ms| !ms.is_finite() || ms <= 0.0)
        {
            return Err(InferenceError::Inference(format!(
                "invalid prefill groups for {chunks} chunks: counts={:?} ms={:?}",
                self.counts, self.ms
            )));
        }
        Ok(self.counts.iter().sum())
    }
}

// An inactive but loaded head still enables hidden-state capture. Keep the
// weights in the engine and restore the session head on every exit.
struct DenseProbe<'a> {
    state: &'a mut MetalQwen35State,
    mtp: Option<MetalMtpSession>,
}

impl Drop for DenseProbe<'_> {
    fn drop(&mut self) {
        self.state.session.mtp = self.mtp.take();
        if !std::thread::panicking() {
            self.state.reset_state();
        }
    }
}

struct Arm {
    logits: Vec<f32>,
    next: Vec<f32>,
    wall_ms: f64,
    groups: Option<Totals>,
}

impl MetalQwen35State {
    #[cfg(test)]
    pub(in super::super) fn traced_prefill_for_test(
        &mut self,
        ids: &[u32],
    ) -> Result<(), InferenceError> {
        self.prefill_arm(ids, true).map(drop)
    }

    fn prefill_arm(&mut self, ids: &[u32], probe: bool) -> Result<Arm, InferenceError> {
        self.reset_state();
        let trace = Trace;
        TRACE.set(probe.then(Totals::default));
        let start = Instant::now();
        let logits = self.try_forward_prefill(ids)?;
        let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
        let groups = TRACE.get();
        drop(trace);
        let next = self.try_forward_step(42, ids.len())?;
        Ok(Arm {
            logits,
            next,
            wall_ms,
            groups,
        })
    }

    /// Compare Q4 prefill with and without per-group command-buffer boundaries.
    /// Returns false when the ordinary benchmark should run instead.
    #[doc(hidden)]
    pub fn bench_prefill_groups(&mut self) -> Result<bool, InferenceError> {
        match std::env::var("BENCH_PREFILL_GROUPS").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => return Ok(false),
            Ok("1") => {}
            _ => {
                return Err(InferenceError::InvalidInput(
                    "expected BENCH_PREFILL_GROUPS=0 or 1".into(),
                ));
            }
        }
        let n: usize = match std::env::var("BENCH_SEQ_LEN").as_deref() {
            Ok("512") => 512,
            Ok("513") => 513,
            Ok("1024") => 1024,
            Ok("4096") => 4096,
            _ => {
                return Err(InferenceError::InvalidInput(
                    "expected BENCH_SEQ_LEN=512, 513, 1024 or 4096".into(),
                ));
            }
        };
        let cfg = &self.engine.config;
        if !matches!(self.engine.quant_format, QuantFormat::Q4_0)
            || cfg.num_hidden_layers != 24
            || cfg.intermediate_size != 3584
            || cfg.vocab_size != 248_320
            || cfg.num_attention_heads != 8
            || cfg.num_key_value_heads != 2
            || cfg.head_dim != 256
            || self.session.max_prefill != 512
            || !self.use_gdn_chunked
            || !Self::supports_gdn_chunked_prefill(cfg)
            || self.session.mtp_active
            || self.lora.is_some()
            || self.engine.has_moe_layer
            || self.session.compact_topk != 0
            || TRACE.get().is_some()
        {
            return Err(InferenceError::InvalidInput(
                "BENCH_PREFILL_GROUPS=1 requires dense 0.8B Q4, chunked GDN, no active MTP request or adapter, and 512/513/1024/4096 rows".into()
            ));
        }
        // The original 4096-slot example has no space for a 4097th token.
        // Grow the entire session (including flash partitions) before either arm.
        if n >= self.session.kv_cache.max_cache_len {
            let session = self
                .engine
                .new_session(n + 1)
                .map_err(InferenceError::Inference)?;
            let cache = &session.kv_cache;
            let bytes = (n + 1) * cache.kv_dim * if self.use_kv_f16 { 2 } else { 4 };
            if cache
                .k_bufs
                .first()
                .is_none_or(|b| b.length() != bytes as u64)
            {
                return Err(InferenceError::Inference(
                    "inconsistent prefill KV storage".into(),
                ));
            }
            self.session = session;
        }
        let vocab = cfg.vocab_size;
        // new_session also provisions a head when the checkpoint has weights.
        let mtp = self.session.mtp.take();
        let mtp_detached = mtp.is_some();
        let probe = DenseProbe { state: self, mtp };
        let ids: Vec<u32> = (0..n as u32).map(|i| 100 + i % 1000).collect();
        for pair in 0..7 {
            let probe_first = pair % 2 == 1;
            let first = probe.state.prefill_arm(&ids, probe_first)?;
            let second = probe.state.prefill_arm(&ids, !probe_first)?;
            let (base, split) = if probe_first {
                (second, first)
            } else {
                (first, second)
            };
            let totals = split
                .groups
                .ok_or_else(|| InferenceError::Inference("missing prefill trace".into()))?;
            let buffers = totals.validate(n.div_ceil(512))?;
            if base.groups.is_some()
                || [base.wall_ms, split.wall_ms]
                    .iter()
                    .any(|ms| !ms.is_finite() || *ms <= 0.0)
            {
                return Err(InferenceError::Inference(
                    "unexpected prefill trace or wall interval".into(),
                ));
            }
            for (stage, a, b) in [
                ("prefill", &base.logits, &split.logits),
                ("continuation", &base.next, &split.next),
            ] {
                if a.len() != vocab
                    || b.len() != vocab
                    || !a
                        .iter()
                        .zip(b)
                        .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
                {
                    return Err(InferenceError::Inference(format!(
                        "prefill groups pair {pair}: invalid or different {stage} logits"
                    )));
                }
            }
            if pair >= 2 {
                let [gin, core, gout, qkv, attn, out, mlp, head] = totals.ms;
                println!(
                    "PREFILL_GROUPS n={n} run={} probe_first={probe_first} buffers={buffers} kv_f16={} gdn=chunked \
                     base_ms={:.3} split_ms={:.3} gdn_in_ms={gin:.4} gdn_core_ms={core:.4} gdn_out_ms={gout:.4} \
                     qkv_ms={qkv:.4} attention_ms={attn:.4} o_ms={out:.4} mlp_ms={mlp:.4} head_ms={head:.4} logits=exact next=exact mtp_detached={mtp_detached}",
                    pair - 1,
                    probe.state.use_kv_f16,
                    base.wall_ms,
                    split.wall_ms
                );
            }
        }
        Ok(true)
    }
}
