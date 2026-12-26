use super::super::MetalMtpSession;
use super::{MetalQwen35State, QuantFormat};
use crate::attention::gdn::GdnSnapshot;
use lattice_inference_core::InferenceError;
use lattice_metal_runtime::measurement::completed_command_buffer_gpu_ms;
use metal::{Buffer, CommandBufferRef, ComputeCommandEncoderRef, ComputePipelineState};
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
    GdnNorm,
    GdnQkv,
    AttentionNorm,
    Query,
    Key,
    MlpNorm,
    Gate,
    Up,
    Silu,
    Down,
}

const COARSE: usize = Group::Head as usize + 1;
const GROUPS: usize = Group::Down as usize + 1;

#[derive(Clone, Copy, Default)]
struct Totals {
    counts: [usize; GROUPS],
    ms: [f64; GROUPS],
    fine: bool,
}

// Observe actual dispatches on both arms, independently of timing splits.
#[derive(Clone, Copy, Debug)]
struct Route {
    history: u32,
    half: bool,
    attention: usize,
    gdn: usize,
    valid: bool,
}

thread_local! {
    static TRACE: Cell<Option<Totals>> = const { Cell::new(None) };
    static ROUTE: Cell<Option<Route>> = const { Cell::new(None) };
}

pub(super) fn observe_gdn(layer: usize, rows: u32) {
    if let Some(mut r) = ROUTE.get() {
        r.valid &= layer == r.gdn && rows == 64;
        r.gdn += 1;
        ROUTE.set(Some(r));
    }
}

// Scope the trace to a single synchronous prefill on this thread. A refusal
// or unwind must not enable command-buffer splits on subsequent requests.
struct Trace;

impl Drop for Trace {
    fn drop(&mut self) {
        TRACE.set(None);
        ROUTE.set(None);
    }
}

pub(in super::super) struct Chunk<'a> {
    next_command: &'a dyn Fn() -> &'a CommandBufferRef,
    pub(in super::super) command: &'a CommandBufferRef,
    active: usize,
}

pub(super) fn end<'a>(
    spans: &mut Option<&mut Chunk<'a>>,
    enc: &'a ComputeCommandEncoderRef,
    group: Group,
) -> &'a ComputeCommandEncoderRef {
    spans.as_deref_mut().map_or(enc, |s| s.split(enc, group))
}

impl<'a> Chunk<'a> {
    pub(in super::super) fn new(
        next_command: &'a dyn Fn() -> &'a CommandBufferRef,
        command: &'a CommandBufferRef,
    ) -> Self {
        Self {
            next_command,
            command,
            active: TRACE
                .get()
                .map_or(0, |t| if t.fine { GROUPS } else { COARSE }),
        }
    }

    pub(in super::super) fn split(
        &mut self,
        enc: &'a ComputeCommandEncoderRef,
        group: Group,
    ) -> &'a ComputeCommandEncoderRef {
        if group as usize >= self.active {
            return enc;
        }
        enc.end_encoding();
        self.command.commit();
        self.command.wait_until_completed();
        self.record(group);
        let next = (self.next_command)();
        self.command = next;
        next.new_compute_command_encoder()
    }

    pub(in super::super) fn record(&self, group: Group) {
        if self.active != 0
            && let Some(mut totals) = TRACE.get()
        {
            let i = group as usize;
            totals.counts[i] += 1;
            let ms = completed_command_buffer_gpu_ms(self.command).unwrap_or(f64::NAN);
            totals.ms[i] += if ms > 0.0 { ms } else { f64::NAN };
            TRACE.set(Some(totals));
        }
    }
}

impl Totals {
    fn validate(&self, chunks: usize) -> Result<usize, InferenceError> {
        let (g, a, m) = (18 * chunks, 6 * chunks, 24 * chunks);
        let mut expected = [g, g, g, a, a, a, m, 1, g, g, a, a, a, m, m, m, m, m];
        if !self.fine {
            expected[COARSE..].fill(0);
        }
        if self.counts != expected
            || self.ms.iter().zip(expected).any(|(&ms, n)| {
                if n == 0 {
                    ms != 0.0
                } else {
                    !ms.is_finite() || ms <= 0.0
                }
            })
        {
            return Err(InferenceError::Inference(format!(
                "invalid prefill groups for {chunks} chunks: counts={:?} ms={:?}",
                self.counts, self.ms
            )));
        }
        Ok(self.counts.iter().sum())
    }

    fn report(&self) -> String {
        // A coarse end marker closes just the last operation when split further.
        let [
            gin,
            core,
            gout,
            qkv,
            attn,
            out,
            mlp,
            head,
            gn,
            gq,
            an,
            q,
            k,
            mn,
            gate,
            up,
            silu,
            down,
        ] = self.ms;
        if self.fine {
            format!(
                "gdn_norm_ms={gn:.5} gdn_qkv_ms={gq:.5} gdn_z_ms={gin:.5} gdn_core_ms={core:.5} gdn_out_ms={gout:.5} \
                 attn_norm_ms={an:.5} q_ms={q:.5} k_ms={k:.5} v_ms={qkv:.5} attention_ms={attn:.5} o_ms={out:.5} \
                 mlp_norm_ms={mn:.5} gate_ms={gate:.5} up_ms={up:.5} silu_mul_ms={silu:.5} down_ms={down:.5} write_ms={mlp:.5} head_ms={head:.5}"
            )
        } else {
            format!(
                "gdn_in_ms={gin:.4} gdn_core_ms={core:.4} gdn_out_ms={gout:.4} \
                 qkv_ms={qkv:.4} attention_ms={attn:.4} o_ms={out:.4} mlp_ms={mlp:.4} head_ms={head:.4}"
            )
        }
    }
}

fn flag(name: &str, default: bool) -> Result<bool, InferenceError> {
    match std::env::var(name).as_deref() {
        Err(std::env::VarError::NotPresent) => Ok(default),
        Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        _ => Err(InferenceError::InvalidInput(format!(
            "expected {name}=0 or 1"
        ))),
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
    pub(in super::super) fn observe_prefill_attention(
        &self,
        bound: &ComputePipelineState,
        k: &Buffer,
        v: &Buffer,
        base: u32,
        rows: u32,
        heads: u32,
        blocks: u32,
        threads: u64,
    ) {
        let Some(mut r) = ROUTE.get() else { return };
        let p = &self.engine.pipelines;
        let (expected, grid) = match (r.history, r.half) {
            (0, true) => (Some(&p.prefill_attention_batched_f16), (64, 256)),
            (0, false) => (Some(&p.prefill_attention_batched), (64, 256)),
            (_, true) => (
                p.prefill_attention_matrix_f16.as_ref().map(|pair| &pair[1]),
                (16, 128),
            ),
            (_, false) => (
                p.prefill_attention_matrix.as_ref().map(|pair| &pair[1]),
                (16, 128),
            ),
        };
        let cache = &self.session.kv_cache;
        r.valid &= (base, rows, heads) == (r.history, 64, 2)
            && (blocks, threads) == grid
            && expected.is_some_and(|wanted| std::ptr::eq(wanted, bound))
            && cache
                .k_bufs
                .get(r.attention)
                .is_some_and(|b| std::ptr::eq(b, k))
            && cache
                .v_bufs
                .get(r.attention)
                .is_some_and(|b| std::ptr::eq(b, v));
        r.attention += 1;
        ROUTE.set(Some(r));
    }

    fn prefill_arm(
        &mut self,
        ids: &[u32],
        history: usize,
        prefix: Option<&GdnSnapshot>,
        probe: bool,
        fine: bool,
    ) -> Result<Arm, InferenceError> {
        if let Some(snapshot) = prefix {
            // The prior arm wrote only at or above history, including its continuation.
            self.restore_gdn_states_checked(snapshot)?;
            self.session.set_position(history);
        } else {
            self.reset_state();
        }
        let trace = Trace;
        TRACE.set(probe.then_some(Totals {
            fine,
            ..Totals::default()
        }));
        let suffix = ids.len() == 64;
        ROUTE.set(suffix.then_some(Route {
            history: history as u32,
            half: self.use_kv_f16,
            attention: 0,
            gdn: 0,
            valid: true,
        }));
        let start = Instant::now();
        let logits = if suffix {
            self.forward_prefill_from(ids, history, false)?
        } else {
            self.try_forward_prefill(ids)?
        };
        let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
        let groups = TRACE.get();
        let route = ROUTE.get();
        drop(trace);
        let end = history + ids.len();
        if self.session.kv_cache.seq_len != end
            || (suffix
                && !matches!(
                    route,
                    Some(Route {
                        valid: true,
                        gdn: 18,
                        attention: 6,
                        ..
                    })
                ))
        {
            return Err(InferenceError::Inference(format!(
                "unexpected prefill cursor or route: end={end}, route={route:?}"
            )));
        }
        let next = self.try_forward_step(42, end)?;
        if self.session.kv_cache.seq_len != end + 1 {
            return Err(InferenceError::Inference(
                "wrong continuation cursor".into(),
            ));
        }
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
        if !flag("BENCH_PREFILL_GROUPS", false)? {
            return Ok(false);
        }
        let n: usize = match std::env::var("BENCH_SEQ_LEN").as_deref() {
            Ok("64") => 64,
            Ok("512") => 512,
            Ok("513") => 513,
            Ok("1024") => 1024,
            Ok("4096") => 4096,
            _ => {
                return Err(InferenceError::InvalidInput(
                    "expected BENCH_SEQ_LEN=64, 512, 513, 1024 or 4096".into(),
                ));
            }
        };
        let history: usize = match std::env::var("BENCH_HISTORY").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => 0,
            Ok("10000") if n == 64 => 10_000,
            _ => {
                return Err(InferenceError::InvalidInput(
                    "expected BENCH_HISTORY=0 or, at 64 rows, 10000".into(),
                ));
            }
        };
        let fine = flag("BENCH_PREFILL_FINE", false)?;
        let half = flag("BENCH_KV_F16", n != 64 && self.use_kv_f16)?;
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
            || ROUTE.get().is_some()
        {
            return Err(InferenceError::InvalidInput(
                "BENCH_PREFILL_GROUPS=1 requires dense 0.8B Q4, chunked GDN, no active MTP request or adapter, and 64/512/513/1024/4096 rows".into()
            ));
        }
        // At 4096 rows the original session has no continuation slot. Check
        // the replacement (including precision) before installing it.
        let grown = if n >= self.session.kv_cache.max_cache_len {
            Some(
                self.engine
                    .new_session(n + 1)
                    .map_err(InferenceError::Inference)?,
            )
        } else {
            None
        };
        let cache = &grown.as_ref().unwrap_or(&self.session).kv_cache;
        let bytes = cache.max_cache_len * 512 * if half { 2 } else { 4 };
        if half != self.use_kv_f16
            || cache.max_cache_len <= history + n
            || (n == 64 && cache.max_cache_len != 16_384)
            || cache.kv_dim != 512
            || cache.k_bufs.len() != 6
            || cache.v_bufs.len() != 6
            || cache
                .k_bufs
                .iter()
                .chain(&cache.v_bufs)
                .any(|b| b.length() != bytes as u64)
        {
            return Err(InferenceError::Inference(
                "prefill groups: unexpected KV precision or storage".into(),
            ));
        }
        if let Some(session) = grown {
            self.session = session;
        }
        let vocab = cfg.vocab_size;
        let mtp = self.session.mtp.take();
        let mtp_detached = mtp.is_some();
        let probe = DenseProbe { state: self, mtp };
        let ids: Vec<u32> = (0..(history + n) as u32).map(|i| 100 + i % 1000).collect();
        let (prior, suffix) = ids.split_at(history);
        let prefix = if prior.is_empty() {
            None
        } else {
            probe.state.reset_state();
            let logits = probe.state.try_forward_prefill(prior)?;
            if probe.state.session.kv_cache.seq_len != history
                || logits.len() != vocab
                || !logits.iter().all(|x| x.is_finite())
            {
                return Err(InferenceError::Inference("invalid prefill history".into()));
            }
            Some(probe.state.snapshot_gdn_states_checked()?)
        };
        let context = if n == 64 {
            let route = if history == 0 { "batched" } else { "matrix4" };
            format!(" history={history} fine={fine} route={route} kv_buffer_bytes={bytes}")
        } else if fine {
            " fine=true".to_owned()
        } else {
            String::new()
        };
        let mut results = Vec::with_capacity(5);
        for pair in 0..7 {
            let probe_first = pair % 2 == 1;
            let first =
                probe
                    .state
                    .prefill_arm(suffix, history, prefix.as_ref(), probe_first, fine)?;
            let second =
                probe
                    .state
                    .prefill_arm(suffix, history, prefix.as_ref(), !probe_first, fine)?;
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
                let stages = totals.report();
                results.push(format!(
                    "PREFILL_GROUPS n={n} run={} probe_first={probe_first} buffers={buffers} kv_f16={half} gdn=chunked \
                     base_ms={:.3} split_ms={:.3} {stages} logits=exact next=exact mtp_detached={mtp_detached}{context}",
                    pair - 1, base.wall_ms, split.wall_ms
                ));
            }
        }
        for row in results {
            println!("{row}");
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_counts_include_one_head_and_the_last_write_of_each_chunk() {
        for (fine, per_chunk) in [(false, 96), (true, 270)] {
            for chunks in [1, 2, 8] {
                let mut counts = [
                    18, 18, 18, 6, 6, 6, 24, 0, 18, 18, 6, 6, 6, 24, 24, 24, 24, 24,
                ]
                .map(|n| n * chunks);
                counts[Group::Head as usize] = 1;
                if !fine {
                    counts[COARSE..].fill(0);
                }
                let mut t = Totals {
                    counts,
                    ms: counts.map(|n| n as f64),
                    fine,
                };
                assert_eq!(t.validate(chunks).unwrap(), chunks * per_chunk + 1);
                assert_eq!(
                    t.report().split_whitespace().count(),
                    if fine { 18 } else { 8 }
                );
                t.counts[Group::Mlp as usize] -= 1;
                t.counts[Group::Head as usize] += 1;
                assert!(t.validate(chunks).is_err());
                t.counts = counts;
                for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
                    t.ms[Group::GdnCore as usize] = bad;
                    assert!(t.validate(chunks).is_err());
                }
            }
        }
    }

    #[test]
    fn gdn_route_rejects_a_bad_layer_or_row_count_and_clears_both_traces() {
        for (layer, rows, valid) in [(1, 64, true), (0, 64, false), (1, 32, false)] {
            {
                let _trace = Trace;
                TRACE.set(Some(Totals::default()));
                ROUTE.set(Some(Route {
                    history: 10_000,
                    half: true,
                    attention: 0,
                    gdn: 0,
                    valid: true,
                }));
                observe_gdn(0, 64);
                observe_gdn(layer, rows);
                let route = ROUTE.get().unwrap();
                assert_eq!((route.gdn, route.valid), (2, valid));
            }
            assert!(TRACE.get().is_none() && ROUTE.get().is_none());
        }
    }
}
