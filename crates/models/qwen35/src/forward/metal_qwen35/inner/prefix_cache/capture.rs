//! Capture the assistant opener while prefilling one restored suffix.
//! Each layer writes directly into its final, immutable ring entry.
use super::super::gdn_state::MetalGdnStateGeometry;
use super::*;
use lattice_inference_core::InferenceError;
use lattice_metal_runtime::{BufferPolicy, ZeroLengthPolicy, allocate};
use std::cell::Cell;

#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    layers: usize,
    matrix: u32,
    conv: u32,
}

impl Layout {
    fn checked(p: GdnChunkParams, g: MetalGdnStateGeometry) -> Option<Self> {
        if g.active_layers == 0
            || g.active_layers != g.allocated_layers
            || g.active_layers > g.architectural_layers
            || p.chunk_size == 0
            || g.value_heads != p.num_value_heads as usize
            || g.key_dim != p.key_dim as usize
            || g.value_dim != p.value_dim as usize
            || g.qkv_dim != p.qkv_dim as usize
        {
            return None;
        }
        let matrix = p
            .num_value_heads
            .checked_mul(p.key_dim)?
            .checked_mul(p.value_dim)?;
        let conv = p.qkv_dim.checked_mul(u32::try_from(g.conv_history).ok()?)?;
        if matrix == 0 || conv == 0 {
            return None;
        }
        // copy_offset indexes floats in u32, including the last layer's history.
        let total = matrix
            .checked_add(conv)?
            .checked_mul(u32::try_from(g.active_layers).ok()?)?;
        isize::try_from(u64::from(total) * 4).ok()?;
        Some(Self {
            layers: g.active_layers,
            matrix,
            conv,
        })
    }

    fn for_state(state: &MetalQwen35State, rows: usize) -> Option<Self> {
        let cfg = &state.engine.config;
        let p = MetalQwen35State::make_gdn_chunk_params(cfg, rows)?;
        let gpu = &state.session.gdn_gpu_state;
        let g = gpu.geometry();
        let layout = Self::checked(p, g)?;
        if g.conv_history != cfg.linear_conv_kernel_dim.checked_sub(1)?
            || layout.layers != cfg.num_active_linear_attention_layers()
            || layout.layers != gpu.len()
            || gpu.precision() != MetalGdnStatePrecision::F32
            || !gpu
                .layers()
                .all(|l| layout.matches(l.s_matrix().length(), l.conv_buffer().length()))
        {
            return None;
        }
        Some(layout)
    }

    fn matches(self, matrix: u64, conv: u64) -> bool {
        matrix == u64::from(self.matrix) * 4 && conv == u64::from(self.conv) * 4
    }

    fn stride(self) -> u32 {
        self.matrix + self.conv
    }

    fn len(self) -> usize {
        self.layers * self.stride() as usize
    }

    // Taking the cursor makes a duplicate, skipped or reordered write terminal.
    fn claim(self, next: &Cell<Option<usize>>, layer: usize) -> Option<u32> {
        if next.take() != Some(layer) || layer >= self.layers {
            return None;
        }
        next.set(Some(layer + 1));
        Some(layer as u32 * self.stride())
    }
}

pub(in super::super) struct Capture<'a> {
    pub(in super::super) rows: u32,
    slot: &'a Packed,
    next_layer: Cell<Option<usize>>,
}

impl Capture<'_> {
    pub(in super::super) fn save_layer(
        &self,
        state: &MetalQwen35State,
        enc: &ComputeCommandEncoderRef,
        i: usize,
        aligned_prefix: Option<GdnChunkParams>,
    ) {
        let Packed { buffer, layout } = self.slot;
        #[cfg(all(test, feature = "bench-internals"))]
        if CONTROL.get() == Control::OmitLastLayer && i == layout.layers - 1 {
            return;
        }
        let Some(matrix) = layout.claim(&self.next_layer, i) else {
            return;
        };
        let conv = matrix + layout.matrix;
        let layer = state.session.gdn_gpu_state.layer(i);
        state.dispatch_copy_offset(enc, layer.s_matrix(), buffer, layout.matrix, matrix);
        if let Some(prefix) = aligned_prefix {
            // The live convolution already includes the suffix. A whole chunk
            // contains enough rows to reconstruct its history directly.
            state.dispatch_gdn_chunk_conv_buf_update_c32(
                enc,
                buffer,
                u64::from(conv) * 4,
                prefix,
                0,
            );
        } else {
            // A two-row prefix still needs a sample from the previous history.
            state.dispatch_copy_offset(enc, layer.conv_buffer(), buffer, layout.conv, conv);
        }
    }

    pub(in super::super) fn complete(&self) -> bool {
        self.next_layer.get() == Some(self.slot.layout.layers)
    }
}

#[cfg(all(test, feature = "bench-internals"))]
type AttentionCall = (usize, usize, u32, u64);

#[cfg(all(test, feature = "bench-internals"))]
std::thread_local! {
    static CONTROL: Cell<Control> = const { Cell::new(Control::Normal) };
    static ATTENTION: std::cell::RefCell<Option<Vec<AttentionCall>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(all(test, feature = "bench-internals"))]
pub(in super::super) fn observe_attention(
    state: &MetalQwen35State,
    bound: &ComputePipelineState,
    base: u32,
    rows: u32,
    offset: u64,
    blocks: u32,
    threads: u64,
) {
    ATTENTION.with_borrow_mut(|calls| {
        let Some(calls) = calls else { return };
        let p = &state.engine.pipelines;
        let (plain, matrix) = if state.use_kv_f16 {
            (
                &p.prefill_attention_batched_f16,
                &p.prefill_attention_matrix_f16,
            )
        } else {
            (&p.prefill_attention_batched, &p.prefill_attention_matrix)
        };
        // Inspect the pipeline supplied to the encoder, independently of the selector.
        let width = if std::ptr::eq(bound, plain) {
            0
        } else {
            let [two, four] = matrix.as_ref().expect("matrix library");
            if std::ptr::eq(bound, two) {
                2
            } else {
                assert!(std::ptr::eq(bound, four), "unexpected attention pipeline");
                4
            }
        };
        assert_eq!(blocks, rows.div_ceil(width.max(1)), "attention blocks");
        assert_eq!(
            threads,
            if width == 0 { 256 } else { 128 },
            "attention threads"
        );
        assert!(calls.len() < 12, "extra attention dispatch");
        calls.push((base as usize, rows as usize, width, offset));
    });
}
#[cfg(all(test, feature = "bench-internals"))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Control {
    Normal,
    TwoParts,
    OmitLastLayer,
}

#[derive(Debug, Clone)]
pub(in super::super) enum Snapshot {
    Host(crate::attention::gdn::GdnSnapshot),
    Shared(Packed),
}

#[derive(Clone)]
pub(in super::super) struct Packed {
    buffer: Buffer,
    layout: Layout,
}

impl std::fmt::Debug for Packed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Packed")
            .field("bytes", &self.buffer.length())
            .finish()
    }
}

impl Packed {
    #[cfg(all(feature = "bench-internals", feature = "serving-support"))]
    pub(in super::super) fn allocated_bytes(&self) -> u64 {
        self.buffer.allocated_size()
    }

    // The only constructor publishes the buffer after the last command
    // completes. Clones can share the allocation because no writer remains.
    fn layers(&self) -> impl Iterator<Item = (&[f32], &[f32])> {
        assert_eq!(self.buffer.length(), self.layout.len() as u64 * 4);
        // SAFETY: allocate checks CPU access to shared storage. Every layer's
        // two f32 regions have been written and cover exactly the checked size.
        let data = unsafe {
            std::slice::from_raw_parts(self.buffer.contents().cast::<f32>(), self.layout.len())
        };
        data.chunks_exact(self.layout.stride() as usize)
            .map(|v| v.split_at(self.layout.matrix as usize))
    }
}

impl Snapshot {
    #[cfg(test)]
    pub(in super::super) fn host_copy(&self) -> crate::attention::gdn::GdnSnapshot {
        match self {
            Self::Host(snapshot) => snapshot.clone(),
            Self::Shared(packed) => packed
                .layers()
                .map(|(s, c)| (s.to_vec(), c.to_vec()))
                .collect(),
        }
    }

    pub(super) fn restore(&self, state: &mut MetalQwen35State) -> Result<(), InferenceError> {
        let packed = match self {
            Self::Host(snapshot) => return state.restore_gdn_states_checked(snapshot),
            Self::Shared(packed) => packed,
        };
        if Layout::for_state(state, 1) != Some(packed.layout) {
            return Err(InferenceError::PrefixCache(
                "incompatible GDN checkpoint".into(),
            ));
        }
        let session = &state.session;
        for (i, (s, conv)) in packed.layers().enumerate() {
            let layer = session.gdn_gpu_state.layer(i);
            // SAFETY: Restore has exclusive use of the idle session. The
            // destination buffers are shared, disjoint from the immutable
            // slot and checked for both lengths before the first write.
            unsafe {
                write_buffer(layer.s_matrix(), s);
                write_buffer(layer.conv_buffer(), conv);
            }
        }
        Ok(())
    }
}

fn compatible(state: &MetalQwen35State) -> bool {
    // Capturing a restored suffix in one pass is validated only for Q4.
    state.engine.quant_format == QuantFormat::Q4_0 && prefix_compatible(state)
}

pub(in super::super) fn prefix_compatible(state: &MetalQwen35State) -> bool {
    let s = &state.session;
    state.use_gdn_chunked
        && matches!(
            state.engine.quant_format,
            QuantFormat::Q4_0 | QuantFormat::Q8_0
        )
        && !state.engine.has_moe_layer
        && state.lora.is_none()
        && !s.mtp_active
        && s.speculative_route.is_none()
        && s.gdn_checkpoints.as_ref().is_none_or(|p| {
            p.active_base_seq_len.is_none()
                && p.mtp_base_seq_len.is_none()
                && p.batch_repair_token.is_none()
        })
        && !s.capture_final_hidden
        && s.compact_topk == 0
        && s.compact_route == GpuTopkRoute::CpuFallback
}

fn destination(
    state: &MetalQwen35State,
    start: usize,
    left: usize,
    total: usize,
) -> Option<Packed> {
    #[cfg(all(test, feature = "bench-internals"))]
    if CONTROL.get() == Control::TwoParts {
        return None;
    }
    // A singleton uses the step kernels. Merging it could change rounding.
    if start == 0
        || start != state.session.position()
        || left < 2
        || total.saturating_sub(left) < 2
        || total > state.session.max_prefill
        || !compatible(state)
    {
        return None;
    }
    let layout = Layout::for_state(state, total)?;
    let policy = BufferPolicy {
        zero_length: ZeroLengthPolicy::Exact,
        invalid: InferenceError::InvalidInput,
        runtime: InferenceError::Inference,
    };
    let buffer = allocate(&state.engine.device, layout.len(), "turn.gdn", policy).ok()?;
    let bytes = layout.len() as u64 * 4;
    (buffer.length() == bytes
        && buffer.allocated_size() == bytes
        && buffer.contents().cast::<f32>().is_aligned())
    .then_some(Packed { buffer, layout })
}

impl MetalQwen35State {
    pub(crate) fn prefill_with_turn_checkpoint(
        &mut self,
        ids: &[u32],
        start: usize,
        at: usize,
    ) -> Result<(Vec<f32>, MetalGdnCheckpoint), InferenceError> {
        let left = at
            .checked_sub(start)
            .filter(|&n| n > 0 && n <= ids.len())
            .ok_or_else(|| InferenceError::PrefixCache("invalid assistant boundary".into()))?;
        let Some(slot) = destination(self, start, left, ids.len()) else {
            let terminal = left == ids.len();
            let head = self.forward_prefill_to_checkpoint(&ids[..left], start, terminal)?;
            let snapshot = Snapshot::Host(self.snapshot_gdn_states_checked()?);
            let logits = if terminal {
                head
            } else {
                self.forward_prefill_from(&ids[left..], at, false)?
            };
            return Ok((logits, MetalGdnCheckpoint { len: at, snapshot }));
        };
        self.check_forward_token_ids("forward_prefill_from", ids)?;
        self.check_forward_range_capacity(start, ids.len(), false)?;
        let capture = Capture {
            rows: left as u32,
            slot: &slot,
            next_layer: Cell::new(Some(0)),
        };
        let result = self.checked_commands(|state| {
            state.forward_prefill_batched_chunk_with_cancel_dispatch(
                ids,
                start,
                ChunkOutput::Last,
                &mut || false,
                Some(&capture),
            )
        })?;
        let Some(logits) = result else {
            self.reset_state();
            return Err(InferenceError::Inference(
                "turn checkpoint capture failed".into(),
            ));
        };
        Ok((
            logits,
            MetalGdnCheckpoint {
                len: at,
                snapshot: Snapshot::Shared(slot),
            },
        ))
    }
}
