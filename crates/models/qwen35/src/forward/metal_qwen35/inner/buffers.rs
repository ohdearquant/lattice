use super::*;
use lattice_compute::forward::cpu::weight_matrix::WeightView;
use lattice_weights::q4_weights::Q4BlocksChecked;

// ---------------------------------------------------------------------------
// GPU Buffer Structures
// ---------------------------------------------------------------------------

/// A quantized payload in a dedicated buffer, a checked Q8_0 subrange or a Q4 mapping.
pub(crate) struct Q4WeightBuf {
    pub(super) buffer: Buffer,
    /// Byte offset of the first block. Q8_0 subranges use the offset-aware GEMM path.
    pub(super) payload_offset: u64,
    // Exact no-copy buffers keep the owner here. Shared GDN views retain it in Metal.
    _mmap: Option<memmap2::Mmap>,
}

impl Q4WeightBuf {
    /// Wrap a normally-allocated Metal buffer (payload at offset 0).
    pub(super) fn from_buffer(buffer: Buffer) -> Self {
        Q4WeightBuf {
            buffer,
            payload_offset: 0,
            _mmap: None,
        }
    }

    pub(super) fn gdn_q8_views(
        &self,
        split: u64,
        rows: [usize; 2],
        k: usize,
    ) -> Result<(Self, Self), String> {
        let [qkv, z] = rows;
        let invalid = "invalid GDN Q8_0 views";
        if self._mmap.is_some()
            || self.payload_offset != 0
            || qkv == 0
            || z == 0
            || k == 0
            || !k.is_multiple_of(QK8_0)
            || u32::try_from(k).is_err()
            || qkv
                .checked_add(z)
                .and_then(|n| u32::try_from(n).ok())
                .is_none()
        {
            return Err(invalid.into());
        }
        let stride = (k / QK8_0) as u64 * Q8_0_BLOCK_SIZE as u64;
        if (qkv as u64).checked_mul(stride) != Some(split)
            || (z as u64)
                .checked_mul(stride)
                .and_then(|n| split.checked_add(n))
                != Some(self.buffer.length())
        {
            return Err(invalid.into());
        }
        // Retain the same Metal allocation. The split belongs to the Z binding only.
        let qkv = Self::from_buffer(self.buffer.clone());
        let mut z = Self::from_buffer(self.buffer.clone());
        z.payload_offset = split;
        Ok((qkv, z))
    }

    pub(super) fn mmap_gdn_q4(
        device: &Device,
        path: &std::path::Path,
        label: &str,
        [qkv, z]: [Self; 2],
        [qkv_rows, z_rows]: [usize; 2],
        k: usize,
    ) -> Result<[Self; 3], String> {
        let rows = qkv_rows.checked_add(z_rows).ok_or("GDN Q4 row overflow")?;
        let shape = [rows, k];
        if qkv_rows != 0 && z_rows != 0 && k != 0 && k.is_multiple_of(QK4_0) {
            let (base, mmap, _blocks_checked) = checked_q4_mapping(path, &shape)?;
            // Use the checked file extent, never the last VM page's padding.
            let stride = (k / QK4_0) * Q4_0_BLOCK_SIZE;
            let invalid = "invalid GDN Q4 views";
            let split = qkv_rows
                .checked_mul(stride)
                .and_then(|n| (base as usize).checked_add(n))
                .ok_or(invalid)?;
            let end = z_rows
                .checked_mul(stride)
                .and_then(|n| split.checked_add(n))
                .ok_or(invalid)?;
            if !base.is_multiple_of(4)
                || !split.is_multiple_of(4)
                || end != mmap.len()
                || qkv.buffer.length().checked_sub(qkv.payload_offset) != Some(split as u64 - base)
                || z.buffer.length().checked_sub(z.payload_offset) != Some((end - split) as u64)
            {
                return Err(invalid.into());
            }
            // The originals have already passed their own shape and block checks.
            // Keep the mapping through the last Metal reference to any of the three bindings.
            if let Ok(buffer) =
                lattice_metal_runtime::wrap_mapped(device, std::sync::Arc::new(mmap), 0, label)
            {
                let view = |payload_offset| Self {
                    buffer: buffer.clone(),
                    payload_offset,
                    _mmap: None,
                };
                return Ok([view(base), view(split as u64), view(base)]);
            }
        }
        // A page-rounded registration can exceed a device limit even when the exact file fits.
        Ok([qkv, z, mmap_q4_weight(device, path, label, &shape)?])
    }

    /// Wrap a no-copy Metal buffer backed by `mmap` with a non-zero payload offset.
    ///
    /// The GPU is the only thing that will ever read these bytes, so the
    /// caller must present the [`Q4BlocksChecked`](lattice_weights::q4_weights::Q4BlocksChecked) witness that
    /// `open_and_mmap_q4_file` issues for an eagerly checked mapping.
    /// A caller that deferred the block check has no witness to pass and
    /// cannot reach this constructor without visibly unwrapping a `None`.
    fn from_mmap(
        buffer: Buffer,
        payload_offset: u64,
        mmap: memmap2::Mmap,
        _blocks_checked: Q4BlocksChecked,
    ) -> Self {
        Q4WeightBuf {
            buffer,
            payload_offset,
            _mmap: Some(mmap),
        }
    }
}

fn checked_q4_mapping(
    path: &std::path::Path,
    expected_shape: &[usize],
) -> Result<(u64, memmap2::Mmap, Q4BlocksChecked), String> {
    use lattice_weights::q4_weights::{Q4BlockCheck, open_and_mmap_q4_file};

    let tensor_name = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("native Q4 tensor");
    let (header, mmap, blocks_checked) = open_and_mmap_q4_file(
        path,
        Some(expected_shape),
        Q4BlockCheck::Now { tensor_name },
    )?;
    let blocks_checked = blocks_checked.ok_or_else(|| {
        format!(
            "{}: block metadata was not checked before no-copy GPU publication",
            path.display()
        )
    })?;
    Ok((header.payload_offset, mmap, blocks_checked))
}

/// Open `path`, mmap the whole file, and register it as a Metal no-copy
/// `StorageModeShared` buffer.  Stores the mmap owner inside the returned
/// [`Q4WeightBuf`] so the pages remain valid for the lifetime of the buffer.
///
/// This is the one Q4 load path whose bytes are never decoded on the CPU:
/// the packed nibbles stay resident in the no-copy GPU buffer and the
/// per-block scale/bias is dequantized by the Metal kernel at dispatch
/// time. There is therefore no traversal here to fold a scale/bias check
/// into, and a file with a correct header but a NaN or infinite scale
/// would otherwise load cleanly and propagate the NaN into the logits at
/// the first GEMV. The load requests [`Q4BlockCheck::Now`](lattice_weights::q4_weights::Q4BlockCheck::Now) so the check
/// happens before the buffer exists.
///
/// That costs one sequential pass over the payload, faulting in pages
/// this no-copy mapping was otherwise designed not to touch — a real cost
/// paid once per weight at load, deliberately, because the alternative is
/// admitting non-finite weights to the GPU.
///
/// # Safety invariant
/// The mmap is read-only (`MAP_PRIVATE`) and the model files must not be
/// modified while the process is running.
#[cfg(feature = "metal-gpu")]
pub(super) fn mmap_q4_weight(
    device: &Device,
    path: &std::path::Path,
    label: &str,
    expected_shape: &[usize],
) -> Result<Q4WeightBuf, String> {
    let (payload_offset, mmap, blocks_checked) = checked_q4_mapping(path, expected_shape)?;

    // The mmap pointer is page-aligned (guaranteed by the OS).  We create the Metal
    // buffer over the *whole* file so the pointer alignment requirement of
    // new_buffer_with_bytes_no_copy is satisfied.  The Q4 payload is then addressed
    // via enc.set_buffer(slot, ..., header.payload_offset) at dispatch time.
    // SAFETY: `mmap` is read-only and moves into the returned `Q4WeightBuf`, which
    // releases `buf` before the mapping.
    let buf = unsafe {
        lattice_metal_runtime::wrap_no_copy(device, mmap.as_ptr().cast(), mmap.len() as u64, label)?
    };

    Ok(Q4WeightBuf::from_mmap(
        buf,
        payload_offset,
        mmap,
        blocks_checked,
    ))
}

/// A Q3-quantized weight buffer (ADR-072 P1, #420 Stage 2), paired with the
/// byte offset within `buffer` where the Q3 block payload starts.
///
/// Restricted to MLP gate/up/down projections — see
/// [`lattice_weights::q3_weights::validate_q3_mlp_role`]. Mirrors
/// [`Q4WeightBuf`]'s buffer/offset/mmap-lifetime structure exactly; kept as
/// a separate type (not a third `Q4WeightBuf` variant) so the MLP-only
/// role restriction is enforced at construction, not by convention.
pub(crate) struct Q3WeightBuf {
    pub(super) buffer: Buffer,
    /// Byte offset of the Q3 payload within `buffer`.
    pub(super) payload_offset: u64,
    // Keeps the mmap alive as long as the Metal buffer needs the memory.
    _mmap: Option<memmap2::Mmap>,
}

impl Q3WeightBuf {
    /// Wrap a normally-allocated Metal buffer (payload at offset 0).
    ///
    /// Mirrors `Q4WeightBuf::from_buffer` for API-shape parity; unused
    /// until a non-mmap Q3 construction path (e.g. concatenated MoE-style
    /// upload) exists.
    #[allow(dead_code)]
    fn from_buffer(buffer: Buffer) -> Self {
        Q3WeightBuf {
            buffer,
            payload_offset: 0,
            _mmap: None,
        }
    }

    /// Wrap a no-copy Metal buffer backed by `mmap` with a non-zero payload offset.
    ///
    /// Exercised today only by [`mmap_q3_weight`] and its tests; live
    /// checkpoint loading does not yet route MLP tensors through it.
    fn from_mmap(buffer: Buffer, payload_offset: u64, mmap: memmap2::Mmap) -> Self {
        Q3WeightBuf {
            buffer,
            payload_offset,
            _mmap: Some(mmap),
        }
    }
}

/// Open `path`, mmap the whole file, and register it as a Metal no-copy
/// `StorageModeShared` buffer holding a Q3 tensor — mirrors [`mmap_q4_weight`].
///
/// Fails closed on two independent conditions before the mmap ever reaches
/// the GPU: `tensor_name` must name an MLP gate/up/down projection (see
/// [`lattice_weights::q3_weights::validate_q3_mlp_role`]), and the file's
/// declared header must not claim a payload larger than the file actually
/// holds (see `validate_q3_header_payload_bounds`) — the same truncation
/// hazard `mmap_q4_weight` guards against, since this path never reads the
/// payload bytes itself.
///
/// # Safety invariant
/// The mmap is read-only (`MAP_PRIVATE`) and the model files must not be
/// modified while the process is running. [`lattice_weights::mmap_trust::open_trusted_mmap_file`]
/// enforces the write-boundary half of that invariant (group/other-writable,
/// foreign ownership, a writable ancestor directory, or a permission-granting
/// extended ACL) the same way [`mmap_q4_weight`] does; same-uid mutation
/// through a second fd remains the documented residual, as for every mmap
/// site in this crate.
///
/// Not yet called from live checkpoint loading (proven end-to-end by this
/// module's `mmap_q3_weight_*` tests instead).
#[cfg(feature = "metal-gpu")]
#[allow(dead_code)]
pub(super) fn mmap_q3_weight(
    device: &Device,
    path: &std::path::Path,
    tensor_name: &str,
    label: &str,
) -> Result<Q3WeightBuf, String> {
    use lattice_weights::q3_weights::validate_q3_mlp_role;

    validate_q3_mlp_role(tensor_name).map_err(|e| e.to_string())?;

    let mut handle = lattice_weights::mmap_trust::open_trusted_mmap_file(path)?;
    let header = lattice_weights::q3_weights::read_q3_header(&mut handle)
        .map_err(|e| format!("failed to parse Q3 header {}: {e}", path.display()))?;
    let file_len = handle
        .len()
        .map_err(|e| format!("failed to stat {}: {e}", path.display()))?;
    lattice_weights::q3_weights::validate_q3_header_payload_bounds(&header, file_len, path)
        .map_err(|e| format!("failed to validate Q3 payload {}: {e}", path.display()))?;
    let mmap = lattice_weights::mmap_trust::map_and_verify_trusted(&handle)?;

    // SAFETY: `mmap` is read-only and moves into the returned `Q3WeightBuf`, which
    // releases `buf` before the mapping.
    let buf = unsafe {
        lattice_metal_runtime::wrap_no_copy(device, mmap.as_ptr().cast(), mmap.len() as u64, label)?
    };

    Ok(Q3WeightBuf::from_mmap(buf, header.payload_offset, mmap))
}

/// One session's activation scratch. The fields below may share storage across disjoint phases.
pub(crate) struct MetalQwen35Activations {
    pub(super) hidden: Buffer,      // [hidden_size]
    pub(super) residual: Buffer,    // [hidden_size]
    pub(super) attn_out: Buffer,    // [max(q_dim, hidden_size)] for attention output
    pub(super) q: Buffer,           // [2 * q_dim] for Q+gate interleaved from q_proj
    pub(super) q_separated: Buffer, // [q_dim] Q after scatter
    pub(super) gate_z: Buffer,      // [q_dim] gate after scatter
    pub(super) k: Buffer,           // [kv_dim]
    pub(super) v: Buffer,           // [kv_dim]
    pub(super) gate: Buffer, // Dense decode packs gate||up into two rows. Prefill uses one per token.
    pub(super) up: Buffer,   // Separate up rows for batched prefill and verification.
    pub(super) ffn_out: Buffer, // [hidden_size]
    // GDN projection buffers
    pub(super) gdn_qkv: Buffer, // [qkv_dim]  — used by batch/prefill and CPU paths
    pub(super) gdn_z: Buffer,   // [output_dim] — used by batch/prefill and CPU paths
    pub(super) gdn_qkvz: Buffer, // [qkv_dim+output_dim] — decode-only fused projection scratch
    pub(super) gdn_key_scratch: Buffer, // [num_key_heads*(2*key_dim+1) + num_value_heads*2] — H3 split key/value scratch
    pub(super) gdn_raw_out: Buffer,     // [output_dim] — H1 raw recurrence output before norm+SiLU
    pub(super) gdn_chunk: Option<GdnChunkScratch>,
    pub(super) logits: Buffer, // [vocab_size]
    // Top-k compact readback buffers (zero-initialized; sized for MAX_TOP_K=256).
    pub(super) topk_scratch_a: Buffer, // [first_pass_groups * MAX_TOP_K] TopKCandidate pairs
    pub(super) topk_scratch_b: Buffer, // same — ping-pong merge target
    // Flash decode partitioned path (H3): [max_partitions * num_q_heads * (head_dim+2)] f32
    pub(super) attn_partials: Buffer,
    // MTP: pre-final hidden state (before final RMSNorm) for the last processed token.
    // The draft head applies the final norm to it on the CPU on unrotated
    // checkpoints (`MtpHiddenTap`), so this buffer stays pre-norm.
    pub(super) pre_final_hidden: Buffer, // [hidden_size]
    // Pooled-embedding capture: the last processed token's hidden state
    // AFTER the final RMSNorm. Deliberately a separate buffer from
    // `pre_final_hidden` above rather than a reuse: the two hold the same
    // token at different points in the network, they differ by the norm's
    // rescale, and a name that reads plausibly for both is how a caller
    // ends up with numbers from the wrong layer. See
    // `encode_capture_final_hidden`.
    pub(super) final_hidden: Buffer, // [hidden_size]
    // MTP: logits for all K verified tokens (K <= MTP_VERIFY_MAX_TOKENS).
    pub(super) verify_logits: Buffer, // [MTP_VERIFY_MAX_TOKENS * vocab_size]
}

impl MetalQwen35Activations {
    pub(super) fn new(
        device: &Device,
        cfg: &Qwen35Config,
        max_cache_len: usize,
        bp: usize,
    ) -> Self {
        let hidden = cfg.hidden_size;
        let q_dim = cfg.full_q_dim();
        let kv_dim = cfg.full_kv_dim();
        let qkv_dim = cfg.linear_qkv_dim();
        let output_dim = cfg.linear_output_dim();
        let inter = cfg.intermediate_size;
        let gate = make_zero_buffer(device, bp.max(2) * inter, "act_gate");
        let up = make_zero_buffer(device, bp * inter, "act_up");
        // The MLP only writes gate/up after consuming the attention result.
        // Match the largest views first so smaller ones can use any remaining slot.
        let (projection, z, q_separated) = {
            let mut free = [&gate, &up].into_iter().peekable();
            let mut scratch = |width: usize, label: &str| {
                let n = bp * width;
                free.next_if(|b| b.length() / 4 >= n as u64)
                    .cloned()
                    .unwrap_or_else(|| make_zero_buffer(device, n, label))
            };
            // Attention writes its result after Q scatter or the last QKV history read.
            (
                scratch((2 * q_dim).max(qkv_dim).max(hidden), "act_projection"),
                scratch(q_dim.max(output_dim), "act_z"),
                scratch(q_dim, "act_q"),
            )
        };
        Self {
            hidden: make_zero_buffer(device, bp * hidden, "act_hidden"),
            residual: make_zero_buffer(device, bp * hidden, "act_residual"),
            attn_out: projection.clone(),
            q: projection.clone(),
            q_separated,
            gate_z: z.clone(),
            k: make_zero_buffer(device, bp * kv_dim, "act_k"),
            v: make_zero_buffer(device, bp * kv_dim, "act_v"),
            gate,
            // O is consumed before up, which the activation consumes before down.
            // The projection scratch can borrow gate, never up.
            ffn_out: if hidden <= inter {
                up.clone()
            } else {
                make_zero_buffer(device, bp * hidden, "act_ffn_out")
            },
            up,
            gdn_qkv: projection,
            gdn_z: z,
            gdn_qkvz: make_zero_buffer(device, qkv_dim + output_dim, "act_gdn_qkvz"),
            gdn_key_scratch: make_zero_buffer(
                device,
                cfg.linear_num_key_heads * (2 * cfg.linear_key_head_dim + 1)
                    + cfg.linear_num_value_heads() * 2,
                "act_gdn_key_scratch",
            ),
            gdn_raw_out: make_zero_buffer(device, output_dim, "act_gdn_raw_out"),
            // The scan can be toggled after upload. Only geometry rules it out for good.
            gdn_chunk: MetalQwen35State::supports_gdn_chunked_prefill(cfg).then(|| {
                let num_chunks = bp.div_ceil(GDN_CHUNK_SIZE);
                let num_vh = cfg.linear_num_value_heads();
                let kd = cfg.linear_key_head_dim;
                let vd = cfg.linear_value_head_dim;
                let chunk_rows = num_chunks * num_vh * GDN_CHUNK_SIZE;
                let c2 = num_chunks * num_vh * GDN_CHUNK_SIZE * GDN_CHUNK_SIZE;
                GdnChunkScratch {
                    q: make_zero_buffer(device, chunk_rows * kd, "gdn_chunk_q"),
                    k: make_zero_buffer(device, chunk_rows * kd, "gdn_chunk_k"),
                    v: make_zero_buffer(device, chunk_rows * vd, "gdn_chunk_v"),
                    beta_log_alpha: make_zero_buffer(device, chunk_rows * 2, "gdn_chunk_bla"),
                    gamma: make_zero_buffer(device, chunk_rows, "gdn_chunk_gamma"),
                    gamma_end: make_zero_buffer(device, num_chunks * num_vh, "gdn_chunk_gamma_end"),
                    qk_l: make_zero_buffer(device, c2, "gdn_chunk_qkl"),
                    w: make_zero_buffer(device, chunk_rows * kd, "gdn_chunk_w"),
                    u: make_zero_buffer(device, chunk_rows * vd, "gdn_chunk_u"),
                    r: make_zero_buffer(device, chunk_rows * vd, "gdn_chunk_r"),
                    k_right: make_zero_buffer(device, chunk_rows * kd, "gdn_chunk_k_right"),
                    raw_out: make_zero_buffer(device, bp * output_dim, "gdn_chunk_raw_out"),
                }
            }),
            // This `[vocab_size]` buffer is allocated
            // once per session and reused for both the compact and exact
            // routes, so a compact-only generation still carries it. Issue
            // #171's threadgroup-reduction claim is about *dispatch*, not
            // this allocation: the compact greedy/top-k path (see
            // `use_compact` in `generate_streaming`/`generate_cache_aware`)
            // never issues the full-logit GEMV or reads/writes this buffer
            // per token, so no per-token full-logit materialization or
            // readback happens on that path. Making the allocation itself
            // lazy/optional is a separate, larger session-layout change
            // (this buffer backs the exact fallback used by grammar,
            // repetition penalty, and non-compact sampling) and is left as
            // follow-up rather than attempted under this round's scope.
            logits: make_zero_buffer(device, cfg.vocab_size, "act_logits"),
            topk_scratch_a: {
                let groups = cfg.vocab_size.div_ceil(1024);
                make_zero_byte_buffer(device, groups * 256 * 8, "topk_scratch_a")
            },
            topk_scratch_b: {
                let groups = cfg.vocab_size.div_ceil(1024);
                make_zero_byte_buffer(device, groups * 256 * 8, "topk_scratch_b")
            },
            attn_partials: flash_partials(device, cfg, max_cache_len),
            pre_final_hidden: make_zero_buffer(device, hidden, "act_pre_final_hidden"),
            final_hidden: make_zero_buffer(device, hidden, "act_final_hidden"),
            verify_logits: make_zero_buffer(
                device,
                MTP_VERIFY_MAX_TOKENS * cfg.vocab_size,
                "act_verify_logits",
            ),
        }
    }
}

/// KV cache for full-attention layers stored in Metal unified memory.
pub(crate) struct MetalKvCache {
    /// `k_cache[full_layer_idx]`: flat `[max_cache_len * kv_dim]`
    pub(super) k_bufs: Vec<Buffer>,
    /// `v_cache[full_layer_idx]`: flat `[max_cache_len * kv_dim]`
    pub(super) v_bufs: Vec<Buffer>,
    /// Current number of tokens cached.
    pub(super) seq_len: usize,
    pub(super) kv_dim: usize,
    pub(super) max_cache_len: usize,
}

/// Create a Metal buffer holding f32 data in shared (unified) memory.
pub(super) fn make_buffer(device: &Device, data: &[f32], label: &str) -> Buffer {
    let byte_len = std::mem::size_of_val(data) as u64;
    let buf = device.new_buffer_with_data(
        data.as_ptr() as *const _,
        byte_len,
        MTLResourceOptions::StorageModeShared,
    );
    buf.set_label(label);
    buf
}

/// Create a Metal buffer holding f16 (half-precision) data converted from f32.
///
/// Converts each f32 element to IEEE-754 half precision at load time. The resulting
/// buffer is half the size of the f32 equivalent and is consumed by `matmul_bt_half`.
pub(super) fn make_buffer_f16(device: &Device, data: &[f32], label: &str) -> Buffer {
    let f16_data: Vec<u16> = data.iter().map(|&x| f32_to_f16(x)).collect();
    let byte_len = (f16_data.len() * std::mem::size_of::<u16>()) as u64;
    let buf = device.new_buffer_with_data(
        f16_data.as_ptr() as *const _,
        byte_len,
        MTLResourceOptions::StorageModeShared,
    );
    buf.set_label(label);
    buf
}

/// Q8_0 block: f16 scale (2 bytes) + 32 int8 values = 34 bytes.
pub(super) const QK8_0: usize = 32;
pub(super) const Q8_0_BLOCK_SIZE: usize = 2 + QK8_0;
pub(super) const QK4_0: usize = 32;
const Q4_0_BLOCK_SIZE: usize = 20;

/// Quantize a row of f32 weights to Q8_0 blocks.
///
/// # Errors
///
/// Returns `Err` if any element in `src` is non-finite (NaN or ±inf).
/// IEEE 754: `NaN > x` is always false, so a fold-max over NaN leaves
/// `amax` unchanged and the NaN is silently cast to 0 by the `clamp` below.
#[cfg(test)]
pub(super) fn quantize_row_q8_0(src: &[f32]) -> Result<Vec<u8>, String> {
    let (blocks, tail) = src.as_chunks::<QK8_0>();
    assert!(tail.is_empty());
    let mut packed = Vec::with_capacity(blocks.len() * Q8_0_BLOCK_SIZE);
    for (b, block) in blocks.iter().enumerate() {
        packed.extend_from_slice(&pack_q8_block(b, block)?);
    }
    Ok(packed)
}

#[inline]
fn pack_q8_block(b: usize, block: &[f32; QK8_0]) -> Result<[u8; Q8_0_BLOCK_SIZE], String> {
    for &v in block {
        if !v.is_finite() {
            return Err(format!(
                "Q8_0 weight block {b} contains a non-finite value ({v}); \
                     source weights must be finite"
            ));
        }
    }
    let amax = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut bytes = [0; Q8_0_BLOCK_SIZE];
    bytes[..2].copy_from_slice(&f32_to_f16(d).to_ne_bytes());
    for (value, &v) in bytes[2..].iter_mut().zip(block) {
        *value = (v * id).round().clamp(-127.0, 127.0) as i8 as u8;
    }
    Ok(bytes)
}

pub(super) fn f16_lookup(device: &Device, matrix: WeightView<'_>) -> Result<Buffer, String> {
    fn upload<T: Copy>(
        device: &Device,
        values: &[T],
        widen: impl Fn(T) -> f32,
    ) -> Result<Buffer, String> {
        use lattice_metal_runtime::upload_bytes;
        let bytes = values.len().checked_mul(2).ok_or("lookup size overflow")?;
        let label = "embed_tokens.f16";
        let half = |v| f32_to_f16(widen(v)).to_ne_bytes();
        let (blocks, tail) = values.as_chunks::<QK8_0>();
        if !tail.is_empty() {
            // An untied lookup need not fill the head's quantization blocks.
            return upload_bytes(device, bytes, label, values.iter().map(|&v| Ok(half(v))));
        }
        let chunks = blocks.iter().map(|block| {
            let mut out = [0u8; 2 * QK8_0];
            for (dest, &v) in out.chunks_exact_mut(2).zip(block) {
                dest.copy_from_slice(&half(v));
            }
            Ok(out)
        });
        upload_bytes(device, bytes, label, chunks)
    }
    match matrix {
        WeightView::F32(values) => upload(device, values, std::convert::identity),
        WeightView::Bf16(words) => {
            upload(device, words, lattice_weights::half_bits::bf16_bits_to_f32)
        }
    }
}

pub(super) fn bf16_lookup(device: &Device, blocks: &[[u16; QK8_0]]) -> Result<Buffer, String> {
    f16_lookup(device, WeightView::Bf16(blocks.as_flattened()))
}

fn bf16_blocks(
    words: &[u16],
    rows: usize,
    cols: usize,
) -> Result<(&[[u16; QK8_0]], usize), String> {
    if rows == 0
        || cols == 0
        || !cols.is_multiple_of(QK8_0)
        || rows.checked_mul(cols) != Some(words.len())
    {
        return Err("invalid Q8_0 embedding dimensions".into());
    }
    let (blocks, tail) = words.as_chunks::<QK8_0>();
    debug_assert!(tail.is_empty());
    let bytes = blocks
        .len()
        .checked_mul(Q8_0_BLOCK_SIZE)
        .ok_or("Q8_0 embedding size overflow")?;
    Ok((blocks, bytes))
}

fn bf16_head(device: &Device, blocks: &[[u16; QK8_0]], bytes: usize) -> Result<Buffer, String> {
    let chunks = blocks.iter().enumerate().map(|(b, words)| {
        pack_q8_block(b, &words.map(lattice_weights::half_bits::bf16_bits_to_f32))
    });
    lattice_metal_runtime::upload_bytes(device, bytes, "embed_tokens.q8", chunks)
}

pub(super) fn bf16_tables(
    device: &Device,
    words: &[u16],
    rows: usize,
    cols: usize,
) -> Result<(Buffer, Buffer), String> {
    let (blocks, bytes) = bf16_blocks(words, rows, cols)?;
    let lookup = bf16_lookup(device, blocks)?;
    Ok((lookup, bf16_head(device, blocks, bytes)?))
}

pub(super) fn convert_lookup(words: &mut [u16]) {
    for word in words {
        *word = f32_to_f16(lattice_weights::half_bits::bf16_bits_to_f32(*word));
    }
}

pub(super) fn owned_bf16_tables(
    device: &Device,
    mut words: Vec<u16>,
    rows: usize,
    cols: usize,
) -> Result<(EmbeddingTable, Buffer), String> {
    let (blocks, bytes) = bf16_blocks(&words, rows, cols)?;
    // Rounding the shared source to F16 first can change the Q8 output.
    let head = bf16_head(device, blocks, bytes)?;
    convert_lookup(&mut words);
    Ok((EmbeddingTable::owned_f16(words, rows, cols)?, head))
}

/// Blocks of `width` weights in `parts`, or an error when a part does not fill whole ones.
fn whole_blocks(parts: &[WeightView<'_>], width: usize, label: &str) -> Result<usize, String> {
    let mut blocks = 0;
    for len in parts.iter().map(|part| part.len()) {
        if !len.is_multiple_of(width) {
            return Err(format!(
                "{label}: {len} weights do not fill blocks of {width}"
            ));
        }
        blocks += len / width;
    }
    Ok(blocks)
}

/// Create a Metal buffer that holds `parts` one after another as Q8_0 blocks.
///
/// Each block goes into the buffer as it is made, so no f32 copy and no packed copy of a matrix
/// is allocated: once freed, blocks of that size can stay charged to the process. An error
/// counts blocks from the start of the buffer.
pub(super) fn make_buffer_q8_0(
    device: &Device,
    parts: &[WeightView<'_>],
    label: &str,
) -> Result<Buffer, String> {
    let bytes = whole_blocks(parts, QK8_0, label)? * Q8_0_BLOCK_SIZE;
    let values = parts.iter().flat_map(|part| {
        (0..part.len() / QK8_0).map(move |b| {
            let mut block = [0.0; QK8_0];
            part.copy_row_into(b, &mut block);
            block
        })
    });
    let blocks = values
        .enumerate()
        .map(|(b, block)| pack_q8_block(b, &block).map_err(|e| format!("{label}: {e}")));
    lattice_metal_runtime::upload_bytes(device, bytes, label, blocks)
}

/// [`make_buffer_q8_0`] for Q4_0 blocks, which are packed a short run at a time. An error names
/// the buffer and not the block.
pub(super) fn make_buffer_q4_0(
    device: &Device,
    parts: &[WeightView<'_>],
    label: &str,
) -> Result<Buffer, String> {
    const RUN: usize = 64;
    let bytes = whole_blocks(parts, QK4_0, label)? * Q4_0_BLOCK_SIZE;
    let runs = parts.iter().flat_map(|part| {
        let blocks = part.len() / QK4_0;
        (0..blocks).step_by(RUN).map(move |first| {
            let mut values = [0.0; RUN * QK4_0];
            let values = &mut values[..(blocks - first).min(RUN) * QK4_0];
            for (b, block) in values.chunks_exact_mut(QK4_0).enumerate() {
                part.copy_row_into(first + b, block);
            }
            quantize_row_q4_0(values).map_err(|e| format!("{label}: {e}"))
        })
    });
    lattice_metal_runtime::upload_bytes(device, bytes, label, runs)
}

pub(super) fn make_zero_buffer(device: &Device, num_floats: usize, label: &str) -> Buffer {
    let byte_len = (num_floats * std::mem::size_of::<f32>()) as u64;
    let buf = device.new_buffer(byte_len, MTLResourceOptions::StorageModeShared);
    buf.set_label(label);
    buf
}

/// Allocate a zero-initialised f16 buffer holding `num_halves` half-precision elements.
fn make_zero_buffer_f16(device: &Device, num_halves: usize, label: &str) -> Buffer {
    let byte_len = (num_halves * std::mem::size_of::<u16>()) as u64;
    let buf = device.new_buffer(byte_len, MTLResourceOptions::StorageModeShared);
    buf.set_label(label);
    buf
}

/// Allocate a zero-initialised byte buffer (not float-sized).
/// Used for top-k candidate scratch buffers whose element size is 8 bytes.
pub(super) fn make_zero_byte_buffer(device: &Device, byte_len: usize, label: &str) -> Buffer {
    let buf = device.new_buffer(byte_len as u64, MTLResourceOptions::StorageModeShared);
    buf.set_label(label);
    buf
}

/// GemmParams layout matching the MSL GemmParams struct (6 × u32 = 24 bytes).
#[repr(C)]
pub(super) struct GemmParams {
    pub(super) m: u32,
    pub(super) n: u32,
    pub(super) k: u32,
    pub(super) lda: u32,
    pub(super) ldb: u32,
    pub(super) ldc: u32,
}

pub(super) fn div_ceil(a: u64, b: u64) -> u64 {
    a.div_ceil(b)
}

/// Convert f32 to IEEE-754 half-precision (f16) stored as u16 bits.
///
/// Thin wrapper over the single always-compiled scalar encoder in
/// [`lattice_weights::half_bits`] (lattice#799) — this module used to
/// carry its own independent copy of the bit-twiddling arithmetic.
#[inline]
pub(super) fn f32_to_f16(x: f32) -> u16 {
    lattice_weights::half_bits::f32_to_f16_bits(x)
}

/// Convert f16 bits (u16) back to f32.
///
/// Used for CPU-side reads of f16 weight buffers when needed (e.g., small
/// GDN projections dispatched on CPU). Thin wrapper over
/// [`lattice_weights::half_bits::f16_bits_to_f32`] (lattice#799).
#[inline]
pub(super) fn f16_to_f32(bits: u16) -> f32 {
    lattice_weights::half_bits::f16_bits_to_f32(bits)
}

/// Convert a contiguous slice of IEEE-754 half-precision values (stored as u16 bits)
/// to f32, writing into a pre-allocated destination buffer.
///
/// Scalar `f16_to_f32` throughout. A 4-lane NEON fast path (`vcvt_f32_f16`) was
/// tried on aarch64 but requires the nightly-only `stdarch_neon_f16` feature
/// (rust-lang/rust#136306) and broke stable-toolchain builds (#568) — this runs
/// off the GPU decode hot path (one row per token embedding lookup / readback),
/// so the scalar cost is not worth the unstable dependency.
///
/// # Safety
/// - `src` must point to at least `n` contiguous, initialized u16 values.
/// - `dst` must point to at least `n` contiguous, writable f32 values.
/// - `n` may be zero (no-op).
pub(super) unsafe fn convert_f16_row(src: *const u16, dst: *mut f32, n: usize) {
    for i in 0..n {
        *dst.add(i) = f16_to_f32(*src.add(i));
    }
}

/// Read f32 slice from a Metal shared-mode buffer.
///
/// SAFETY: Buffer must be StorageModeShared with sufficient length and no
/// concurrent GPU writes (command buffer completed or not yet submitted).
pub(super) unsafe fn read_buffer(buf: &Buffer, len: usize) -> Vec<f32> {
    let ptr = buf.contents() as *const f32;
    let mut out = vec![0.0f32; len];
    std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), len);
    out
}

/// Device-side layout of one top-k candidate: `struct TopKCandidate { float logit;
/// uint token_id; }` in the shader.
///
/// Module-scoped rather than local to [`MetalQwen35State::read_topk_candidates`] so the
/// readback sites can size their transfers with `size_of::<GpuCandidate>()`. The shader
/// owns this layout, so a literal byte count at those sites would rot silently the first
/// time the shader struct changed and nothing would fail.
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct GpuCandidate {
    pub(super) logit: f32,
    pub(super) token_id: u32,
}

/// Read f32 slice from a Metal shared-mode buffer starting at a given element offset.
///
/// SAFETY: Same requirements as `read_buffer`; `offset_f32 + len` must be within bounds.
#[allow(dead_code)] // debug/calibration helper used for CPU-side readback at non-zero offsets
pub(super) unsafe fn read_buffer_offset(buf: &Buffer, offset_f32: usize, len: usize) -> Vec<f32> {
    let ptr = (buf.contents() as *const f32).add(offset_f32);
    std::slice::from_raw_parts(ptr, len).to_vec()
}

/// Read f16 data from a Metal shared-mode buffer, converting to f32.
///
/// Used for CPU-side reads of f16 weight buffers (GDN small projections).
///
/// SAFETY: Buffer must be StorageModeShared with sufficient length and no
/// concurrent GPU writes (command buffer completed or not yet submitted).
#[allow(dead_code)] // CPU-side f16 readback helper; used in debugging and future calibration paths
pub(super) unsafe fn read_buffer_f16(buf: &Buffer, len: usize) -> Vec<f32> {
    let ptr = buf.contents() as *const u16;
    let mut out = vec![0.0f32; len];
    // SAFETY: ptr has len u16 values; out.as_mut_ptr() has len f32 values.
    convert_f16_row(ptr, out.as_mut_ptr(), len);
    out
}

/// Write f32 slice into a Metal shared-mode buffer.
///
/// SAFETY: Buffer must be StorageModeShared with sufficient capacity and no
/// concurrent GPU reads (command buffer completed or not yet submitted).
pub(super) unsafe fn write_buffer(buf: &Buffer, data: &[f32]) {
    let dst = buf.contents() as *mut f32;
    std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
}

impl MetalKvCache {
    pub(super) fn new(
        device: &Device,
        num_full_layers: usize,
        kv_dim: usize,
        max_cache_len: usize,
        use_kv_f16: bool,
    ) -> Self {
        let num_elems = max_cache_len * kv_dim;
        let mut k_bufs = Vec::with_capacity(num_full_layers);
        let mut v_bufs = Vec::with_capacity(num_full_layers);
        for i in 0..num_full_layers {
            if use_kv_f16 {
                k_bufs.push(make_zero_buffer_f16(
                    device,
                    num_elems,
                    &format!("kv_k_{i}"),
                ));
                v_bufs.push(make_zero_buffer_f16(
                    device,
                    num_elems,
                    &format!("kv_v_{i}"),
                ));
            } else {
                k_bufs.push(make_zero_buffer(device, num_elems, &format!("kv_k_{i}")));
                v_bufs.push(make_zero_buffer(device, num_elems, &format!("kv_v_{i}")));
            }
        }
        let cache = Self {
            k_bufs,
            v_bufs,
            seq_len: 0,
            kv_dim,
            max_cache_len,
        };
        // ADR-064: runtime KV layout assertion (debug builds only).
        // Layout is f16 (2 bytes/elem) when use_kv_f16, f32 (4 bytes/elem) otherwise.
        #[cfg(debug_assertions)]
        if num_full_layers > 0 {
            let element_size = if use_kv_f16 { 2 } else { 4 };
            let expected_bytes = max_cache_len * kv_dim * element_size;
            let layout_name = if use_kv_f16 { "f16" } else { "f32" };
            for (i, (k, v)) in cache.k_bufs.iter().zip(cache.v_bufs.iter()).enumerate() {
                debug_assert_eq!(
                    k.length() as usize,
                    expected_bytes,
                    "KV cache K[{i}] size mismatch: expected {layout_name} layout ({expected_bytes} bytes)"
                );
                debug_assert_eq!(
                    v.length() as usize,
                    expected_bytes,
                    "KV cache V[{i}] size mismatch: expected {layout_name} layout ({expected_bytes} bytes)"
                );
            }
        }
        cache
    }

    pub(super) fn reset(&mut self) {
        self.seq_len = 0;
        // No need to zero the buffers — seq_len controls valid range.
    }
}
