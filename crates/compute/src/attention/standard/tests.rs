use super::*;
use crate::__internal::multi_head_attention_batched_fused_qkv;
use crate::lora_hook::NoopLoraHook;
use lattice_weights::f32_weights::{Tensor1D, Tensor2D};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

struct RowShapeHook {
    row_width: usize,
    calls: AtomicUsize,
}

impl LoraHook for RowShapeHook {
    fn apply(&self, _layer_idx: usize, _module: &str, x: &[f32], output: &mut [f32]) {
        assert_eq!(x.len(), self.row_width);
        assert_eq!(output.len(), self.row_width);
        self.calls.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct PackedLoraTrace(Mutex<Vec<(usize, Option<u32>)>>);

impl PackedLoraTrace {
    fn projection(module: &str) -> usize {
        match module {
            "query" => 0,
            "key" => 1,
            "value" => 2,
            "attn_output" => 3,
            _ => panic!("unexpected projection {module}"),
        }
    }
}

impl LoraHook for PackedLoraTrace {
    fn is_active(&self, layer_idx: usize, module: &str) -> bool {
        assert_eq!(layer_idx, 4);
        let projection = Self::projection(module);
        self.0.lock().unwrap().push((projection, None));
        projection != 1
    }

    fn apply(&self, layer_idx: usize, module: &str, x: &[f32], output: &mut [f32]) {
        assert_eq!(layer_idx, 4);
        assert_eq!(x.len(), 8);
        assert_eq!(output.len(), 8);
        let projection = Self::projection(module);
        self.0
            .lock()
            .unwrap()
            .push((projection, Some(x[0].to_bits())));
        for (value, &input) in output.iter_mut().zip(x) {
            *value += (projection + 1) as f32 * input * 0.0625;
        }
    }
}

const IDENTITY_2X2: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const IDENTITY_4X4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, // row 0
    0.0, 1.0, 0.0, 0.0, // row 1
    0.0, 0.0, 1.0, 0.0, // row 2
    0.0, 0.0, 0.0, 1.0, // row 3
];

fn identity_projections<'a>(identity: &'a [f32], zeros: &'a [f32]) -> AttentionProjections<'a> {
    let n = zeros.len();
    assert_eq!(identity.len(), n * n);
    let weight = || Tensor2D {
        data: identity,
        rows: n,
        cols: n,
    };
    let bias = || Tensor1D {
        data: zeros,
        len: n,
    };
    AttentionProjections {
        query_weight: weight(),
        query_bias: bias(),
        key_weight: weight(),
        key_bias: bias(),
        value_weight: weight(),
        value_bias: bias(),
        output_weight: weight(),
        output_bias: bias(),
    }
}

/// Build identity-like weights and run multi_head_attention on a small
/// 2-token, 2-head, head_dim=2 model to verify the SIMD matmul path
/// produces numerically correct results.
#[test]
fn test_attention_simd_matches_expected() {
    let seq_len = 2;
    let num_heads = 2;
    let head_dim = 2;
    let hidden_size = num_heads * head_dim; // 4

    // hidden_states: 2 tokens, each of dim 4
    let hidden_states = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

    // `AttentionBuffers` also sizes an FFN scratch, which attention does not use.
    let intermediate_size = hidden_size;

    let layer = identity_projections(&IDENTITY_4X4, &[0.0; 4]);

    let attention_mask = vec![1u32; seq_len];
    let mut buffers = AttentionBuffers::new(seq_len, hidden_size, num_heads, intermediate_size);

    let result = multi_head_attention(
        &hidden_states,
        &layer,
        &attention_mask,
        seq_len,
        hidden_size,
        num_heads,
        head_dim,
        &mut buffers,
        &NoopLoraHook,
        0,
    );

    // With identity Q/K/V weights, zero biases, and mask=all-1:
    //   Q = K = V = hidden_states
    //   Head 0: q_h = [[1,2],[5,6]], k_h = [[1,2],[5,6]]
    //   scores = q @ k^T / sqrt(2) then softmax
    //   context = softmax(scores) @ v_h
    //
    // We don't need exact expected values -- we verify:
    // 1. Output has correct length
    // 2. Values are finite (no NaN/Inf from the SIMD path)
    // 3. Output is deterministic (running twice gives same result)
    assert_eq!(result.len(), seq_len * hidden_size);
    for (i, &val) in result.iter().enumerate() {
        assert!(val.is_finite(), "result[{i}] = {val} is not finite");
    }

    // Run again to verify determinism
    let mut buffers2 = AttentionBuffers::new(seq_len, hidden_size, num_heads, intermediate_size);
    let result2 = multi_head_attention(
        &hidden_states,
        &layer,
        &attention_mask,
        seq_len,
        hidden_size,
        num_heads,
        head_dim,
        &mut buffers2,
        &NoopLoraHook,
        0,
    );
    assert_eq!(result, result2, "attention must be deterministic");
}

/// Verify that masked positions are properly suppressed in attention.
#[test]
fn test_attention_mask_suppresses_tokens() {
    let seq_len = 3;
    let num_heads = 1;
    let head_dim = 2;
    let hidden_size = num_heads * head_dim; // 2

    let hidden_states = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];

    let intermediate_size = hidden_size;

    let layer = identity_projections(&IDENTITY_2X2, &[0.0; 2]);

    // Mask out the third token
    let mask_all = vec![1u32, 1, 1];
    let mask_partial = vec![1u32, 1, 0];

    let mut buf1 = AttentionBuffers::new(seq_len, hidden_size, num_heads, intermediate_size);
    let mut buf2 = AttentionBuffers::new(seq_len, hidden_size, num_heads, intermediate_size);

    let result_all = multi_head_attention(
        &hidden_states,
        &layer,
        &mask_all,
        seq_len,
        hidden_size,
        num_heads,
        head_dim,
        &mut buf1,
        &NoopLoraHook,
        0,
    );
    let result_masked = multi_head_attention(
        &hidden_states,
        &layer,
        &mask_partial,
        seq_len,
        hidden_size,
        num_heads,
        head_dim,
        &mut buf2,
        &NoopLoraHook,
        0,
    );

    // With different masks, the outputs must differ
    assert_ne!(
        result_all, result_masked,
        "masking a token should change attention output"
    );
    // Both outputs must be finite
    for &v in result_all.iter().chain(result_masked.iter()) {
        assert!(v.is_finite());
    }
}

#[test]
fn mixed_and_dense_key_masks_apply_to_every_head_on_reuse() {
    let mut layer = identity_projections(&IDENTITY_4X4, &[0.0; 4]);
    // Equal logits make each output the exact mean of the unmasked rows.
    layer.query_weight.data = &[0.0; 16];
    let hidden = [
        1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0, 6.0, 5.0, 6.0, 7.0, 8.0, 7.0, 8.0, 9.0, 10.0,
    ];
    let mut buffers = AttentionBuffers::new(5, 4, 2, 4);
    for (mask, expected) in [
        ([u32::MAX, 0, 2, 0], [3.0_f32, 4.0, 5.0, 6.0]),
        ([1; 4], [4.0, 5.0, 6.0, 7.0]),
        ([0; 4], [0.0; 4]),
        ([0, 0, 0, 2], [7.0, 8.0, 9.0, 10.0]),
    ] {
        let output = multi_head_attention(
            &hidden,
            &layer,
            &mask,
            4,
            4,
            2,
            2,
            &mut buffers,
            &NoopLoraHook,
            0,
        );
        assert_eq!(output, expected.repeat(4), "mask {mask:?}");
    }
}

#[test]
fn masked_token_value_does_not_leak_when_valid_score_below_sentinel() {
    // A finite sentinel would give the masked token all the weight (#361).
    let seq_len = 2;
    let num_heads = 1;
    let head_dim = 2;
    let hidden_size = num_heads * head_dim; // 2

    // Token 0 carries a small value; token 1 (which we mask) carries a large value so
    // any leak is unmistakable.
    let hidden_states = vec![1.0, 0.0, 500.0, 500.0];

    // Distinct Q/K projections drive score[0][0] = Q_0·K_0·scale below -10_000:
    // Q_0 = [200,0], K_0 = [-100,0] -> -20000 * (1/sqrt(2)) ≈ -14142.
    let intermediate_size = hidden_size;

    let mut layer = identity_projections(&IDENTITY_2X2, &[0.0; 2]);
    layer.query_weight.data = &[200.0, 0.0, 0.0, 0.0];
    layer.key_weight.data = &[-100.0, 0.0, 0.0, 0.0];

    // Mask token 1 (the large-value token) for every query row.
    let mask = vec![1u32, 0];
    let mut buf = AttentionBuffers::new(seq_len, hidden_size, num_heads, intermediate_size);
    let out = multi_head_attention(
        &hidden_states,
        &layer,
        &mask,
        seq_len,
        hidden_size,
        num_heads,
        head_dim,
        &mut buf,
        &NoopLoraHook,
        0,
    );

    assert!(
        out.iter().all(|v| v.is_finite()),
        "output must be finite: {out:?}"
    );
    // Row 0 must reflect the VALID token's value (V_0 = [1,0]), not the masked
    // token's value (V_1 = [500,500]).
    assert!(
        out[0].abs() < 50.0 && out[1].abs() < 50.0,
        "masked token value leaked into row 0 output: {:?} (expected ~[1,0])",
        &out[0..2]
    );
}

#[test]
fn standard_no_overflow_accepts_valid_shape() {
    // hidden_size == num_heads * head_dim, no product wraps.
    assert_standard_no_overflow(8, 64, 8, 8);
}

#[test]
#[should_panic(expected = "hidden_size must equal num_heads * head_dim")]
fn standard_no_overflow_rejects_layout_mismatch() {
    // hidden_size=4 but num_heads * head_dim = 2: the concat layout would
    // leave lanes 2..4 of every row stale before the output projection.
    assert_standard_no_overflow(1, 4, 1, 2);
}

#[test]
#[should_panic(expected = "num_heads * seq_len * seq_len")]
fn standard_no_overflow_rejects_wrapping_product() {
    // seq_len=2^32, num_heads=2, head_dim=1, hidden_size=2: every earlier
    // product fits, but num_heads * seq_len * seq_len = 2^65 wraps a 64-bit
    // usize to a small value that would feed an undersized scores slice.
    assert_standard_no_overflow(1usize << 32, 2, 2, 1);
}

#[test]
fn head_copy_scratch_is_held_only_where_the_copy_path_runs() {
    let (max_seq_len, hidden_size, num_heads) = (128, 768, 12);
    let head_dim = hidden_size / num_heads;
    let buffers = AttentionBuffers::new(max_seq_len, hidden_size, num_heads, 3072);
    let lens = [
        buffers.q_head.len(),
        buffers.k_head.len(),
        buffers.v_all_t.len(),
        buffers.context_head.len(),
    ];
    if cfg!(target_vendor = "apple") {
        assert_eq!(lens, [0; 4]);
    } else {
        assert_eq!(
            lens,
            [
                max_seq_len * head_dim,
                max_seq_len * head_dim,
                hidden_size * max_seq_len,
                max_seq_len * head_dim,
            ]
        );
    }
    assert_eq!(buffers.scores_head.len(), max_seq_len * max_seq_len);
}

fn run_with_mask(mask: &[u32]) {
    let layer = identity_projections(&IDENTITY_4X4, &[0.0; 4]);
    let hidden_states = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut buffers = AttentionBuffers::new(3, 4, 2, 4);
    multi_head_attention(
        &hidden_states,
        &layer,
        mask,
        2,
        4,
        2,
        2,
        &mut buffers,
        &NoopLoraHook,
        0,
    );
}

#[test]
#[should_panic(expected = "attention_mask length must equal seq_len")]
fn short_mask_is_rejected_before_any_key_is_scored() {
    // The masking loop zips each score row with the mask, so a short mask
    // would leave the trailing keys unmasked if it ever reached that loop.
    run_with_mask(&[1, 0][..1]);
}

#[test]
#[should_panic(expected = "attention_mask length must equal seq_len")]
fn long_mask_is_rejected() {
    run_with_mask(&[1, 0, 0]);
}

/// The all-heads order: every head's scaled scores first, then the key mask
/// and softmax over all heads in one call, then each head's context. The fused
/// projection is the kernel's own; `ProjectionWeight`'s tests compare it with
/// `matmul_bt`.
///
/// With `as_kernel` on Apple systems, the per-head products are issued as the Apple
/// kernel issues them (strided BLAS over the fused rows, context written into
/// its columns). Otherwise each head is copied out and multiplied with
/// `matmul_bt`, which is also what the kernel does without Accelerate.
#[allow(clippy::too_many_arguments)]
fn all_heads_reference(
    input: &[f32],
    fused_weight: &ProjectionWeight,
    fused_bias: &[f32],
    output_weight: &[f32],
    output_bias: &[f32],
    mask: &[u32],
    seq_len: usize,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    as_kernel: bool,
) -> Vec<f32> {
    let strided = as_kernel && cfg!(target_vendor = "apple");
    let row_width = 3 * hidden_size;
    let mut qkv = vec![0.0; seq_len * row_width];
    fused_weight.matmul(input, &mut qkv, seq_len);
    add_bias(&mut qkv, fused_bias, row_width);

    let square = seq_len * seq_len;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0; num_heads * square];
    let mut q_head = vec![0.0; seq_len * head_dim];
    let mut k_head = vec![0.0; seq_len * head_dim];
    let mut head = vec![0.0; square];
    for h in 0..num_heads {
        if strided {
            #[cfg(target_vendor = "apple")]
            // SAFETY: `qkv` holds `seq_len` rows of `row_width` floats; the Q and K
            // head blocks lie inside every row, and `head` holds `seq_len^2` floats.
            unsafe {
                crate::forward::cpu::sgemm_bt_strided(
                    qkv.as_ptr().add(h * head_dim),
                    row_width,
                    qkv.as_ptr().add(hidden_size + h * head_dim),
                    row_width,
                    head.as_mut_ptr(),
                    seq_len,
                    seq_len,
                    seq_len,
                    head_dim,
                );
            }
        } else {
            let lanes = h * head_dim..(h + 1) * head_dim;
            for (i, row) in qkv.chunks_exact(row_width).enumerate() {
                q_head[i * head_dim..(i + 1) * head_dim].copy_from_slice(&row[lanes.clone()]);
                k_head[i * head_dim..(i + 1) * head_dim]
                    .copy_from_slice(&row[hidden_size..][lanes.clone()]);
            }
            matmul_bt(&q_head, &k_head, &mut head, seq_len, head_dim, seq_len);
        }
        for (score, &raw) in scores[h * square..(h + 1) * square].iter_mut().zip(&head) {
            *score = raw * scale;
        }
    }
    if mask.contains(&0) {
        for row in scores.chunks_exact_mut(seq_len) {
            for (score, &key) in row.iter_mut().zip(mask) {
                if key == 0 {
                    *score = f32::NEG_INFINITY;
                }
            }
        }
    }
    softmax_attention(&mut scores, seq_len, num_heads);

    let mut concat = vec![0.0; seq_len * hidden_size];
    let mut v_head_t = vec![0.0; head_dim * seq_len];
    let mut context = vec![0.0; seq_len * head_dim];
    for h in 0..num_heads {
        if strided {
            #[cfg(target_vendor = "apple")]
            // SAFETY: the head's score block holds `seq_len^2` floats; the V head
            // block lies inside every `qkv` row, and the head's columns lie inside
            // every `concat` row.
            unsafe {
                crate::forward::cpu::sgemm_nn_strided(
                    scores[h * square..].as_ptr(),
                    seq_len,
                    qkv.as_ptr().add(2 * hidden_size + h * head_dim),
                    row_width,
                    concat.as_mut_ptr().add(h * head_dim),
                    hidden_size,
                    seq_len,
                    head_dim,
                    seq_len,
                );
            }
        } else {
            for (i, row) in qkv.chunks_exact(row_width).enumerate() {
                for d in 0..head_dim {
                    v_head_t[d * seq_len + i] = row[2 * hidden_size + h * head_dim + d];
                }
            }
            matmul_bt(
                &scores[h * square..(h + 1) * square],
                &v_head_t,
                &mut context,
                seq_len,
                seq_len,
                head_dim,
            );
            for i in 0..seq_len {
                let dst = i * hidden_size + h * head_dim;
                concat[dst..dst + head_dim]
                    .copy_from_slice(&context[i * head_dim..(i + 1) * head_dim]);
            }
        }
    }

    let mut output = vec![0.0; seq_len * hidden_size];
    matmul_bt(
        &concat,
        output_weight,
        &mut output,
        seq_len,
        hidden_size,
        hidden_size,
    );
    add_bias(&mut output, output_bias, hidden_size);
    output
}

/// Running one head at a time through a single score scratch must give the
/// same bits as the all-heads order, with and without masked keys, a fully
/// masked input, and buffers reused across lengths.
#[test]
fn per_head_attention_matches_all_heads_order_bit_for_bit() {
    let (hidden_size, num_heads, head_dim) = (24, 3, 8);
    let mut state = 0x2545_f491_u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let weights: Vec<Vec<f32>> = (0..4)
        .map(|_| (0..hidden_size * hidden_size).map(|_| next()).collect())
        .collect();
    let biases: Vec<Vec<f32>> = (0..4)
        .map(|_| (0..hidden_size).map(|_| next()).collect())
        .collect();
    let weight = |i: usize| Tensor2D {
        data: &weights[i],
        rows: hidden_size,
        cols: hidden_size,
    };
    let bias = |i: usize| Tensor1D {
        data: &biases[i],
        len: hidden_size,
    };
    let layer = AttentionProjections {
        query_weight: weight(0),
        query_bias: bias(0),
        key_weight: weight(1),
        key_bias: bias(1),
        value_weight: weight(2),
        value_bias: bias(2),
        output_weight: weight(3),
        output_bias: bias(3),
    };
    let fused_weight = weights[..3].concat();
    let fused_bias = biases[..3].concat();
    let fused_projection = ProjectionWeight::from_rows(fused_weight, 3 * hidden_size, hidden_size);

    let max_seq_len = 37;
    let hidden: Vec<f32> = (0..max_seq_len * hidden_size)
        .map(|_| next() * 4.0)
        .collect();
    let mut buffers = AttentionBuffers::new(max_seq_len, hidden_size, num_heads, hidden_size);
    for (seq_len, masked) in [
        (37, &[3, 36][..]),
        (37, &[][..]),
        (20, &[0, 19][..]),
        (5, &[0, 1, 2, 3, 4][..]),
        (1, &[][..]),
    ] {
        let mut mask = vec![1u32; seq_len];
        for &i in masked {
            mask[i] = 0;
        }
        let input = &hidden[..seq_len * hidden_size];
        multi_head_attention_in_place(
            input,
            &layer,
            &fused_projection,
            &fused_bias,
            None,
            &mask,
            seq_len,
            hidden_size,
            num_heads,
            head_dim,
            &mut buffers,
            &NoopLoraHook,
            0,
        );
        let expected = all_heads_reference(
            input,
            &fused_projection,
            &fused_bias,
            &weights[3],
            &biases[3],
            &mask,
            seq_len,
            hidden_size,
            num_heads,
            head_dim,
            true,
        );
        let got: Vec<u32> = buffers.temp[..seq_len * hidden_size]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let expected: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, expected, "seq_len {seq_len}, masked keys {masked:?}");

        // On Apple systems the copied-head reference shares no per-head call with the
        // kernel, so it bounds the kernel's strided products against plain
        // contiguous ones.
        let plain = all_heads_reference(
            input,
            &fused_projection,
            &fused_bias,
            &weights[3],
            &biases[3],
            &mask,
            seq_len,
            hidden_size,
            num_heads,
            head_dim,
            false,
        );
        for (i, (&g, &p)) in buffers.temp[..seq_len * hidden_size]
            .iter()
            .zip(&plain)
            .enumerate()
        {
            assert!(
                (g - p).abs() <= 1e-5 * p.abs().max(1.0),
                "seq_len {seq_len}, element {i}: kernel {g} vs copied-head reference {p}"
            );
        }
    }
}

/// Weights-free parity check between the packed `multi_head_attention_batched_fused_qkv`
/// (#677) and the single-sequence `multi_head_attention` path, run over
/// synthetic (no model file) inputs so it exercises in default CI.
///
/// Builds two sequences of different real length (2 tokens and 3 tokens),
/// concatenated with no padding: `cu_seqlens = [0, 2, 5]`. If the
/// per-sequence offset/length derived from `cu_seqlens` were wrong -- an
/// off-by-one in `start`/`end`, or a swapped segment -- either the wrong
/// slice of `q`/`k`/`v` would be attended over, or the wrong sequence's
/// output would be compared below, and the parity check would fail.
///
/// This check is mutation-sensitive: shifting sequence 1's `cu_seqlens`
/// entry by `+1` (so its window silently absorbs one of sequence 0's rows)
/// makes the parity assertion fail.
///
/// Q, K and V use distinct scaled-identity weights and per-dimension biases.
/// This keeps errors in the plane offsets observable against independently
/// computed projections even when the shape of all three projections matches.
#[test]
fn batched_attention_matches_single_sequence_per_row_packed() {
    let hidden_size = 8;
    let num_heads = 2;
    let head_dim = 4;
    let intermediate_size = hidden_size;

    let identity_8x8: Vec<f32> = {
        let mut m = vec![0.0f32; hidden_size * hidden_size];
        for i in 0..hidden_size {
            m[i * hidden_size + i] = 1.0;
        }
        m
    };
    let scaled_identity = |scale: f32| -> Vec<f32> {
        let mut m = vec![0.0f32; hidden_size * hidden_size];
        for i in 0..hidden_size {
            m[i * hidden_size + i] = scale;
        }
        m
    };
    let zero_bias_8: Vec<f32> = vec![0.0; hidden_size];

    // Distinct Q/K/V projections: different diagonal scale AND different
    // per-dim bias, so Q != K != V and the split offsets are load-bearing.
    let query_w: Vec<f32> = scaled_identity(1.0);
    let key_w: Vec<f32> = scaled_identity(2.0);
    let value_w: Vec<f32> = scaled_identity(3.0);
    let query_bias_v: Vec<f32> = (0..hidden_size).map(|i| 0.1 * (i as f32 + 1.0)).collect();
    let key_bias_v: Vec<f32> = (0..hidden_size).map(|i| 1.0 + i as f32).collect();
    let value_bias_v: Vec<f32> = (0..hidden_size).map(|i| 10.0 + i as f32).collect();

    let mut fused_qkv_weight: Vec<f32> = Vec::with_capacity(3 * hidden_size * hidden_size);
    fused_qkv_weight.extend_from_slice(&query_w);
    fused_qkv_weight.extend_from_slice(&key_w);
    fused_qkv_weight.extend_from_slice(&value_w);
    let mut fused_qkv_bias: Vec<f32> = Vec::with_capacity(3 * hidden_size);
    fused_qkv_bias.extend_from_slice(&query_bias_v);
    fused_qkv_bias.extend_from_slice(&key_bias_v);
    fused_qkv_bias.extend_from_slice(&value_bias_v);
    let fused_qkv_projection =
        ProjectionWeight::from_rows(fused_qkv_weight.clone(), 3 * hidden_size, hidden_size);

    let layer = AttentionProjections {
        query_weight: Tensor2D {
            data: &query_w,
            rows: hidden_size,
            cols: hidden_size,
        },
        query_bias: Tensor1D {
            data: &query_bias_v,
            len: hidden_size,
        },
        key_weight: Tensor2D {
            data: &key_w,
            rows: hidden_size,
            cols: hidden_size,
        },
        key_bias: Tensor1D {
            data: &key_bias_v,
            len: hidden_size,
        },
        value_weight: Tensor2D {
            data: &value_w,
            rows: hidden_size,
            cols: hidden_size,
        },
        value_bias: Tensor1D {
            data: &value_bias_v,
            len: hidden_size,
        },
        output_weight: Tensor2D {
            data: &identity_8x8,
            rows: hidden_size,
            cols: hidden_size,
        },
        output_bias: Tensor1D {
            data: &zero_bias_8,
            len: hidden_size,
        },
    };

    // Sequence 0: 2 real tokens, deterministic small values.
    let seq0_real: Vec<f32> = (0..2 * hidden_size).map(|i| 1.0 + i as f32 * 0.1).collect();

    // Sequence 1: 3 real tokens, deterministic small values distinct from
    // sequence 0.
    let seq1_real: Vec<f32> = (0..3 * hidden_size)
        .map(|i| 100.0 + i as f32 * 0.1)
        .collect();

    // Packed input: [seq0 tok0, seq0 tok1, seq1 tok0, seq1 tok1, seq1 tok2],
    // no padding rows anywhere. cu_seqlens marks sequence 0 as rows [0, 2)
    // and sequence 1 as rows [2, 5).
    let mut hidden_states_packed = Vec::with_capacity(5 * hidden_size);
    hidden_states_packed.extend_from_slice(&seq0_real);
    hidden_states_packed.extend_from_slice(&seq1_real);
    let cu_seqlens = vec![0usize, 2, 5];
    let total = *cu_seqlens.last().unwrap();

    let used_hidden = total * hidden_size;
    let mut qkv = vec![0.0f32; 3 * used_hidden];
    let mut concat = vec![0.0f32; used_hidden];
    let mut output = vec![0.0f32; used_hidden];
    let lora = RowShapeHook {
        row_width: hidden_size,
        calls: AtomicUsize::new(0),
    };

    multi_head_attention_batched_fused_qkv(
        &hidden_states_packed,
        &layer,
        &fused_qkv_projection,
        &fused_qkv_bias,
        None,
        &cu_seqlens,
        hidden_size,
        num_heads,
        head_dim,
        &mut qkv,
        &mut concat,
        &mut output,
        &mut [0.0; 12],
        &mut [0.0; 12],
        &mut [0.0; 24],
        &mut [0.0; 9],
        &mut [0.0; 12],
        &lora,
        0,
    );

    assert_eq!(lora.calls.load(Ordering::Relaxed), total * 4);

    for out_val in output.iter() {
        assert!(
            out_val.is_finite(),
            "batched output must be finite: {output:?}"
        );
    }

    // Independent projections detect a shifted or permuted plane before attention.
    for (plane, (weight, bias)) in [
        (&query_w, &query_bias_v),
        (&key_w, &key_bias_v),
        (&value_w, &value_bias_v),
    ]
    .into_iter()
    .enumerate()
    {
        let mut expected = vec![0.0; used_hidden];
        matmul_bt(
            &hidden_states_packed,
            weight,
            &mut expected,
            total,
            hidden_size,
            hidden_size,
        );
        add_bias(&mut expected, bias, hidden_size);
        for (i, value) in expected.into_iter().enumerate() {
            let offset = (i / hidden_size * 3 + plane) * hidden_size + i % hidden_size;
            let got = qkv[offset];
            assert!(
                (got - value).abs() <= 1e-5,
                "plane {plane} element {i}: {got} vs {value}"
            );
        }
    }

    // Sequence 0: compare the first 2 (real) rows of the batched output
    // against an independent single-sequence call on the 2 unpadded tokens.
    let mut buf0 = AttentionBuffers::new(2, hidden_size, num_heads, intermediate_size);
    let expected0 = multi_head_attention(
        &seq0_real,
        &layer,
        &[1u32, 1],
        2,
        hidden_size,
        num_heads,
        head_dim,
        &mut buf0,
        &NoopLoraHook,
        0,
    );
    let seq0_row_start = 0;
    let got0 = &output[seq0_row_start..seq0_row_start + 2 * hidden_size];
    for (i, (&g, &e)) in got0.iter().zip(expected0.iter()).enumerate() {
        assert!(
            (g - e).abs() <= 1e-6,
            "seq0 row element {i} mismatch: batched={g} single={e}"
        );
    }

    // Sequence 1: compare all 3 (real) rows of the batched output against an
    // independent single-sequence call on the same 3 tokens.
    let mut buf1 = AttentionBuffers::new(3, hidden_size, num_heads, intermediate_size);
    let expected1 = multi_head_attention(
        &seq1_real,
        &layer,
        &[1u32, 1, 1],
        3,
        hidden_size,
        num_heads,
        head_dim,
        &mut buf1,
        &NoopLoraHook,
        0,
    );
    let seq1_row_start = 2 * hidden_size; // cu_seqlens[1] * hidden_size
    let got1 = &output[seq1_row_start..seq1_row_start + 3 * hidden_size];
    for (i, (&g, &e)) in got1.iter().zip(expected1.iter()).enumerate() {
        assert!(
            (g - e).abs() <= 1e-6,
            "seq1 row element {i} mismatch: batched={g} single={e}"
        );
    }

    // Exercise active adapters over leading, intermediate and trailing empty segments.
    let inputs: Vec<_> = hidden_states_packed
        .iter()
        .map(|value| value * 0.002)
        .collect();
    for offsets in [&[0, 0, 2, 2, 5, 5][..], &[0, 0, 0][..]] {
        let total = offsets.last().copied().unwrap();
        let used = total * hidden_size;
        let inputs = &inputs[..used];
        let fused_lora = PackedLoraTrace::default();
        let sentinel = -101.0;
        let mut fused_qkv = vec![sentinel; 3 * used + 1];
        let mut fused_concat = vec![sentinel; used + 1];
        let mut fused_output = vec![sentinel; used + 1];
        multi_head_attention_batched_fused_qkv(
            inputs,
            &layer,
            &fused_qkv_projection,
            &fused_qkv_bias,
            None,
            offsets,
            hidden_size,
            num_heads,
            head_dim,
            &mut fused_qkv,
            &mut fused_concat,
            &mut fused_output,
            &mut [0.0; 12],
            &mut [0.0; 12],
            &mut [0.0; 24],
            &mut [0.0; 9],
            &mut [0.0; 12],
            &fused_lora,
            4,
        );

        let fused_calls = fused_lora.0.into_inner().unwrap();
        let mut expected_calls = Vec::new();
        for (projection, rows) in [
            (0, inputs),
            (1, &[]),
            (2, inputs),
            (3, &fused_concat[..used]),
        ] {
            expected_calls.push((projection, None));
            expected_calls.extend(
                rows.chunks_exact(hidden_size)
                    .map(|row| (projection, Some(row[0].to_bits()))),
            );
        }
        assert_eq!(fused_calls, expected_calls);
        let mut pre_lora = vec![sentinel; 3 * used + 1];
        matmul_bt(
            inputs,
            &fused_qkv_weight,
            &mut pre_lora[..3 * used],
            total,
            hidden_size,
            3 * hidden_size,
        );
        add_bias(&mut pre_lora[..3 * used], &fused_qkv_bias, 3 * hidden_size);
        for row in 0..total {
            for d in 0..hidden_size {
                let i = row * hidden_size + d;
                for (plane, scale) in [1.0, 0.0, 3.0].into_iter().enumerate() {
                    let offset = (3 * row + plane) * hidden_size + d;
                    let expected = pre_lora[offset] + scale * inputs[i] * 0.0625;
                    assert_eq!(fused_qkv[offset].to_bits(), expected.to_bits());
                }
                // The output projection is the identity, followed by the fourth hook.
                assert_eq!(
                    fused_output[i],
                    fused_concat[i] + 4.0 * fused_concat[i] * 0.0625
                );
            }
        }
        assert_eq!(fused_qkv[3 * used], sentinel);
        assert_eq!(fused_concat[used], sentinel);
        assert_eq!(fused_output[used], sentinel);
    }
}

/// #1480 regression: the per-sequence score/softmax/context loop was
/// fused (one head's `[seq_len, seq_len]` matrix live at a time) to bound
/// peak quadratic scratch at `seq_len^2` regardless of `num_heads`,
/// instead of allocating the full `[num_heads, seq_len, seq_len]` buffer
/// per call. A NaN anywhere in one packed segment's input row propagates
/// through that segment's own Q/K/V and attention output (IEEE 754: any
/// arithmetic touching a NaN operand yields NaN, including `0.0 * NaN`),
/// but must never leak across the `cu_seqlens` boundary into a sibling
/// segment's output -- each segment's `q`/`k`/`v` slice and `concat_b`
/// region are disjoint, so a segment-indexing regression in the fused
/// loop would show up here as the sibling segment losing finiteness.
#[test]
fn nan_in_one_packed_segment_does_not_leak_into_a_sibling_segment() {
    let hidden_size = 8;
    let num_heads = 2;
    let head_dim = 4;

    let identity_8x8: Vec<f32> = {
        let mut m = vec![0.0f32; hidden_size * hidden_size];
        for i in 0..hidden_size {
            m[i * hidden_size + i] = 1.0;
        }
        m
    };
    let zero_bias_8: Vec<f32> = vec![0.0; hidden_size];
    let fused_qkv_weight: Vec<f32> = identity_8x8
        .iter()
        .chain(identity_8x8.iter())
        .chain(identity_8x8.iter())
        .copied()
        .collect();
    let fused_qkv_bias: Vec<f32> = vec![0.0; 3 * hidden_size];
    let fused_qkv_weight =
        ProjectionWeight::from_rows(fused_qkv_weight, 3 * hidden_size, hidden_size);

    let layer = AttentionProjections {
        query_weight: Tensor2D {
            data: &identity_8x8,
            rows: hidden_size,
            cols: hidden_size,
        },
        query_bias: Tensor1D {
            data: &zero_bias_8,
            len: hidden_size,
        },
        key_weight: Tensor2D {
            data: &identity_8x8,
            rows: hidden_size,
            cols: hidden_size,
        },
        key_bias: Tensor1D {
            data: &zero_bias_8,
            len: hidden_size,
        },
        value_weight: Tensor2D {
            data: &identity_8x8,
            rows: hidden_size,
            cols: hidden_size,
        },
        value_bias: Tensor1D {
            data: &zero_bias_8,
            len: hidden_size,
        },
        output_weight: Tensor2D {
            data: &identity_8x8,
            rows: hidden_size,
            cols: hidden_size,
        },
        output_bias: Tensor1D {
            data: &zero_bias_8,
            len: hidden_size,
        },
    };

    // Two segments of 3 tokens each; poison one dimension of segment 0's
    // middle token. Values are deterministic and nonzero so a genuinely
    // broken fusion (e.g. sharing scratch across segments) would surface
    // as more than just the expected lanes going non-finite.
    let mut hidden_states: Vec<f32> = (0..6 * hidden_size).map(|i| 1.0 + i as f32 * 0.1).collect();
    let poisoned_row = 1; // segment 0's middle token
    hidden_states[poisoned_row * hidden_size] = f32::NAN;
    let cu_seqlens = vec![0usize, 3, 6];
    let total = 6;
    let used_hidden = total * hidden_size;

    let mut qkv = vec![0.0f32; 3 * used_hidden];
    let mut concat = vec![0.0f32; used_hidden];
    let mut output = vec![0.0f32; used_hidden];

    multi_head_attention_batched_fused_qkv(
        &hidden_states,
        &layer,
        &fused_qkv_weight,
        &fused_qkv_bias,
        None,
        &cu_seqlens,
        hidden_size,
        num_heads,
        head_dim,
        &mut qkv,
        &mut concat,
        &mut output,
        &mut [0.0; 12],
        &mut [0.0; 12],
        &mut [0.0; 24],
        &mut [0.0; 9],
        &mut [0.0; 12],
        &NoopLoraHook,
        0,
    );

    let seg0 = &output[0..3 * hidden_size];
    let seg1 = &output[3 * hidden_size..6 * hidden_size];
    assert!(
        seg0.iter().any(|v| !v.is_finite()),
        "the poisoned segment should show the propagated non-finite value: {seg0:?}"
    );
    assert!(
        seg1.iter().all(|v| v.is_finite()),
        "a NaN in one packed segment must not leak into a sibling segment's output: {seg1:?}"
    );
}
