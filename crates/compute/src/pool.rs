//! BERT pooling enum and mean, last-token, CLS, and L2 pooling helpers.
use crate::forward::cpu::simd_config;
use lattice_arch::encoder::Normalization;
use lattice_inference_core::InferenceError;

/// **Stable** (provisional): pooling strategy for BERT-family encoder models.
///
/// Selects how the per-token hidden states produced by the final transformer layer
/// are reduced to a single fixed-size embedding vector.
///
/// `BertPooling::default()` is the legacy [`BertPooling::Mean`] strategy, not
/// the per-model default. BGE models use [`BertPooling::CLS`]. Use
/// [`default_bert_pooling_for_model_name`] for a name-based lookup or
/// `lattice_embed::EmbeddingModel::bert_pooling` with `lattice-embed/native`
/// for a registered model.
///
/// | Family | Strategy | Reference |
/// |--------|----------|-----------|
/// | BGE small/base/large-en-v1.5 | `CLS` | HF card: `model_output[0][:, 0]` + L2 |
/// | E5 multilingual small/base | `Mean` | HF card: masked average pooling + L2 |
/// | all-MiniLM-L6-v2 | `Mean` | sentence-transformers: mean pooling |
/// | paraphrase-multilingual-MiniLM-L12-v2 | `Mean` | sentence-transformers: mean pooling |
///
/// Qwen3-Embedding models use `last_token_pool` (decoder-style) and do not use
/// this enum — they have a separate inference path in `QwenModel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum BertPooling {
    /// Masked mean pooling (attention-mask-weighted average over all real tokens).
    ///
    /// Correct for E5 and MiniLM families.  This is the legacy default; existing
    /// BGE users who loaded models without explicit pooling selection used this path.
    #[default]
    Mean,
    /// CLS token pooling (hidden state at position 0).
    ///
    /// Correct for BGE v1.5 families.  The BGE model cards document their inference
    /// recipe as `model_output[0][:, 0]` (CLS hidden state) followed by L2 normalization.
    CLS,
}

impl BertPooling {
    /// Every variant. A match on this `#[non_exhaustive]` enum in another crate needs a
    /// wildcard arm, so it cannot fail to compile on a new variant; tests there iterate
    /// this list instead. The match below is exhaustive, so a new variant stops this crate
    /// compiling until it is listed here.
    #[doc(hidden)]
    pub const ALL: [BertPooling; 2] = {
        const fn listed(pooling: BertPooling) -> BertPooling {
            match pooling {
                BertPooling::Mean | BertPooling::CLS => pooling,
            }
        }
        [listed(BertPooling::Mean), listed(BertPooling::CLS)]
    };

    /// The lowercase name of this strategy, as recorded under `pooling` in an embedding
    /// space identity. The match is exhaustive, so a new variant needs a name before this
    /// crate compiles.
    pub const fn name(self) -> &'static str {
        match self {
            BertPooling::Mean => "mean",
            BertPooling::CLS => "cls",
        }
    }
}

/// Default BERT pooling for a served embedding model, keyed on its directory
/// or model name the same way `lattice_serve --embedding-model` identifies
/// the model it loads. BGE-family checkpoint names all contain "bge"
/// (matching every name `lattice-embed`'s `EmbeddingModel::model_id` uses for
/// its BGE variants, e.g. `"BAAI/bge-small-en-v1.5"`); every other served
/// family (E5, MiniLM) keeps [`BertPooling`]'s own mean-pooling default.
///
/// For registered `lattice-embed` models, `EmbeddingModel::bert_pooling` is the
/// authoritative per-model table. This name-based adapter mirrors its BERT
/// entries. Keep both mappings aligned when adding or changing a supported model.
/// Calling that typed table here would require an upward dependency on
/// `lattice-embed`; conversely, its stable `const fn` cannot call this non-const
/// lookup.
///
/// The cross-crate agreement test
/// `default_bert_pooling_for_model_name_matches_embedding_model_bert_pooling_table`
/// in `crates/embed/src/model/tests.rs` is enabled by `native`. It compares this
/// adapter with the typed table using the last path component of each BERT
/// model's `model_id()`.
///
/// A name this function does not recognize (does not contain `"bge"`,
/// case-insensitively) falls back to [`BertPooling::default`] (mean
/// pooling) rather than erroring, matching the E5/MiniLM families' own
/// pooling strategy.
///
/// `#[doc(hidden)]`: exported so `lattice_serve` and `lattice-embed`'s test
/// suite can call it across the crate boundary. This hides it from rustdoc
/// output only -- the item is still `pub` and reachable, and carries no
/// stability guarantee.
#[doc(hidden)]
pub fn default_bert_pooling_for_model_name(name: &str) -> BertPooling {
    if name.to_ascii_lowercase().contains("bge") {
        BertPooling::CLS
    } else {
        BertPooling::default()
    }
}

/// **Unstable**: internal pooling kernel; SIMD dispatch details may change.
///
/// Dispatches to SIMD (NEON/AVX2) when available, falls back to scalar.
pub fn mean_pool(
    hidden_states: &[f32],
    attention_mask: &[u32],
    seq_len: usize,
    hidden_size: usize,
) -> Vec<f32> {
    #[expect(
        clippy::expect_used,
        reason = "an overflowing size means a tensor shape that cannot be addressed; panicking is the intended contract for that, matching the asserts alongside"
    )]
    let expected_hidden = seq_len
        .checked_mul(hidden_size)
        .expect("invariant: seq_len * hidden_size must fit usize");
    assert_eq!(
        hidden_states.len(),
        expected_hidden,
        "hidden_states length must match seq_len * hidden_size"
    );
    assert_eq!(
        attention_mask.len(),
        seq_len,
        "attention_mask length must match seq_len"
    );

    let config = simd_config();

    #[cfg(target_arch = "aarch64")]
    {
        if config.neon_enabled {
            // SAFETY: NEON is enabled by runtime config. The assertions above
            // prove hidden_states and attention_mask cover all indexed rows.
            return unsafe { mean_pool_neon(hidden_states, attention_mask, seq_len, hidden_size) };
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if config.avx2_enabled && config.fma_enabled {
            // SAFETY: AVX2+FMA are enabled by runtime config. The assertions
            // above prove hidden_states and attention_mask cover all indexed rows.
            return unsafe { mean_pool_avx2(hidden_states, attention_mask, seq_len, hidden_size) };
        }
    }

    mean_pool_scalar(hidden_states, attention_mask, seq_len, hidden_size)
}

fn mean_pool_scalar(
    hidden_states: &[f32],
    attention_mask: &[u32],
    seq_len: usize,
    hidden_size: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; hidden_size];
    let mut count = 0u32;

    for i in 0..seq_len {
        if attention_mask[i] != 0 {
            let row = &hidden_states[i * hidden_size..(i + 1) * hidden_size];
            for (out, &value) in output.iter_mut().zip(row.iter()) {
                *out += value;
            }
            count += 1;
        }
    }

    if count > 0 {
        let inv_count = 1.0 / count as f32;
        for value in &mut output {
            *value *= inv_count;
        }
    }

    output
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
/// # Safety
///
/// Caller must ensure NEON is available, `hidden_states.len() == seq_len *
/// hidden_size`, and `attention_mask.len() == seq_len`. Pointer arithmetic is
/// bounded by those lengths; NEON loads are unaligned-safe for `f32`.
unsafe fn mean_pool_neon(
    hidden_states: &[f32],
    attention_mask: &[u32],
    seq_len: usize,
    hidden_size: usize,
) -> Vec<f32> {
    use std::arch::aarch64::*;

    let mut output = vec![0.0f32; hidden_size];
    let mut count = 0u32;
    let out_ptr = output.as_mut_ptr();
    let chunks = hidden_size / 16;

    for i in 0..seq_len {
        if attention_mask[i] == 0 {
            continue;
        }
        count += 1;
        let row_ptr = hidden_states.as_ptr().add(i * hidden_size);

        // SIMD accumulation: 4x unrolled load-add-store into `out`, 16 elements/iter
        for c in 0..chunks {
            let off = c * 16;
            let a0 = vld1q_f32(out_ptr.add(off) as *const f32);
            let b0 = vld1q_f32(row_ptr.add(off));
            vst1q_f32(out_ptr.add(off), vaddq_f32(a0, b0));

            let a1 = vld1q_f32(out_ptr.add(off + 4) as *const f32);
            let b1 = vld1q_f32(row_ptr.add(off + 4));
            vst1q_f32(out_ptr.add(off + 4), vaddq_f32(a1, b1));

            let a2 = vld1q_f32(out_ptr.add(off + 8) as *const f32);
            let b2 = vld1q_f32(row_ptr.add(off + 8));
            vst1q_f32(out_ptr.add(off + 8), vaddq_f32(a2, b2));

            let a3 = vld1q_f32(out_ptr.add(off + 12) as *const f32);
            let b3 = vld1q_f32(row_ptr.add(off + 12));
            vst1q_f32(out_ptr.add(off + 12), vaddq_f32(a3, b3));
        }

        // Handle remaining 4-element chunks
        let rem16_start = chunks * 16;
        let rem4_chunks = (hidden_size - rem16_start) / 4;
        for c in 0..rem4_chunks {
            let off = rem16_start + c * 4;
            let a = vld1q_f32(out_ptr.add(off) as *const f32);
            let b = vld1q_f32(row_ptr.add(off));
            vst1q_f32(out_ptr.add(off), vaddq_f32(a, b));
        }

        // Scalar remainder
        let rem_start = rem16_start + rem4_chunks * 4;
        for j in rem_start..hidden_size {
            *out_ptr.add(j) += *row_ptr.add(j);
        }
    }

    if count > 0 {
        let inv_count = 1.0 / count as f32;
        let vinv = vdupq_n_f32(inv_count);

        for c in 0..chunks {
            let off = c * 16;
            vst1q_f32(
                out_ptr.add(off),
                vmulq_f32(vld1q_f32(out_ptr.add(off) as *const f32), vinv),
            );
            vst1q_f32(
                out_ptr.add(off + 4),
                vmulq_f32(vld1q_f32(out_ptr.add(off + 4) as *const f32), vinv),
            );
            vst1q_f32(
                out_ptr.add(off + 8),
                vmulq_f32(vld1q_f32(out_ptr.add(off + 8) as *const f32), vinv),
            );
            vst1q_f32(
                out_ptr.add(off + 12),
                vmulq_f32(vld1q_f32(out_ptr.add(off + 12) as *const f32), vinv),
            );
        }

        let rem16_start = chunks * 16;
        let rem4_chunks = (hidden_size - rem16_start) / 4;
        for c in 0..rem4_chunks {
            let off = rem16_start + c * 4;
            vst1q_f32(
                out_ptr.add(off),
                vmulq_f32(vld1q_f32(out_ptr.add(off) as *const f32), vinv),
            );
        }

        let rem_start = rem16_start + rem4_chunks * 4;
        for j in rem_start..hidden_size {
            *out_ptr.add(j) *= inv_count;
        }
    }

    output
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
///
/// Caller must ensure AVX2+FMA are available, `hidden_states.len() == seq_len *
/// hidden_size`, and `attention_mask.len() == seq_len`. Pointer arithmetic is
/// bounded by those lengths; AVX loads use unaligned load intrinsics.
unsafe fn mean_pool_avx2(
    hidden_states: &[f32],
    attention_mask: &[u32],
    seq_len: usize,
    hidden_size: usize,
) -> Vec<f32> {
    use std::arch::x86_64::*;

    let mut output = vec![0.0f32; hidden_size];
    let mut count = 0u32;
    let out_ptr = output.as_mut_ptr();
    let chunks = hidden_size / 32;

    for i in 0..seq_len {
        if attention_mask[i] == 0 {
            continue;
        }
        count += 1;
        let row_ptr = hidden_states.as_ptr().add(i * hidden_size);

        // SIMD accumulation: 4 accumulators x 8 lanes = 32 elements/iter
        for c in 0..chunks {
            let off = c * 32;
            let a0 = _mm256_loadu_ps(out_ptr.add(off) as *const f32);
            let b0 = _mm256_loadu_ps(row_ptr.add(off));
            _mm256_storeu_ps(out_ptr.add(off), _mm256_add_ps(a0, b0));

            let a1 = _mm256_loadu_ps(out_ptr.add(off + 8) as *const f32);
            let b1 = _mm256_loadu_ps(row_ptr.add(off + 8));
            _mm256_storeu_ps(out_ptr.add(off + 8), _mm256_add_ps(a1, b1));

            let a2 = _mm256_loadu_ps(out_ptr.add(off + 16) as *const f32);
            let b2 = _mm256_loadu_ps(row_ptr.add(off + 16));
            _mm256_storeu_ps(out_ptr.add(off + 16), _mm256_add_ps(a2, b2));

            let a3 = _mm256_loadu_ps(out_ptr.add(off + 24) as *const f32);
            let b3 = _mm256_loadu_ps(row_ptr.add(off + 24));
            _mm256_storeu_ps(out_ptr.add(off + 24), _mm256_add_ps(a3, b3));
        }

        // Handle remaining 8-element chunks
        let rem32_start = chunks * 32;
        let rem8_chunks = (hidden_size - rem32_start) / 8;
        for c in 0..rem8_chunks {
            let off = rem32_start + c * 8;
            let a = _mm256_loadu_ps(out_ptr.add(off) as *const f32);
            let b = _mm256_loadu_ps(row_ptr.add(off));
            _mm256_storeu_ps(out_ptr.add(off), _mm256_add_ps(a, b));
        }

        // Scalar remainder
        let rem_start = rem32_start + rem8_chunks * 8;
        for j in rem_start..hidden_size {
            *out_ptr.add(j) += *row_ptr.add(j);
        }
    }

    if count > 0 {
        let inv_count = 1.0 / count as f32;
        let vinv = _mm256_set1_ps(inv_count);

        for c in 0..chunks {
            let off = c * 32;
            _mm256_storeu_ps(
                out_ptr.add(off),
                _mm256_mul_ps(_mm256_loadu_ps(out_ptr.add(off) as *const f32), vinv),
            );
            _mm256_storeu_ps(
                out_ptr.add(off + 8),
                _mm256_mul_ps(_mm256_loadu_ps(out_ptr.add(off + 8) as *const f32), vinv),
            );
            _mm256_storeu_ps(
                out_ptr.add(off + 16),
                _mm256_mul_ps(_mm256_loadu_ps(out_ptr.add(off + 16) as *const f32), vinv),
            );
            _mm256_storeu_ps(
                out_ptr.add(off + 24),
                _mm256_mul_ps(_mm256_loadu_ps(out_ptr.add(off + 24) as *const f32), vinv),
            );
        }

        let rem32_start = chunks * 32;
        let rem8_chunks = (hidden_size - rem32_start) / 8;
        for c in 0..rem8_chunks {
            let off = rem32_start + c * 8;
            _mm256_storeu_ps(
                out_ptr.add(off),
                _mm256_mul_ps(_mm256_loadu_ps(out_ptr.add(off) as *const f32), vinv),
            );
        }

        let rem_start = rem32_start + rem8_chunks * 8;
        for j in rem_start..hidden_size {
            *out_ptr.add(j) *= inv_count;
        }
    }

    output
}

/// **Unstable**: internal pooling kernel for decoder-only models; may be merged
/// with `mean_pool` behind a strategy enum.
///
/// Used by decoder-only embedding models (Qwen3-Embedding) where the last
/// token's representation captures the full sequence meaning.
pub fn last_token_pool(
    hidden_states: &[f32],
    attention_mask: &[u32],
    seq_len: usize,
    hidden_size: usize,
) -> Vec<f32> {
    assert!(seq_len > 0, "seq_len must be non-zero for last_token_pool");
    #[expect(
        clippy::expect_used,
        reason = "an overflowing size means a tensor shape that cannot be addressed; panicking is the intended contract for that, matching the asserts alongside"
    )]
    let expected_hidden = seq_len
        .checked_mul(hidden_size)
        .expect("invariant: seq_len * hidden_size must fit usize");
    assert_eq!(
        hidden_states.len(),
        expected_hidden,
        "hidden_states length must match seq_len * hidden_size"
    );
    assert_eq!(
        attention_mask.len(),
        seq_len,
        "attention_mask length must match seq_len"
    );

    // Find the last non-padding position.
    let last_pos = (0..seq_len)
        .rev()
        .find(|&i| attention_mask[i] != 0)
        .unwrap_or(seq_len.saturating_sub(1));

    hidden_states[last_pos * hidden_size..(last_pos + 1) * hidden_size].to_vec()
}

/// Extract the `[CLS]` token hidden state (first token) for cross-encoder scoring.
///
/// Returns a copy of `hidden_states[0..hidden_size]`.
pub fn cls_pool(hidden_states: &[f32], seq_len: usize, hidden_size: usize) -> Vec<f32> {
    assert!(seq_len > 0, "seq_len must be non-zero for cls_pool");
    #[expect(
        clippy::expect_used,
        reason = "an overflowing size means a tensor shape that cannot be addressed; panicking is the intended contract for that, matching the asserts alongside"
    )]
    let expected_hidden = seq_len
        .checked_mul(hidden_size)
        .expect("invariant: seq_len * hidden_size must fit usize");
    assert_eq!(
        hidden_states.len(),
        expected_hidden,
        "hidden_states length must match seq_len * hidden_size"
    );
    hidden_states[..hidden_size].to_vec()
}

/// Outcome of ordered L2 normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum L2Outcome {
    /// Divided by the positive L2 norm.
    Normalized,
    /// All elements were zero, or the vector was empty. No bits were changed.
    Zero,
}

/// The first non-finite input to ordered L2 normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NonFiniteElement {
    /// Zero-based position in the input slice.
    pub index: usize,
}

impl std::fmt::Display for NonFiniteElement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "non-finite element at index {}", self.index)
    }
}

impl std::error::Error for NonFiniteElement {}

/// Normalizes in place using the `l2-ordered-f64-v1` procedure.
///
/// Widen each element to binary64, square it and add it to a binary64 sum in
/// increasing index order. Take the square root in binary64. Divide each
/// original element by this norm in binary64. The quotient is rounded to
/// binary64, then converted to binary32.
///
/// A zero norm leaves the input unchanged, including the signs of zeros.
///
/// # Errors
///
/// Returns the first non-finite element's index and leaves the input unchanged.
pub fn l2_normalize_ordered(vector: &mut [f32]) -> Result<L2Outcome, NonFiniteElement> {
    let mut sum = 0.0_f64;
    for (index, &value) in vector.iter().enumerate() {
        if !value.is_finite() {
            return Err(NonFiniteElement { index });
        }
        let x = f64::from(value);
        sum += x * x;
    }
    if sum == 0.0 {
        return Ok(L2Outcome::Zero);
    }
    let norm = sum.sqrt();
    for value in vector {
        *value = (f64::from(*value) / norm) as f32;
    }
    Ok(L2Outcome::Normalized)
}

/// Normalizes a pooled embedding at its selected output width.
///
/// Uses the dispatched kernel for [`Normalization::L2`]. Models with a different
/// original kernel keep that path for their original identity.
///
/// # Errors
///
/// Fails on a non-finite input to the ordered kernel or an unknown policy.
pub fn normalize_embedding(
    vector: &mut [f32],
    policy: Normalization,
) -> Result<(), InferenceError> {
    match policy {
        Normalization::None => {}
        Normalization::L2 => l2_normalize(vector),
        Normalization::L2OrderedF64V1 => {
            l2_normalize_ordered(vector).map_err(|e| InferenceError::Inference(e.to_string()))?;
        }
        _ => {
            return Err(InferenceError::InvalidInput(format!(
                "unknown normalization {policy:?}"
            )));
        }
    }
    Ok(())
}

/// **Unstable**: internal normalization kernel; SIMD dispatch may change.
///
/// Dispatches to SIMD (NEON/AVX2) for both the dot-product norm computation
/// and the scale operation, falling back to scalar.
pub fn l2_normalize(vector: &mut [f32]) {
    let config = simd_config();

    #[cfg(target_arch = "aarch64")]
    {
        if config.neon_enabled {
            // SAFETY: NEON is enabled by runtime config. `vector` is a unique
            // mutable slice and the kernel bounds pointer arithmetic by len().
            unsafe { l2_normalize_neon(vector) };
            return;
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if config.avx2_enabled && config.fma_enabled {
            // SAFETY: AVX2+FMA are enabled by runtime config. `vector` is a
            // unique mutable slice and the kernel bounds pointer arithmetic by len().
            unsafe { l2_normalize_avx2(vector) };
            return;
        }
    }

    l2_normalize_scalar(vector);
}

fn l2_normalize_scalar(vector: &mut [f32]) {
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        let inv_norm = 1.0 / norm;
        for v in vector.iter_mut() {
            *v *= inv_norm;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
/// # Safety
///
/// Caller must ensure NEON is available. `vector` must be the only mutable
/// reference to its allocation; all loads and stores are bounded by
/// `vector.len()`.
unsafe fn l2_normalize_neon(vector: &mut [f32]) {
    use std::arch::aarch64::*;

    let n = vector.len();
    let ptr = vector.as_mut_ptr();
    let chunks = n / 16;

    // --- Compute squared norm using SIMD ---
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    for c in 0..chunks {
        let off = c * 16;
        let v0 = vld1q_f32(ptr.add(off) as *const f32);
        acc0 = vfmaq_f32(acc0, v0, v0);
        let v1 = vld1q_f32(ptr.add(off + 4) as *const f32);
        acc1 = vfmaq_f32(acc1, v1, v1);
        let v2 = vld1q_f32(ptr.add(off + 8) as *const f32);
        acc2 = vfmaq_f32(acc2, v2, v2);
        let v3 = vld1q_f32(ptr.add(off + 12) as *const f32);
        acc3 = vfmaq_f32(acc3, v3, v3);
    }

    let combined = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    let mut norm_sq = vaddvq_f32(combined);

    // Handle remaining 4-element chunks
    let rem16_start = chunks * 16;
    let rem4_chunks = (n - rem16_start) / 4;
    for c in 0..rem4_chunks {
        let off = rem16_start + c * 4;
        let v = vld1q_f32(ptr.add(off) as *const f32);
        norm_sq += vaddvq_f32(vmulq_f32(v, v));
    }

    // Scalar remainder
    let rem_start = rem16_start + rem4_chunks * 4;
    for i in rem_start..n {
        let v = *ptr.add(i);
        norm_sq += v * v;
    }

    let norm = norm_sq.sqrt();
    // Same rule as the scalar path: leave the vector unchanged unless the norm is positive.
    if norm == 0.0 || norm.is_nan() {
        return;
    }

    let inv_norm = 1.0 / norm;
    let vinv = vdupq_n_f32(inv_norm);

    // --- Scale using SIMD ---
    for c in 0..chunks {
        let off = c * 16;
        vst1q_f32(
            ptr.add(off),
            vmulq_f32(vld1q_f32(ptr.add(off) as *const f32), vinv),
        );
        vst1q_f32(
            ptr.add(off + 4),
            vmulq_f32(vld1q_f32(ptr.add(off + 4) as *const f32), vinv),
        );
        vst1q_f32(
            ptr.add(off + 8),
            vmulq_f32(vld1q_f32(ptr.add(off + 8) as *const f32), vinv),
        );
        vst1q_f32(
            ptr.add(off + 12),
            vmulq_f32(vld1q_f32(ptr.add(off + 12) as *const f32), vinv),
        );
    }

    for c in 0..rem4_chunks {
        let off = rem16_start + c * 4;
        vst1q_f32(
            ptr.add(off),
            vmulq_f32(vld1q_f32(ptr.add(off) as *const f32), vinv),
        );
    }

    for i in rem_start..n {
        *ptr.add(i) *= inv_norm;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
///
/// Caller must ensure AVX2+FMA are available. `vector` must be the only mutable
/// reference to its allocation; all unaligned loads and stores are bounded by
/// `vector.len()`.
unsafe fn l2_normalize_avx2(vector: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = vector.len();
    let ptr = vector.as_mut_ptr();
    let chunks = n / 32;

    // --- Compute squared norm using SIMD ---
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    for c in 0..chunks {
        let off = c * 32;
        let v0 = _mm256_loadu_ps(ptr.add(off) as *const f32);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        let v1 = _mm256_loadu_ps(ptr.add(off + 8) as *const f32);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        let v2 = _mm256_loadu_ps(ptr.add(off + 16) as *const f32);
        acc2 = _mm256_fmadd_ps(v2, v2, acc2);
        let v3 = _mm256_loadu_ps(ptr.add(off + 24) as *const f32);
        acc3 = _mm256_fmadd_ps(v3, v3, acc3);
    }

    let combined = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let mut norm_sq = hsum_m256_local(combined);

    // Handle remaining 8-element chunks
    let rem32_start = chunks * 32;
    let rem8_chunks = (n - rem32_start) / 8;
    for c in 0..rem8_chunks {
        let off = rem32_start + c * 8;
        let v = _mm256_loadu_ps(ptr.add(off) as *const f32);
        norm_sq += hsum_m256_local(_mm256_mul_ps(v, v));
    }

    // Scalar remainder
    let rem_start = rem32_start + rem8_chunks * 8;
    for i in rem_start..n {
        let v = *ptr.add(i);
        norm_sq += v * v;
    }

    let norm = norm_sq.sqrt();
    // Same rule as the scalar path: leave the vector unchanged unless the norm is positive.
    if norm == 0.0 || norm.is_nan() {
        return;
    }

    let inv_norm = 1.0 / norm;
    let vinv = _mm256_set1_ps(inv_norm);

    // --- Scale using SIMD ---
    for c in 0..chunks {
        let off = c * 32;
        _mm256_storeu_ps(
            ptr.add(off),
            _mm256_mul_ps(_mm256_loadu_ps(ptr.add(off) as *const f32), vinv),
        );
        _mm256_storeu_ps(
            ptr.add(off + 8),
            _mm256_mul_ps(_mm256_loadu_ps(ptr.add(off + 8) as *const f32), vinv),
        );
        _mm256_storeu_ps(
            ptr.add(off + 16),
            _mm256_mul_ps(_mm256_loadu_ps(ptr.add(off + 16) as *const f32), vinv),
        );
        _mm256_storeu_ps(
            ptr.add(off + 24),
            _mm256_mul_ps(_mm256_loadu_ps(ptr.add(off + 24) as *const f32), vinv),
        );
    }

    for c in 0..rem8_chunks {
        let off = rem32_start + c * 8;
        _mm256_storeu_ps(
            ptr.add(off),
            _mm256_mul_ps(_mm256_loadu_ps(ptr.add(off) as *const f32), vinv),
        );
    }

    for i in rem_start..n {
        *ptr.add(i) *= inv_norm;
    }
}

/// Local horizontal sum for AVX2 — mirrors the one in layers.rs but avoids
/// cross-module visibility issues.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
/// # Safety
///
/// Caller must ensure AVX is available for the `__m256` input value. This helper
/// only rearranges lanes inside the provided register and does not dereference
/// memory.
unsafe fn hsum_m256_local(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(test)]
mod ordered_tests;
#[cfg(test)]
mod tests;
