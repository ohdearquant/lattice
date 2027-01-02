//! Native Q8_0 matvec with NEON, AVX2 and scalar kernels.
//!
//! Computes `y[N] = x[K] @ W[N,K]^T` where:
//! - `x` is quantized to int8 with a single global scale
//! - `W` is in Q8_0 format: blocks of `[f32_scale, 32×i8]` (36 bytes per 32 weights)
//!
//! On NEON, multiplies int8 codes into widened int16 products and accumulates
//! them in int32 (`vmull_s8`, `vmlal_s8`, `vpadalq_s16`), WITHOUT converting
//! to f32 first. This avoids the CPU format conversion trap
//! that made dequant-then-BLAS slower than native f32.
//!
//! Projections of the same input can share a [`Q8Activation`]. The codes
//! borrow the caller's scratch until the last projection has finished.

use lattice_inference_core::InferenceError;

/// Q8_0 block: 4-byte f32 scale + 32 int8 weights = 36 bytes.
const QK8_0: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 4 + QK8_0;

#[inline]
fn load_q8_scale(block: &[u8]) -> f32 {
    f32::from_ne_bytes([block[0], block[1], block[2], block[3]])
}

fn validate_q8_args(
    x_len: usize,
    weights_len: usize,
    num_rows: usize,
    k: usize,
    output_len: usize,
) -> (usize, usize) {
    assert_eq!(k % QK8_0, 0, "k must be a multiple of 32 for Q8_0");
    assert!(x_len >= k, "x_q is shorter than k");
    let blocks = k / QK8_0;
    #[expect(
        clippy::expect_used,
        reason = "an overflowing size means a tensor shape that cannot be addressed; panicking is the intended contract for that, matching the asserts alongside"
    )]
    let row_stride = blocks
        .checked_mul(Q8_0_BLOCK_BYTES)
        .expect("row stride overflow");
    #[expect(
        clippy::expect_used,
        reason = "an overflowing size means a tensor shape that cannot be addressed; panicking is the intended contract for that, matching the asserts alongside"
    )]
    let needed = num_rows
        .checked_mul(row_stride)
        .expect("weights size overflow");
    assert!(
        weights_len >= needed,
        "weights buffer too small for {num_rows} rows x {k} cols"
    );
    assert!(output_len >= num_rows, "output buffer too small");
    (blocks, row_stride)
}

/// **Unstable**: Q8_0 quantize f32 to int8 with global scale; quantization range may change.
///
/// Quantize an f32 vector to int8 with a single global scale.
///
/// Returns `(quantized_vector, scale)` where `x[i] ≈ quantized[i] * scale`.
/// Tiny inputs use a representable scale large enough to cover the peak.
/// An input with a NaN has the scale NaN, so every output of a product over it is NaN.
pub fn quantize_vec_q8(x: &[f32]) -> (Vec<i8>, f32) {
    let mut x_q = Vec::with_capacity(x.len());
    let x_scale = quantize_vec_q8_into(x, &mut x_q);
    (x_q, x_scale)
}

/// **Unstable**: Q8_0 matvec scalar fallback; used on non-AArch64 or for testing.
///
/// Scalar fallback for non-AArch64 or testing.
pub fn matvec_q8_scalar(
    x_q: &[i8],
    x_scale: f32,
    weights: &[u8],
    num_rows: usize,
    k: usize,
    output: &mut [f32],
) {
    let (blocks, row_stride) =
        validate_q8_args(x_q.len(), weights.len(), num_rows, k, output.len());
    output[..num_rows].fill(0.0);

    for row in 0..num_rows {
        let row_bytes = &weights[row * row_stride..(row + 1) * row_stride];
        let mut sum = 0.0f32;
        let mut x_off = 0;
        let mut w_off = 0;
        for _ in 0..blocks {
            let x_block = &x_q[x_off..x_off + QK8_0];
            let block = &row_bytes[w_off..w_off + Q8_0_BLOCK_BYTES];
            let mut dot = 0i32;
            for i in 0..QK8_0 {
                dot += (x_block[i] as i32) * (block[4 + i] as i8 as i32);
            }
            sum += (dot as f32) * load_q8_scale(block) * x_scale;
            x_off += QK8_0;
            w_off += Q8_0_BLOCK_BYTES;
        }
        output[row] = sum;
    }
}

/// NEON int8 matmul kernel: 4 output rows at a time, stable intrinsics.
///
/// Uses vmull_s8 + vpadalq_s16 instead of vdotq_s32 (unstable in stable Rust).
/// Processes 16 int8 elements per load pair without f32 conversion.
///
/// # Safety
///
/// Caller must ensure the target supports NEON (all AArch64 does).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn matvec_q8_neon_inner(
    x_q: &[i8],
    x_scale: f32,
    weights: &[u8],
    num_rows: usize,
    k: usize,
    output: &mut [f32],
) {
    use std::arch::aarch64::*;

    /// Compute i8 dot product of two 16-byte vectors using stable NEON.
    /// vmull_s8 (low 8) + vmlal_s8 (high 8) → int16x8, then vpaddlq → int32x4.
    #[inline(always)]
    unsafe fn dot_i8x16(a: int8x16_t, b: int8x16_t, acc: int32x4_t) -> int32x4_t {
        let a_lo = vget_low_s8(a);
        let a_hi = vget_high_s8(a);
        let b_lo = vget_low_s8(b);
        let b_hi = vget_high_s8(b);
        // 8 products (low) + 8 products (high) → int16x8
        let prod = vmull_s8(a_lo, b_lo);
        let prod = vmlal_s8(prod, a_hi, b_hi);
        // Pairwise widen-add int16x8 → int32x4, accumulate
        vpadalq_s16(acc, prod)
    }

    let (blocks, row_stride) =
        validate_q8_args(x_q.len(), weights.len(), num_rows, k, output.len());
    output[..num_rows].fill(0.0);

    let mut row = 0usize;

    // Process 4 rows at a time for better register utilisation.
    while row + 4 <= num_rows {
        let row0 = &weights[(row) * row_stride..(row + 1) * row_stride];
        let row1 = &weights[(row + 1) * row_stride..(row + 2) * row_stride];
        let row2 = &weights[(row + 2) * row_stride..(row + 3) * row_stride];
        let row3 = &weights[(row + 3) * row_stride..(row + 4) * row_stride];

        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;
        let mut sum2 = 0.0f32;
        let mut sum3 = 0.0f32;

        let mut x_off = 0usize;
        let mut w_off = 0usize;

        for _ in 0..blocks {
            let x_block = &x_q[x_off..x_off + QK8_0];
            let b0 = &row0[w_off..w_off + Q8_0_BLOCK_BYTES];
            let b1 = &row1[w_off..w_off + Q8_0_BLOCK_BYTES];
            let b2 = &row2[w_off..w_off + Q8_0_BLOCK_BYTES];
            let b3 = &row3[w_off..w_off + Q8_0_BLOCK_BYTES];

            // Load 32 int8 input values as 2×16-byte vectors.
            let xv0 = vld1q_s8(x_block[0..16].as_ptr());
            let xv1 = vld1q_s8(x_block[16..32].as_ptr());

            // Load 32 int8 weights for each of 4 rows.
            let w00 = vld1q_s8(b0[4..20].as_ptr() as *const i8);
            let w01 = vld1q_s8(b0[20..36].as_ptr() as *const i8);
            let w10 = vld1q_s8(b1[4..20].as_ptr() as *const i8);
            let w11 = vld1q_s8(b1[20..36].as_ptr() as *const i8);
            let w20 = vld1q_s8(b2[4..20].as_ptr() as *const i8);
            let w21 = vld1q_s8(b2[20..36].as_ptr() as *const i8);
            let w30 = vld1q_s8(b3[4..20].as_ptr() as *const i8);
            let w31 = vld1q_s8(b3[20..36].as_ptr() as *const i8);

            // Dot products: vmull_s8 + vmlal_s8 → int16x8, vpadalq → int32x4.
            let zero = vdupq_n_s32(0);
            let acc0 = dot_i8x16(w01, xv1, dot_i8x16(w00, xv0, zero));
            let acc1 = dot_i8x16(w11, xv1, dot_i8x16(w10, xv0, zero));
            let acc2 = dot_i8x16(w21, xv1, dot_i8x16(w20, xv0, zero));
            let acc3 = dot_i8x16(w31, xv1, dot_i8x16(w30, xv0, zero));

            // Horizontal sum of 4 int32 lanes → single i32, then scale.
            sum0 += (vaddvq_s32(acc0) as f32) * load_q8_scale(b0) * x_scale;
            sum1 += (vaddvq_s32(acc1) as f32) * load_q8_scale(b1) * x_scale;
            sum2 += (vaddvq_s32(acc2) as f32) * load_q8_scale(b2) * x_scale;
            sum3 += (vaddvq_s32(acc3) as f32) * load_q8_scale(b3) * x_scale;

            x_off += QK8_0;
            w_off += Q8_0_BLOCK_BYTES;
        }

        output[row] = sum0;
        output[row + 1] = sum1;
        output[row + 2] = sum2;
        output[row + 3] = sum3;
        row += 4;
    }

    // Tail: process remaining rows one at a time.
    while row < num_rows {
        let row_bytes = &weights[row * row_stride..(row + 1) * row_stride];
        let mut sum = 0.0f32;
        let mut x_off = 0usize;
        let mut w_off = 0usize;

        for _ in 0..blocks {
            let x_block = &x_q[x_off..x_off + QK8_0];
            let block = &row_bytes[w_off..w_off + Q8_0_BLOCK_BYTES];
            let xv0 = vld1q_s8(x_block[0..16].as_ptr());
            let xv1 = vld1q_s8(x_block[16..32].as_ptr());
            let wv0 = vld1q_s8(block[4..20].as_ptr() as *const i8);
            let wv1 = vld1q_s8(block[20..36].as_ptr() as *const i8);

            let zero = vdupq_n_s32(0);
            let acc = dot_i8x16(wv1, xv1, dot_i8x16(wv0, xv0, zero));

            sum += (vaddvq_s32(acc) as f32) * load_q8_scale(block) * x_scale;
            x_off += QK8_0;
            w_off += Q8_0_BLOCK_BYTES;
        }

        output[row] = sum;
        row += 1;
    }
}

#[cfg(target_arch = "x86_64")]
fn matvec_q8_x86(
    x_q: &[i8],
    x_scale: f32,
    weights: &[u8],
    num_rows: usize,
    k: usize,
    output: &mut [f32],
) {
    let avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(test)]
    let avx2 = avx2 && !tests::force_scalar();
    if avx2 {
        // SAFETY: Runtime detection establishes AVX2; the kernel validates all extents.
        unsafe {
            matvec_q8_avx2_inner(x_q, x_scale, weights, num_rows, k, output);
        }
    } else {
        matvec_q8_scalar(x_q, x_scale, weights, num_rows, k, output);
    }
}

/// # Safety
/// The caller must ensure AVX2 is available. Buffer extents are checked here.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_q8_avx2_inner(
    x_q: &[i8],
    x_scale: f32,
    weights: &[u8],
    num_rows: usize,
    k: usize,
    output: &mut [f32],
) {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_i8x32(x0: __m256i, x1: __m256i, block: &[u8]) -> i32 {
        // SAFETY: The two checked slices each contain 16 bytes; loadu permits any alignment.
        // AVX2 is established by the enclosing kernel's caller.
        let (w0, w1) = unsafe {
            (
                _mm256_cvtepi8_epi16(_mm_loadu_si128(block[4..20].as_ptr().cast())),
                _mm256_cvtepi8_epi16(_mm_loadu_si128(block[20..36].as_ptr().cast())),
            )
        };
        // Widen before multiplying: even -128 * -128 is exact, with no i16 pair sum.
        let products = _mm256_add_epi32(_mm256_madd_epi16(x0, w0), _mm256_madd_epi16(x1, w1));
        let halves = _mm_add_epi32(
            _mm256_castsi256_si128(products),
            _mm256_extracti128_si256::<1>(products),
        );
        let pairs = _mm_hadd_epi32(halves, halves);
        let dot = _mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs));
        #[cfg(test)]
        tests::record_avx2_block();
        dot
    }

    let (blocks, row_stride) =
        validate_q8_args(x_q.len(), weights.len(), num_rows, k, output.len());
    output[..num_rows].fill(0.0);

    let mut row = 0;
    while num_rows - row >= 4 {
        let mut sums = [0.0f32; 4];
        for b in 0..blocks {
            let x_block = &x_q[b * QK8_0..(b + 1) * QK8_0];
            // SAFETY: This complete 32-value block supplies two 16-byte unaligned loads.
            // The function's caller establishes AVX2 before entry.
            let (x0, x1) = unsafe {
                (
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(x_block[..16].as_ptr().cast())),
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(x_block[16..].as_ptr().cast())),
                )
            };
            for (lane, sum) in sums.iter_mut().enumerate() {
                let offset = (row + lane) * row_stride + b * Q8_0_BLOCK_BYTES;
                let block = &weights[offset..offset + Q8_0_BLOCK_BYTES];
                let dot = dot_i8x32(x0, x1, block);
                *sum += (dot as f32) * load_q8_scale(block) * x_scale;
            }
        }
        output[row..row + 4].copy_from_slice(&sums);
        row += 4;
    }
    for row in row..num_rows {
        let mut sum = 0.0f32;
        for b in 0..blocks {
            let x_block = &x_q[b * QK8_0..(b + 1) * QK8_0];
            // SAFETY: This complete 32-value block supplies two 16-byte unaligned loads.
            // The function's caller establishes AVX2 before entry.
            let (x0, x1) = unsafe {
                (
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(x_block[..16].as_ptr().cast())),
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(x_block[16..].as_ptr().cast())),
                )
            };
            let offset = row * row_stride + b * Q8_0_BLOCK_BYTES;
            let block = &weights[offset..offset + Q8_0_BLOCK_BYTES];
            let dot = dot_i8x32(x0, x1, block);
            sum += (dot as f32) * load_q8_scale(block) * x_scale;
        }
        output[row] = sum;
    }
}

/// **Unstable**: Q8_0 matmul with SIMD dispatch; dispatch logic and format may change.
///
/// Safe wrapper: quantize x once, dispatch best kernel, return y.
///
/// ```rust,ignore
/// let y = matmul_q8_neon(&x, &packed_weights, num_rows, k);
/// ```
pub fn matmul_q8_neon(x: &[f32], weights: &[u8], n: usize, k: usize) -> Vec<f32> {
    assert_eq!(x.len(), k, "x.len() must equal k");
    let (codes, scale) = quantize_vec_q8(x);
    let mut output = vec![0.0f32; n];
    Q8Activation {
        codes: &codes,
        scale,
    }
    .project(weights, n, &mut output);
    output
}

/// **Unstable**: Q8_0 quantize into a pre-allocated buffer; may change with block format.
///
/// Quantize `x` into `x_q`, reusing its allocated capacity. Returns x_scale,
/// which is NaN if `x` has a NaN.
pub fn quantize_vec_q8_into(x: &[f32], x_q: &mut Vec<i8>) -> f32 {
    x_q.resize(x.len(), 0);
    quantize_q8(x, x_q, |q| q)
}

fn quantize_q8<T: Copy>(input: &[f32], codes: &mut [T], encode: impl Fn(i8) -> T) -> f32 {
    // Magnitudes order like their bits, with NaN above infinity. `f32::max`
    // would drop a NaN, and its code would be an ordinary zero.
    let peak = f32::from_bits(
        input
            .iter()
            .fold(0, |m: u32, v| m.max(v.to_bits() & 0x7fff_ffff)),
    );
    if peak == 0.0 || peak.is_nan() {
        codes.fill(encode(0));
        return peak;
    }
    let mut scale = peak / 127.0;
    let inv = scale.recip();
    let quantize = |v: f32| encode(v.round().clamp(-127.0, 127.0) as i8);
    let pairs = codes.iter_mut().zip(input);
    if inv.is_infinite() {
        // The nearest scale can round down to zero or leave the peak out
        // of range. Compare exactly before moving up one subnormal step.
        if f64::from(scale) * 127.0 < f64::from(peak) {
            scale = scale.next_up();
        }
        for (q, &v) in pairs {
            *q = quantize(v / scale);
        }
    } else {
        for (q, &v) in pairs {
            *q = quantize(v * inv);
        }
    }
    scale
}

/// **Unstable**: allocation-free Q8_0 matmul; dispatch logic may change.
///
/// Quantizes `x` into `x_q_scratch` (reusing capacity), then writes the
/// matmul result directly into `output` without allocating a new Vec.
pub fn matmul_q8_neon_into(
    x: &[f32],
    weights: &[u8],
    n: usize,
    k: usize,
    output: &mut [f32],
    x_q_scratch: &mut Vec<i8>,
) {
    assert_eq!(x.len(), k, "x.len() must equal k");
    Q8Activation::quantize(x, x_q_scratch).project(weights, n, output);
}

/// Quantized input shared by Q8_0 projections with the same column count.
pub struct Q8Activation<'a> {
    codes: &'a [i8],
    scale: f32,
}

impl<'a> Q8Activation<'a> {
    /// Quantize once, reusing the storage in `scratch`.
    pub fn quantize(x: &[f32], scratch: &'a mut Vec<i8>) -> Self {
        let scale = quantize_vec_q8_into(x, scratch);
        Self {
            codes: scratch,
            scale,
        }
    }

    /// Multiply by `n` packed rows and write the first `n` elements of `output`.
    pub fn project(&self, weights: &[u8], n: usize, output: &mut [f32]) {
        let k = self.codes.len();
        #[cfg(target_arch = "aarch64")]
        // SAFETY: AArch64 always has NEON. The kernel validates all buffer extents.
        unsafe {
            matvec_q8_neon_inner(self.codes, self.scale, weights, n, k, output);
        }

        #[cfg(target_arch = "x86_64")]
        matvec_q8_x86(self.codes, self.scale, weights, n, k, output);

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        matvec_q8_scalar(self.codes, self.scale, weights, n, k, output);
    }
}

/// **Unstable**: pack f32 weights into Q8_0 block format; block layout may change.
///
/// Pack f32 weight matrix `[N, K]` into Q8_0 format.
///
/// Returns packed bytes where each row is `K/32` blocks of `[f32_scale, 32×i8]`.
///
/// # Errors
///
/// Returns [`InferenceError::InvalidInput`] if any element in `weights` is non-finite,
/// if `weights.len()` does not match the declared `[n, k]` shape, or if `k` is not a
/// multiple of 32 (the Q8_0 block size). The shape checks used to be `assert_eq!`s: a
/// malformed but finite checkpoint tensor reaching this public function (e.g. through
/// `quantize_model`'s NEON conversion path) would panic the process instead of
/// returning an error the caller can propagate.
pub fn pack_weights_q8(weights: &[f32], n: usize, k: usize) -> Result<Vec<u8>, InferenceError> {
    if !k.is_multiple_of(QK8_0) {
        return Err(InferenceError::InvalidInput(format!(
            "Q8_0 NEON packing: k={k} is not a multiple of {QK8_0} (block size)"
        )));
    }
    let expected_len = n.checked_mul(k).ok_or_else(|| {
        InferenceError::InvalidInput(format!(
            "Q8_0 NEON packing: shape [{n}, {k}] overflows usize element count"
        ))
    })?;
    if weights.len() != expected_len {
        return Err(InferenceError::InvalidInput(format!(
            "Q8_0 NEON packing: weights length {} does not match shape [{n}, {k}] (expected \
             {expected_len})",
            weights.len()
        )));
    }
    let blocks_per_row = k / QK8_0;
    let row_bytes = blocks_per_row * Q8_0_BLOCK_BYTES;
    let mut packed = vec![0u8; n * row_bytes];

    for row in 0..n {
        let row_data = &weights[row * k..(row + 1) * k];
        let dst = &mut packed[row * row_bytes..(row + 1) * row_bytes];

        for b in 0..blocks_per_row {
            let block_data = &row_data[b * QK8_0..(b + 1) * QK8_0];
            for (i, &v) in block_data.iter().enumerate() {
                if !v.is_finite() {
                    return Err(InferenceError::InvalidInput(format!(
                        "Q8_0 NEON weight block {b} in row {row} offset {i} contains a \
                         non-finite value ({v}); source weights must be finite"
                    )));
                }
            }
            let off = b * Q8_0_BLOCK_BYTES;
            let (scale_bytes, codes) = dst[off..off + Q8_0_BLOCK_BYTES].split_at_mut(4);
            let scale = quantize_q8(block_data, codes, |q| q as u8);
            scale_bytes.copy_from_slice(&scale.to_ne_bytes());
        }
    }

    Ok(packed)
}

#[cfg(test)]
mod tests;
