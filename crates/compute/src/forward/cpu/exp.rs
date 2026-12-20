//! Vector exponentials. Attention uses the minimax or Taylor polynomial, SiLU
//! keeps its degree-six polynomial, and only the fast sigmoid gate uses the bit trick.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::float32x4_t;

const EXP_LOG2E: f32 = std::f32::consts::LOG2_E;
const E_LN2H: f32 = 0.693_145_75_f32;
const E_LN2L: f32 = 1.428_606_8e-6_f32;
const EXP_HI: f32 = 88.0;
const EXP_LO: f32 = -87.33;
const EXP_MAGIC: f32 = 12_582_912.0;

#[cfg(target_arch = "x86_64")]
const EXP_C5: f32 = 1.0 / 120.0;
#[cfg(target_arch = "x86_64")]
const EXP_C4: f32 = 1.0 / 24.0;
#[cfg(target_arch = "x86_64")]
const EXP_C3: f32 = 1.0 / 6.0;
#[cfg(target_arch = "x86_64")]
const EXP_C2: f32 = 0.5;
#[cfg(target_arch = "x86_64")]
const EXP_C01: f32 = 1.0;

/// AVX2 degree-5 Taylor exp after reduction to `|r| <= ln(2)/2`.
///
/// Coefficients are `1/k!`, for `k = 0..=5`. The real-arithmetic relative
/// remainder is below `sqrt(2) * (ln(2)/2)^6 / 720 < 3.404e-6`.
/// The clamped binary32 implementation still requires numerical validation.
/// # Safety
/// The caller must ensure the CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn taylor5_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;

    let x = _mm256_max_ps(
        _mm256_min_ps(x, _mm256_set1_ps(EXP_HI)),
        _mm256_set1_ps(EXP_LO),
    );

    // Round x*log2(e) to the nearest integer with the 1.5 * 2^23 magic number.
    let magic = _mm256_set1_ps(EXP_MAGIC);
    let biased = _mm256_add_ps(_mm256_mul_ps(x, _mm256_set1_ps(EXP_LOG2E)), magic);
    let n = _mm256_sub_ps(biased, magic);
    let n_int = _mm256_cvtps_epi32(n);

    let r = _mm256_sub_ps(
        _mm256_sub_ps(x, _mm256_mul_ps(n, _mm256_set1_ps(E_LN2H))),
        _mm256_mul_ps(n, _mm256_set1_ps(E_LN2L)),
    );

    let p = _mm256_set1_ps(EXP_C5);
    let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(EXP_C4));
    let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(EXP_C3));
    let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(EXP_C2));
    let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(EXP_C01));
    let p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(EXP_C01));

    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        n_int,
        _mm256_set1_epi32(127),
    )));
    _mm256_mul_ps(p, pow2n)
}

// Keep range selection identical to the AVX2-only arm; fuse reduction and Horner.
/// # Safety
/// The caller must ensure the CPU supports AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn minimax_avx2_fma(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;

    let x = _mm256_max_ps(
        _mm256_min_ps(x, _mm256_set1_ps(EXP_HI)),
        _mm256_set1_ps(EXP_LO),
    );

    // Round x*log2(e) to the nearest integer with the 1.5 * 2^23 magic number.
    let magic = _mm256_set1_ps(EXP_MAGIC);
    let biased = _mm256_add_ps(_mm256_mul_ps(x, _mm256_set1_ps(EXP_LOG2E)), magic);
    let n = _mm256_sub_ps(biased, magic);
    let n_int = _mm256_cvtps_epi32(n);

    let r = _mm256_fnmadd_ps(
        n,
        _mm256_set1_ps(E_LN2L),
        _mm256_fnmadd_ps(n, _mm256_set1_ps(E_LN2H), x),
    );

    // Relative-error minimax coefficients on |r| <= ln(2)/2 (see #2514).
    let p = _mm256_set1_ps(0.041_458_607);
    let p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.167_909_07));
    let p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.500_043_6));
    let p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.999_963_4));
    let p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.999_999_3));

    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        n_int,
        _mm256_set1_epi32(127),
    )));
    _mm256_mul_ps(p, pow2n)
}

// NEON and AVX2+FMA use degree-4 minimax coefficients; AVX2 without FMA retains
// the degree-5 Taylor EXP_C* coefficients. Keep these separate from SiLU's
// degree-six helper.
/// # Safety
/// The caller must ensure the CPU supports NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(crate) unsafe fn minimax_neon(x: float32x4_t) -> float32x4_t {
    use std::arch::aarch64::*;

    let x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(EXP_HI)), vdupq_n_f32(EXP_LO));

    // Range reduction: x = n*ln(2) + r, |r| <= ln(2)/2
    // Round to nearest via magic-number trick (avoids unstable intrinsics)
    let magic = vdupq_n_f32(EXP_MAGIC); // 1.5 * 2^23
    let biased = vaddq_f32(vmulq_f32(x, vdupq_n_f32(EXP_LOG2E)), magic);
    let n = vsubq_f32(biased, magic);
    let n_int = vcvtq_s32_f32(n);

    let r = vfmsq_f32(vfmsq_f32(x, n, vdupq_n_f32(E_LN2H)), n, vdupq_n_f32(E_LN2L));

    // Relative-error minimax on |r| <= ln(2)/2; see #2514.
    let p = vdupq_n_f32(0.041_458_607);
    let p = vfmaq_f32(vdupq_n_f32(0.167_909_07), p, r);
    let p = vfmaq_f32(vdupq_n_f32(0.500_043_6), p, r);
    let p = vfmaq_f32(vdupq_n_f32(0.999_963_4), p, r);
    let p = vfmaq_f32(vdupq_n_f32(0.999_999_3), p, r);

    // Reconstruct: exp(x) = 2^n * exp(r)
    let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(n_int, vdupq_n_s32(127))));
    vmulq_f32(p, pow2n)
}

/// NEON polynomial exp approximation.
///
/// Accuracy: max ~10-15 ULP error over the clamped input range `[-87.33, 88.0]`.
///
/// Upper clamp is 88.0 (not 88.72) to keep the biased exponent `n + 127 <= 255`,
/// avoiding the infinity exponent that occurs when `n = 128` at x = 88.72.
/// Lower clamp of -87.33 matches the smallest normal f32 exponent.
/// # Safety
/// The caller must ensure the CPU supports NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(crate) unsafe fn taylor6_neon(x: float32x4_t) -> float32x4_t {
    use std::arch::aarch64::*;

    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75_f32;
    const LN2_LO: f32 = 1.428_606_8e-6_f32;

    let x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0)), vdupq_n_f32(-87.33));

    // Range reduction: x = n*ln(2) + r, |r| <= ln(2)/2
    // Round to nearest via magic-number trick (avoids unstable intrinsics)
    let magic = vdupq_n_f32(12_582_912.0); // 1.5 * 2^23
    let biased = vaddq_f32(vmulq_f32(x, vdupq_n_f32(LOG2E)), magic);
    let n = vsubq_f32(biased, magic);
    let n_int = vcvtq_s32_f32(n);

    let r = vfmsq_f32(vfmsq_f32(x, n, vdupq_n_f32(LN2_HI)), n, vdupq_n_f32(LN2_LO));

    // exp(r) via Horner: 1 + r*(1 + r*(1/2 + r*(1/6 + r*(1/24 + r*(1/120 + r/720)))))
    let p = vdupq_n_f32(1.0 / 720.0);
    let p = vfmaq_f32(vdupq_n_f32(1.0 / 120.0), p, r);
    let p = vfmaq_f32(vdupq_n_f32(1.0 / 24.0), p, r);
    let p = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), p, r);
    let p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
    let p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
    let p = vfmaq_f32(vdupq_n_f32(1.0), p, r);

    // Reconstruct: exp(x) = 2^n * exp(r)
    let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(n_int, vdupq_n_s32(127))));
    vmulq_f32(p, pow2n)
}

/// NEON fast-exp approximation (Schraudolph bit trick), 4 lanes.
/// # Safety
/// The caller must ensure the CPU supports NEON.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn fast_neon(x: float32x4_t) -> float32x4_t {
    use std::arch::aarch64::*;
    let x = vmaxq_f32(x, vdupq_n_f32(-87.0));
    let x = vminq_f32(x, vdupq_n_f32(88.0));
    let t = vfmaq_f32(vdupq_n_f32(1_065_353_216.0), x, vdupq_n_f32(12_102_203.0));
    vreinterpretq_f32_s32(vcvtq_s32_f32(t))
}

/// AVX2 fast-exp approximation (Schraudolph bit trick), 8 lanes.
/// # Safety
/// The caller must ensure the CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn fast_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_max_ps(x, _mm256_set1_ps(-87.0));
    let x = _mm256_min_ps(x, _mm256_set1_ps(88.0));
    let scale = _mm256_set1_ps(12_102_203.0);
    let bias = _mm256_set1_ps(1_065_353_216.0);
    let t = _mm256_add_ps(_mm256_mul_ps(x, scale), bias);
    _mm256_castsi256_ps(_mm256_cvtps_epi32(t))
}

#[cfg(test)]
mod tests;
