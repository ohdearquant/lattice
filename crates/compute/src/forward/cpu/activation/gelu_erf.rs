//! GELU as its definition says: `x` times the chance that a standard normal value lies below `x`.
//!
//! With `a = |x|` it is `max(x, 0) - a * above(a)`, where `above(a)` is the chance of a value above
//! `a`. The eighth root of `above` is a polynomial of degree 8, with the constants that
//! `lattice-encoder` uses. From 5.5 on the product is at most 1.1e-7, so `a` stops there.

use crate::forward::cpu::simd::simd_config;

const ROOT: [f32; 9] = [
    -2.9588153e-07,
    7.4795475e-06,
    -6.0257604e-05,
    3.4294928e-05,
    1.5043626e-03,
    -6.719559e-04,
    -3.1928077e-02,
    -9.145741e-02,
    9.17004e-01,
];
const LIMIT: f32 = 5.5;

/// **Unstable**: adds the bias to each row and applies the GELU of the error function, in place.
///
/// This is the function that checkpoints name `gelu`. [`add_bias_gelu`](super::add_bias_gelu) is the
/// tanh form, which they name `gelu_pytorch_tanh`.
pub fn add_bias_gelu_erf(x: &mut [f32], bias: &[f32], dim: usize) {
    assert_eq!(
        bias.len(),
        dim,
        "add_bias_gelu_erf: bias length must equal dim"
    );
    assert_eq!(
        x.len() % dim,
        0,
        "add_bias_gelu_erf: x length must be a multiple of dim"
    );

    let config = simd_config();

    #[cfg(target_arch = "aarch64")]
    if config.neon_enabled {
        // SAFETY: The runtime check above guarantees NEON.
        unsafe { add_bias_gelu_erf_neon(x, bias, dim) };
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if config.avx2_enabled && config.fma_enabled {
        // SAFETY: The runtime checks above guarantee AVX2 and FMA.
        unsafe { add_bias_gelu_erf_avx2(x, bias, dim) };
        return;
    }

    let _ = config;
    add_bias_gelu_erf_scalar(x, bias, dim);
}

pub(super) fn add_bias_gelu_erf_scalar(x: &mut [f32], bias: &[f32], dim: usize) {
    for row in x.chunks_exact_mut(dim) {
        for (value, shift) in row.iter_mut().zip(bias) {
            *value = gelu_erf(*value + shift);
        }
    }
}

#[inline]
fn gelu_erf(x: f32) -> f32 {
    let a = x.abs().min(LIMIT);
    let root = ROOT[1..].iter().fold(ROOT[0], |p, c| p * a + c);
    let square = root * root;
    let fourth = square * square;
    // A NaN stays in the first term.
    let positive = if x <= 0.0 { 0.0 } else { x };
    positive - a * (fourth * fourth)
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn gelu_erf_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;

    let a = vminq_f32(vabsq_f32(x), vdupq_n_f32(LIMIT));
    let mut root = vdupq_n_f32(ROOT[0]);
    for c in &ROOT[1..] {
        root = vfmaq_f32(vdupq_n_f32(*c), root, a);
    }
    let square = vmulq_f32(root, root);
    let fourth = vmulq_f32(square, square);
    let above = vmulq_f32(fourth, fourth);
    vfmsq_f32(vmaxq_f32(x, vdupq_n_f32(0.0)), a, above)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_bias_gelu_erf_neon(x: &mut [f32], bias: &[f32], dim: usize) {
    use std::arch::aarch64::*;

    let (shifts, last_shifts) = bias.as_chunks::<4>();
    for row in x.chunks_exact_mut(dim) {
        let (values, last) = row.as_chunks_mut::<4>();
        for (value, shift) in values.iter_mut().zip(shifts) {
            let sum = vaddq_f32(vld1q_f32(value.as_ptr()), vld1q_f32(shift.as_ptr()));
            vst1q_f32(value.as_mut_ptr(), gelu_erf_neon(sum));
        }
        // The same instructions for the rest, so a value does not depend on its place in a row.
        let mut lanes = [0.0f32; 4];
        for ((lane, value), shift) in lanes.iter_mut().zip(&*last).zip(last_shifts) {
            *lane = value + shift;
        }
        let out = gelu_erf_neon(vld1q_f32(lanes.as_ptr()));
        vst1q_f32(lanes.as_mut_ptr(), out);
        last.copy_from_slice(&lanes[..last.len()]);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gelu_erf_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;

    let magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0), x);
    let a = _mm256_min_ps(_mm256_set1_ps(LIMIT), magnitude);
    let mut root = _mm256_set1_ps(ROOT[0]);
    for c in &ROOT[1..] {
        root = _mm256_fmadd_ps(root, a, _mm256_set1_ps(*c));
    }
    let square = _mm256_mul_ps(root, root);
    let fourth = _mm256_mul_ps(square, square);
    let above = _mm256_mul_ps(fourth, fourth);
    // The second operand is returned when one is NaN, so `x` goes second.
    let positive = _mm256_max_ps(_mm256_setzero_ps(), x);
    _mm256_fnmadd_ps(a, above, positive)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn add_bias_gelu_erf_avx2(x: &mut [f32], bias: &[f32], dim: usize) {
    use std::arch::x86_64::*;

    let (shifts, last_shifts) = bias.as_chunks::<8>();
    for row in x.chunks_exact_mut(dim) {
        let (values, last) = row.as_chunks_mut::<8>();
        for (value, shift) in values.iter_mut().zip(shifts) {
            let sum = _mm256_add_ps(
                _mm256_loadu_ps(value.as_ptr()),
                _mm256_loadu_ps(shift.as_ptr()),
            );
            _mm256_storeu_ps(value.as_mut_ptr(), gelu_erf_avx2(sum));
        }
        // The same instructions for the rest, so a value does not depend on its place in a row.
        let mut lanes = [0.0f32; 8];
        for ((lane, value), shift) in lanes.iter_mut().zip(&*last).zip(last_shifts) {
            *lane = value + shift;
        }
        let out = gelu_erf_avx2(_mm256_loadu_ps(lanes.as_ptr()));
        _mm256_storeu_ps(lanes.as_mut_ptr(), out);
        last.copy_from_slice(&lanes[..last.len()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The chance that a standard normal value lies below `x`:
    /// `1/2 + density(x) * (x + x^3 / 3 + x^5 / (3 * 5) + ...)`.
    fn normal_below(x: f64) -> f64 {
        let (mut term, mut sum, mut odd) = (x, x, 1.0);
        while term.abs() > 1e-17 * sum.abs() {
            odd += 2.0;
            term *= x * x / odd;
            sum += term;
        }
        0.5 + sum * (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt()
    }

    #[test]
    fn both_paths_are_close_to_the_definition() {
        // 24001 values, so the last loop of each path runs too.
        let inputs: Vec<f32> = (-12_000..=12_000).map(|i| i as f32 * 1e-3).collect();
        let shifts: Vec<f32> = inputs.iter().map(|x| x * 0.25).collect();
        let values: Vec<f32> = inputs.iter().map(|x| x * 0.75).collect();
        let mut fast = values.clone();
        add_bias_gelu_erf(&mut fast, &shifts, shifts.len());
        let mut plain = values.clone();
        add_bias_gelu_erf_scalar(&mut plain, &shifts, shifts.len());
        for (i, (value, shift)) in values.iter().zip(&shifts).enumerate() {
            let x = f64::from(value + shift);
            let exact = x * normal_below(x);
            for (name, got) in [("fast", fast[i]), ("plain", plain[i])] {
                let error = (f64::from(got) - exact).abs();
                assert!(error < 3e-7 * x.abs().max(1.0), "{name}({x}): {error:e}");
            }
        }
    }

    #[test]
    fn a_value_does_not_depend_on_its_place() {
        let row: Vec<f32> = (0..19).map(|i| i as f32 * 0.37 - 3.3).collect();
        for dim in 1..=row.len() {
            let mut rows = [&row[..dim], &row[..dim]].concat();
            add_bias_gelu_erf(&mut rows, &vec![0.25; dim], dim);
            for (i, x) in row[..dim].iter().enumerate() {
                let mut one = [*x];
                add_bias_gelu_erf(&mut one, &[0.25], 1);
                assert_eq!(one[0].to_bits(), rows[i].to_bits());
                assert_eq!(one[0].to_bits(), rows[dim + i].to_bits());
            }
        }
    }

    #[test]
    fn special_values() {
        for run in [add_bias_gelu_erf, add_bias_gelu_erf_scalar] {
            let mut x = [
                f32::NAN,
                f32::INFINITY,
                f32::MAX,
                0.0,
                -0.0,
                -40.0,
                f32::NEG_INFINITY,
            ];
            run(&mut x, &[0.0; 7], 7);
            assert!(x[0].is_nan());
            assert_eq!(x[1..5], [f32::INFINITY, f32::MAX, 0.0, 0.0]);
            assert!(x[5].abs() < 1.2e-7 && x[6].abs() < 1.2e-7, "{x:?}");
        }
    }
}
