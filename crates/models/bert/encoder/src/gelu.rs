//! The exact GELU: `x` times the chance that a standard normal value lies below `x`.
//!
//! It is computed as `max(x, 0) - a * above(a)` with `a = |x|`, where `above(a)` is the chance that a
//! standard normal value lies above `a`.

use lattice_encoder::lanes::Lanes;

/// The eighth root of `above`, as a polynomial. The highest power stands first. It has the smallest
/// error of `a * above(a)`.
const TERMS: [f32; 9] = [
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
/// Where `a` stops. From here on `a * above(a)` is at most 1.1e-7.
const END: f32 = 5.5;

/// Applies it to each value.
#[inline(always)]
pub(crate) fn gelu<L: Lanes>(values: &mut [f32]) {
    let blocks = values.as_chunks_mut::<4>().0;
    #[cfg(target_arch = "x86_64")]
    let blocks = if L::WIDE { wide::pairs(blocks) } else { blocks };
    let zero = L::splat(0.0);
    for x in blocks {
        let v = L::load(x);
        let a = v.max(zero.sub(v)).min(L::splat(END));
        let [start, terms @ ..] = TERMS;
        let root = terms
            .into_iter()
            .fold(L::splat(start), |p, c| L::splat(c).plus_product(p, a));
        let square = root.mul(root);
        let fourth = square.mul(square);
        let above = fourth.mul(fourth);
        v.max(zero).plus_product(a, zero.sub(above)).store(x);
    }
}

#[cfg(target_arch = "x86_64")]
mod wide {
    #![allow(unsafe_code)]
    use super::{END, TERMS};
    use std::arch::x86_64::*;

    /// The same on eight lanes for the blocks that come in pairs. Returns the others.
    #[inline(always)]
    pub(super) fn pairs(blocks: &mut [[f32; 4]]) -> &mut [[f32; 4]] {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return blocks;
        }
        let (pairs, tail) = blocks.as_chunks_mut::<2>();
        // SAFETY: the processor has both features.
        unsafe { eight(pairs) };
        tail
    }

    #[target_feature(enable = "avx2,fma")]
    fn eight(pairs: &mut [[[f32; 4]; 2]]) {
        let zero = _mm256_setzero_ps();
        for pair in pairs {
            let ptr = pair.as_flattened_mut().as_mut_ptr();
            // SAFETY: each pair contains exactly eight contiguous floats.
            let v = unsafe { _mm256_loadu_ps(ptr) };
            // The second operand wins ties, so either signed zero becomes positive zero.
            let a = _mm256_max_ps(v, _mm256_sub_ps(zero, v));
            let a = _mm256_min_ps(_mm256_set1_ps(END), a);
            let [start, terms @ ..] = TERMS;
            let mut root = _mm256_set1_ps(start);
            for c in terms {
                root = _mm256_fmadd_ps(root, a, _mm256_set1_ps(c));
            }
            let square = _mm256_mul_ps(root, root);
            let fourth = _mm256_mul_ps(square, square);
            let above = _mm256_mul_ps(fourth, fourth);
            let positive = _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(v, zero), v);
            let result = _mm256_fmadd_ps(a, _mm256_sub_ps(zero, above), positive);
            // SAFETY: the pair is still exclusively borrowed and holds all eight results.
            unsafe { _mm256_storeu_ps(ptr, result) };
        }
    }
}
