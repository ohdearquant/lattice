//! Four `f32` lanes, and all unsafe code of this crate.
//!
//! The kernels are written once over [`Lanes`]. Both implementations give the same bits for the
//! same input, so a vector does not depend on the processor that made it.
#![allow(unsafe_code)]

use crate::forward::{Shape, layers};
#[cfg(target_arch = "x86_64")]
use crate::kernels::Block;
use crate::kernels::Output;

pub(crate) trait Lanes: Copy {
    #[cfg(target_arch = "x86_64")]
    fn wide_tile<const R: usize>(
        rows: [&[f32]; R],
        panel: &[Block],
        start: &Block,
        out: &mut [f32],
        stride: usize,
    ) -> bool;
    fn splat(x: f32) -> Self;
    fn load(x: &[f32; 4]) -> Self;
    fn store(self, out: &mut [f32; 4]);
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    /// `self + a * b`, rounded once.
    fn plus_product(self, a: Self, b: Self) -> Self;
    /// The larger of the two. A NaN on either side stays.
    fn max(self, other: Self) -> Self;
    /// The smaller of the two. A NaN on either side stays.
    fn min(self, other: Self) -> Self;
    /// `2^n` for integers from -126 to 127. In `exp`, n is in -126..=0 or NaN.
    /// A NaN gives an unspecified value. The polynomial is then NaN, so the product stays NaN.
    fn power_of_two(self) -> Self;
    /// `(lane 0 + lane 1) + (lane 2 + lane 3)`
    fn sum(self) -> f32;
}

/// The forward pass, compiled for this processor.
pub(crate) fn forward(
    shape: Shape,
    weights: &[f32],
    hidden: Vec<f32>,
    output: Output,
    stop: &mut dyn FnMut() -> bool,
) -> Option<Vec<f32>> {
    #[cfg(target_arch = "aarch64")]
    {
        layers::<Neon>(shape, weights, hidden, output, stop)
    }
    #[cfg(target_arch = "x86_64")]
    {
        // A function or closure that is not inlined here is built without these two features and
        // calls the C library for each `mul_add`. `scripts/check-encoder-fma.sh` looks for one.
        #[target_feature(enable = "avx2,fma")]
        fn fused(
            shape: Shape,
            weights: &[f32],
            hidden: Vec<f32>,
            output: Output,
            stop: &mut dyn FnMut() -> bool,
        ) -> Option<Vec<f32>> {
            layers::<array::Quad<true>>(shape, weights, hidden, output, stop)
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the processor has both features.
            unsafe { fused(shape, weights, hidden, output, stop) }
        } else {
            layers::<Plain>(shape, weights, hidden, output, stop)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        layers::<Plain>(shape, weights, hidden, output, stop)
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) use neon::Neon;

// SAFETY, for every block below: NEON is part of the aarch64 targets this crate builds for, and
// the load and the store cover exactly the array they are given.
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Lanes;
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub(crate) struct Neon(float32x4_t);

    impl Lanes for Neon {
        #[inline(always)]
        fn splat(x: f32) -> Self {
            Self(unsafe { vdupq_n_f32(x) })
        }
        #[inline(always)]
        fn load(x: &[f32; 4]) -> Self {
            Self(unsafe { vld1q_f32(x.as_ptr()) })
        }
        #[inline(always)]
        fn store(self, out: &mut [f32; 4]) {
            unsafe { vst1q_f32(out.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn add(self, other: Self) -> Self {
            Self(unsafe { vaddq_f32(self.0, other.0) })
        }
        #[inline(always)]
        fn sub(self, other: Self) -> Self {
            Self(unsafe { vsubq_f32(self.0, other.0) })
        }
        #[inline(always)]
        fn mul(self, other: Self) -> Self {
            Self(unsafe { vmulq_f32(self.0, other.0) })
        }
        #[inline(always)]
        fn plus_product(self, a: Self, b: Self) -> Self {
            Self(unsafe { vfmaq_f32(self.0, a.0, b.0) })
        }
        #[inline(always)]
        fn max(self, other: Self) -> Self {
            Self(unsafe { vmaxq_f32(self.0, other.0) })
        }
        #[inline(always)]
        fn min(self, other: Self) -> Self {
            Self(unsafe { vminq_f32(self.0, other.0) })
        }
        #[inline(always)]
        fn power_of_two(self) -> Self {
            Self(unsafe {
                let exponent = vaddq_s32(vcvtq_s32_f32(self.0), vdupq_n_s32(127));
                vreinterpretq_f32_s32(vshlq_n_s32::<23>(exponent))
            })
        }
        #[inline(always)]
        fn sum(self) -> f32 {
            unsafe { vaddvq_f32(self.0) }
        }
    }
}

#[cfg(any(test, not(target_arch = "aarch64")))]
mod array {
    // Only the feature-checked dispatch in this module may select the wide implementation.
    #[derive(Clone, Copy)]
    pub(crate) struct Quad<const WIDE: bool>(pub(super) [f32; 4]);
}

#[cfg(any(test, not(target_arch = "aarch64")))]
pub(crate) type Plain = array::Quad<false>;

#[cfg(any(test, not(target_arch = "aarch64")))]
impl<const WIDE: bool> array::Quad<WIDE> {
    #[inline(always)]
    fn each(self, other: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        Self(std::array::from_fn(|i| f(self.0[i], other.0[i])))
    }
}

#[cfg(any(test, not(target_arch = "aarch64")))]
impl<const WIDE: bool> Lanes for array::Quad<WIDE> {
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn wide_tile<const R: usize>(
        rows: [&[f32]; R],
        panel: &[Block],
        start: &Block,
        out: &mut [f32],
        stride: usize,
    ) -> bool {
        if WIDE {
            // SAFETY: Quad<true> is private to lanes and used only after checking AVX2 and FMA.
            unsafe { avx_tile(rows, panel, start, out, stride) }
        }
        WIDE
    }

    #[inline(always)]
    fn splat(x: f32) -> Self {
        Self([x; 4])
    }
    #[inline(always)]
    fn load(x: &[f32; 4]) -> Self {
        Self(*x)
    }
    #[inline(always)]
    fn store(self, out: &mut [f32; 4]) {
        *out = self.0;
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.each(other, |a, b| a + b)
    }
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.each(other, |a, b| a - b)
    }
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        self.each(other, |a, b| a * b)
    }
    #[inline(always)]
    fn plus_product(self, a: Self, b: Self) -> Self {
        let mut sum = self.0;
        for i in 0..4 {
            sum[i] = a.0[i].mul_add(b.0[i], sum[i]);
        }
        Self(sum)
    }
    // For equal lanes the two comparisons below choose +0 as the larger and -0 as the smaller.
    // They use | and & on purpose: with || and && the x86-64 compiler tests one lane at a time.
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        self.each(other, |a, b| {
            if a.is_nan() | (a > b) | ((a == b) & b.is_sign_negative()) {
                a
            } else {
                b
            }
        })
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        self.each(other, |a, b| {
            if a.is_nan() | (a < b) | ((a == b) & b.is_sign_positive()) {
                a
            } else {
                b
            }
        })
    }
    #[inline(always)]
    fn power_of_two(self) -> Self {
        // At 1.5 * 2^23, adding 127 and n puts the biased exponent in the low bits.
        Self(
            self.0
                .map(|n| f32::from_bits((n + 12_583_039.0).to_bits() << 23)),
        )
    }
    #[inline(always)]
    fn sum(self) -> f32 {
        let [a, b, c, d] = self.0;
        (a + b) + (c + d)
    }
}

/// The tile of [`crate::kernels::product`] with two registers of eight lanes per row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx_tile<const R: usize>(
    rows: [&[f32]; R],
    panel: &[Block],
    start: &Block,
    out: &mut [f32],
    stride: usize,
) {
    use std::arch::x86_64::*;
    assert!(rows.iter().all(|row| row.len() >= panel.len()));
    // SAFETY: the caller checked AVX2 and FMA. Each block and destination slice has 16 floats.
    // Unaligned loads and stores cover [0, 8) and [8, 16). The row check covers every k.
    unsafe {
        let bias = start.as_flattened().as_ptr();
        let mut sums = [[_mm256_loadu_ps(bias), _mm256_loadu_ps(bias.add(8))]; R];
        for (k, block) in panel.iter().enumerate() {
            let p = block.as_flattened().as_ptr();
            let lo = _mm256_loadu_ps(p);
            let hi = _mm256_loadu_ps(p.add(8));
            for i in 0..R {
                let x = _mm256_broadcast_ss(rows[i].get_unchecked(k));
                sums[i][0] = _mm256_fmadd_ps(lo, x, sums[i][0]);
                sums[i][1] = _mm256_fmadd_ps(hi, x, sums[i][1]);
            }
        }
        for (i, [lo, hi]) in sums.into_iter().enumerate() {
            let p = out[i * stride..][..16].as_mut_ptr();
            _mm256_storeu_ps(p, lo);
            _mm256_storeu_ps(p.add(8), hi);
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn wide_tiles_match_every_bit_and_keep_the_stride() {
    use crate::kernels::{PANEL, Rows, product};

    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        // `scripts/check-encoder-fma.sh` fails on a CI machine that would skip this.
        return;
    }
    let (columns, stride) = (3 * PANEL, 3 * PANEL + 5);
    let mut seed = 793_u32;
    let mut values = |n| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as i32 as f32) * (1.0 / 2_147_483_648.0)
            })
            .collect::<Vec<_>>()
    };
    for inner in [1, 3, 37, 64, 384, 512, 1536] {
        let left = values((inner + 3) * 21 + 1);
        let right = values(inner * columns + 1);
        let bias = values(columns + 1);
        let rows = Rows {
            data: &left[1..],
            stride: inner + 3,
        };
        for count in 1..=21 {
            for start in [None, Some(&bias[1..])] {
                let mut a = vec![-0.0; count * stride + 1];
                let mut b = a.clone();
                product::<Plain>(rows, &right[1..], inner, start, &mut a[1..], stride);
                product::<array::Quad<true>>(rows, &right[1..], inner, start, &mut b[1..], stride);
                assert!(
                    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "rows={count} inner={inner} bias={}",
                    start.is_some()
                );
                for row in a[1..].chunks_exact(stride) {
                    assert!(
                        row[columns..]
                            .iter()
                            .all(|v| v.to_bits() == (-0.0f32).to_bits())
                    );
                }
            }
        }
    }
}
