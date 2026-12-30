//! Four `f32` lanes, and all unsafe code of this crate.
//!
//! The kernels are written once over [`Lanes`]. Both implementations give the same bits for the
//! same input, so a vector does not depend on the processor that made it.
#![allow(unsafe_code)]

use crate::forward::{Shape, layers};
use crate::kernels::Output;

pub(crate) trait Lanes: Copy {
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
    /// `2^n` for lanes that hold whole numbers from -126 to 127.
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
            layers::<Plain>(shape, weights, hidden, output, stop)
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
#[derive(Clone, Copy)]
pub(crate) struct Plain([f32; 4]);

#[cfg(any(test, not(target_arch = "aarch64")))]
impl Plain {
    #[inline(always)]
    fn each(self, other: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        Self(std::array::from_fn(|i| f(self.0[i], other.0[i])))
    }
}

#[cfg(any(test, not(target_arch = "aarch64")))]
impl Lanes for Plain {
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
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        self.each(other, |a, b| {
            if a.is_nan() || a > b || (a == b && b.is_sign_negative()) {
                a
            } else {
                b
            }
        })
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        self.each(other, |a, b| {
            if a.is_nan() || a < b || (a == b && b.is_sign_positive()) {
                a
            } else {
                b
            }
        })
    }
    #[inline(always)]
    fn power_of_two(self) -> Self {
        Self(
            self.0
                .map(|n| f32::from_bits(((n as i32 + 127) as u32) << 23)),
        )
    }
    #[inline(always)]
    fn sum(self) -> f32 {
        let [a, b, c, d] = self.0;
        (a + b) + (c + d)
    }
}
