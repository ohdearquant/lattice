//! The kernels for the instructions `SMMLA` and `SDOT`.

use std::arch::{aarch64::*, asm};

use super::{Kernel, Sums, TILE, pack, scale_of};

/// For CPUs with `i8mm`.
pub(super) static MMLA: Kernel = Kernel {
    group: 8,
    pack: pack::<8>,
    quantize,
    tile: mmla,
};
/// For CPUs with `dotprod`.
pub(super) static DOT: Kernel = Kernel {
    group: 4,
    pack: pack::<4>,
    quantize,
    tile: dot,
};

/// The largest magnitude of each lane so far, or NaN.
#[target_feature(enable = "neon")]
fn grow(peaks: &mut [float32x4_t; 4], values: &[f32; 16]) {
    for (peak, values) in peaks.iter_mut().zip(values.as_chunks::<4>().0) {
        // SAFETY: `values` holds 4 values.
        let values = unsafe { vld1q_f32(values.as_ptr()) };
        *peak = vmaxq_f32(*peak, vabsq_f32(values));
    }
}

/// Whole steps, with ties to even. No product with the factor is more than 127 after rounding.
#[target_feature(enable = "neon")]
fn round(values: &[f32; 16], factor: f32) -> [i8; 16] {
    let four = |at: usize| {
        // SAFETY: the slice holds 4 values.
        let values = unsafe { vld1q_f32(values[at..at + 4].as_ptr()) };
        vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(values, factor)))
    };
    let low = vqmovn_s16(vcombine_s16(four(0), four(4)));
    let high = vqmovn_s16(vcombine_s16(four(8), four(12)));
    let mut codes = [0; 16];
    // SAFETY: `codes` holds 16 values.
    unsafe { vst1q_s8(codes.as_mut_ptr(), vcombine_s8(low, high)) };
    codes
}

#[target_feature(enable = "neon")]
fn quantize(row: &[f32], codes: &mut [i8]) -> f32 {
    let (blocks, rest) = row.as_chunks::<16>();
    let mut last = [0.0; 16];
    last[..rest.len()].copy_from_slice(rest);

    let mut peaks = [vdupq_n_f32(0.0); 4];
    for block in blocks {
        grow(&mut peaks, block);
    }
    grow(&mut peaks, &last);
    let [a, b, c, d] = peaks;
    let (scale, factor) = scale_of(vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d))));

    let (whole, some) = codes.as_chunks_mut::<16>();
    for (block, codes) in blocks.iter().zip(whole) {
        *codes = round(block, factor);
    }
    some.copy_from_slice(&round(&last, factor)[..rest.len()]);
    scale
}

/// Adds the products of two rows of 8 values in `a` with two rows in `b`: `[a0 b0, a0 b1, a1 b0,
/// a1 b1]`.
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn smmla(mut sums: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: the instruction is part of `i8mm` and works on these registers only.
    unsafe {
        asm!(
            "smmla {sums:v}.4s, {a:v}.16b, {b:v}.16b",
            sums = inout(vreg) sums,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    sums
}

#[target_feature(enable = "neon,i8mm")]
fn mmla(rows: usize, inputs: &[i8], weights: &[i8], sums: &mut Sums) {
    match rows {
        2 => mmla_pairs::<1>(inputs, weights, sums),
        4 => mmla_pairs::<2>(inputs, weights, sums),
        _ => mmla_pairs::<4>(inputs, weights, sums),
    }
}

#[target_feature(enable = "neon,i8mm")]
fn mmla_pairs<const PAIRS: usize>(inputs: &[i8], weights: &[i8], sums: &mut Sums) {
    let mut totals = [[vdupq_n_s32(0); TILE / 2]; PAIRS];
    let steps = inputs.chunks_exact(16 * PAIRS);
    for (inputs, weights) in steps.zip(weights.as_chunks::<{ 8 * TILE }>().0) {
        let pair = |at: usize| {
            // SAFETY: the slice holds 16 values.
            unsafe { vld1q_s8(weights[at..at + 16].as_ptr()) }
        };
        let weights = [pair(0), pair(16), pair(32), pair(48)];
        for (totals, input) in totals.iter_mut().zip(inputs.as_chunks::<16>().0) {
            // SAFETY: `input` holds 16 values.
            let input = unsafe { vld1q_s8(input.as_ptr()) };
            for (total, &weights) in totals.iter_mut().zip(&weights) {
                *total = smmla(*total, input, weights);
            }
        }
    }
    for (totals, rows) in totals.iter().zip(sums.as_chunks_mut::<2>().0) {
        let [first, second] = rows;
        for (at, totals) in totals.as_chunks::<2>().0.iter().enumerate() {
            let [left, right] = totals.map(|total| vreinterpretq_s64_s32(total));
            for (row, values) in [
                (&mut *first, vzip1q_s64(left, right)),
                (&mut *second, vzip2q_s64(left, right)),
            ] {
                let row = &mut row[4 * at..4 * at + 4];
                // SAFETY: the slice holds 4 values.
                unsafe { vst1q_s32(row.as_mut_ptr(), vreinterpretq_s32_s64(values)) };
            }
        }
    }
}

/// Adds the products of 4 values of `a` with 4 of `b` to each lane.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn sdot(mut sums: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: the instruction is part of `dotprod` and works on these registers only.
    unsafe {
        asm!(
            "sdot {sums:v}.4s, {a:v}.16b, {b:v}.16b",
            sums = inout(vreg) sums,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    sums
}

#[target_feature(enable = "neon,dotprod")]
fn dot(rows: usize, inputs: &[i8], weights: &[i8], sums: &mut Sums) {
    match rows {
        2 => dot_rows::<2>(inputs, weights, sums),
        4 => dot_rows::<4>(inputs, weights, sums),
        _ => dot_rows::<8>(inputs, weights, sums),
    }
}

#[target_feature(enable = "neon,dotprod")]
fn dot_rows<const ROWS: usize>(inputs: &[i8], weights: &[i8], sums: &mut Sums) {
    let mut totals = [[vdupq_n_s32(0); TILE / 4]; ROWS];
    let steps = inputs.chunks_exact(4 * ROWS);
    for (inputs, weights) in steps.zip(weights.as_chunks::<{ 4 * TILE }>().0) {
        // SAFETY: `weights` holds 32 values.
        let weights = unsafe { [vld1q_s8(weights.as_ptr()), vld1q_s8(weights[16..].as_ptr())] };
        for (totals, input) in totals.iter_mut().zip(inputs.as_chunks::<4>().0) {
            // Every lane gets the same 4 input values.
            let input = i32::from_ne_bytes(input.map(|code| code as u8));
            let input = vreinterpretq_s8_s32(vdupq_n_s32(input));
            for (total, &weights) in totals.iter_mut().zip(&weights) {
                *total = sdot(*total, input, weights);
            }
        }
    }
    for (totals, row) in totals.iter().zip(sums) {
        for (total, row) in totals.iter().zip(row.as_chunks_mut::<4>().0) {
            // SAFETY: `row` holds 4 values.
            unsafe { vst1q_s32(row.as_mut_ptr(), *total) };
        }
    }
}
