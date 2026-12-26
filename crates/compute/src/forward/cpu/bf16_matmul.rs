//! CPU matrix multiplication with weights held as bf16 bits.
//!
//! [`matmul_bt_bf16`] widens [`BF16_TILE_ROWS`] rows of `B` at a time into caller-owned f32
//! scratch. On macOS, wide products can write into the final rows. Widening bf16 to f32 is
//! exact, so the kernel sees the same values an f32 copy of a BF16 checkpoint holds, at half
//! the weight memory and the cost of one widen pass per call.
//!
//! Products with at most 12 rows of `A` skip the widened copy: each output is one dot product
//! that widens its row of `B` as it reads it, and blocks of 64 rows of `B` run on separate
//! threads, so `B` is read once at two bytes per weight.

use super::{matmul_bt, validate_gemm_bt};

/// **Unstable**: rows of `B` that [`matmul_bt_bf16`] widens per tile.
pub const BF16_TILE_ROWS: usize = 1024;

/// Largest row count of `A` that takes the dot-product path.
const FUSED_MAX_M: usize = 12;
/// Rows of `B` per thread task on the dot-product path.
const FUSED_ROWS_PER_TASK: usize = 64;
/// Independent accumulators per dot product, so the compiler can vectorise the loop.
const LANES: usize = 16;

/// **Unstable**: reusable f32 scratch for [`matmul_bt_bf16`]; layout may change.
///
/// A call grows the scratch only when it is too small for that call, so a scratch built with
/// [`Self::with_capacity`] for the largest product a caller runs is never reallocated. A
/// product with at most 12 rows of `A` does not use the scratch.
#[derive(Debug, Default)]
pub struct Bf16MatmulScratch {
    b_tile: Vec<f32>,
    c_tile: Vec<f32>,
}

impl Bf16MatmulScratch {
    /// **Unstable**: an empty scratch that grows on first use.
    pub fn new() -> Self {
        Self::default()
    }

    /// **Unstable**: scratch for products with at most `max_m` rows of `A` and an inner
    /// dimension of at most `max_k`. Empty when `max_m` is 12 or fewer, since those products
    /// do not use it.
    ///
    /// # Panics
    ///
    /// Only when `max_m` is greater than 12: when `max_m * BF16_TILE_ROWS` or
    /// `BF16_TILE_ROWS * max_k` overflows `usize`, or when either buffer would exceed
    /// `isize::MAX` bytes.
    pub fn with_capacity(max_m: usize, max_k: usize) -> Self {
        if max_m <= FUSED_MAX_M {
            return Self::default();
        }
        let Some(b_len) = BF16_TILE_ROWS.checked_mul(max_k) else {
            panic!("Bf16MatmulScratch: shape overflow: tile*k");
        };
        let Some(c_len) = max_m.checked_mul(BF16_TILE_ROWS) else {
            panic!("Bf16MatmulScratch: shape overflow: m*tile");
        };
        Self {
            b_tile: vec![0.0; b_len],
            c_tile: vec![0.0; c_len],
        }
    }

    /// **Unstable**: f32 elements the scratch currently holds, for memory accounting.
    pub fn held_elements(&self) -> usize {
        self.b_tile.len() + self.c_tile.len()
    }
}

#[inline]
fn widen(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn widen_into(dst: &mut [f32], src: &[u16]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = widen(s);
    }
}

#[inline]
fn dot_bf16(a: &[f32], b: &[u16]) -> f32 {
    let mut acc = [0.0f32; LANES];
    let mut a_chunks = a.chunks_exact(LANES);
    let mut b_chunks = b.chunks_exact(LANES);
    for (x, y) in (&mut a_chunks).zip(&mut b_chunks) {
        for l in 0..LANES {
            acc[l] += x[l] * widen(y[l]);
        }
    }
    let mut tail = 0.0f32;
    for (x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder()) {
        tail += x * widen(y);
    }
    acc.iter().sum::<f32>() + tail
}

/// `C = A @ B^T` for a few rows of `A`, one dot product per output, without a widened copy
/// of `B`. `a` is exactly `m * k` long and `c` at least `m * n`.
fn matmul_bt_bf16_dot(a: &[f32], b: &[u16], c: &mut [f32], m: usize, k: usize, n: usize) {
    use rayon::prelude::*;

    let b = &b[..n * k];
    if m == 1 {
        c[..n]
            .par_chunks_mut(FUSED_ROWS_PER_TASK)
            .zip(b.par_chunks(FUSED_ROWS_PER_TASK * k))
            .for_each(|(c_block, b_block)| {
                for (out, row) in c_block.iter_mut().zip(b_block.chunks_exact(k)) {
                    *out = dot_bf16(a, row);
                }
            });
        return;
    }

    // Each task returns its block of columns as `[m, rows]`; the copy into `c` is serial
    // because the block's columns are strided across the rows of `c`.
    let blocks: Vec<Vec<f32>> = b
        .par_chunks(FUSED_ROWS_PER_TASK * k)
        .map(|b_block| {
            let rows = b_block.len() / k;
            let mut out = vec![0.0f32; m * rows];
            for (j, b_row) in b_block.chunks_exact(k).enumerate() {
                for (i, a_row) in a.chunks_exact(k).enumerate() {
                    out[i * rows + j] = dot_bf16(a_row, b_row);
                }
            }
            out
        })
        .collect();
    for (block, out) in blocks.iter().enumerate() {
        let col = block * FUSED_ROWS_PER_TASK;
        let rows = out.len() / m;
        for i in 0..m {
            c[i * n + col..i * n + col + rows].copy_from_slice(&out[i * rows..(i + 1) * rows]);
        }
    }
}

/// **Unstable**: `C = A @ B^T` with `B` held as bf16 bits; tiling may change.
///
/// Layouts:
/// - `a`: `[m, k]` row-major `f32`
/// - `b`: `[n, k]` row-major bf16 bits (`u16`)
/// - `c`: `[m, n]` row-major `f32`
///
/// Buffers longer than their logical footprint are accepted, as by [`matmul_bt`]; content of
/// `c` past `m * n` is not written. With more than 12 rows of `A`, each tile of `B` is widened
/// and multiplied in f32. With 12 or fewer, each output is one dot product over the
/// bf16 row, accumulated in f32 in a fixed order, so that result does not depend on the thread
/// count. Either way the result agrees with [`matmul_bt`] over the widened matrix to f32
/// rounding. It is not guaranteed to be bit-identical: the summation order differs.
///
/// # Panics
///
/// On a shape whose products overflow `usize`, or a buffer shorter than its footprint.
pub fn matmul_bt_bf16(
    a: &[f32],
    b: &[u16],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scratch: &mut Bf16MatmulScratch,
) {
    validate_gemm_bt(a.len(), b.len(), c.len(), m, k, n, "matmul_bt_bf16");

    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        c[..m * n].fill(0.0);
        return;
    }

    // Both products below are bounded by `n * k` and `m * n`, which the validator checked.
    let a = &a[..m * k];
    if m <= FUSED_MAX_M {
        matmul_bt_bf16_dot(a, b, c, m, k, n);
        return;
    }

    let tile_rows = n.min(BF16_TILE_ROWS);
    let b_need = tile_rows * k;
    if scratch.b_tile.len() < b_need {
        scratch.b_tile.resize(b_need, 0.0);
    }

    if tile_rows == n {
        let b_tile = &mut scratch.b_tile[..b_need];
        widen_into(b_tile, &b[..n * k]);
        matmul_bt(a, b_tile, &mut c[..m * n], m, k, n);
        return;
    }

    for col in (0..n).step_by(tile_rows) {
        let t = (n - col).min(BF16_TILE_ROWS);
        let b_tile = &mut scratch.b_tile[..t * k];
        widen_into(b_tile, &b[col * k..(col + t) * k]);
        #[cfg(target_os = "macos")]
        if i32::try_from(n).is_ok() {
            super::blas::accelerate_matmul_bt_rows(a, b_tile, &mut c[col..m * n], m, t, k, n);
            continue;
        }
        let c_need = m * tile_rows;
        if scratch.c_tile.len() < c_need {
            scratch.c_tile.resize(c_need, 0.0);
        }
        let c_tile = &mut scratch.c_tile[..m * t];
        matmul_bt(a, b_tile, c_tile, m, k, t);
        for row in 0..m {
            c[row * n + col..row * n + col + t].copy_from_slice(&c_tile[row * t..(row + 1) * t]);
        }
    }
}

#[cfg(test)]
mod tests;
