//! Unsafe NEON tiled transposed-B matmul implementation.

#[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
use super::tiled::{TILE_I, TILE_J, TILE_K};

#[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
#[target_feature(enable = "neon")]
pub(super) unsafe fn matmul_bt_tiled_neon(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    use std::arch::aarch64::*;

    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = c.as_mut_ptr();

    // Loop order: J-tiles → I-tiles → K-tiles
    // B tiles stay hot in cache across all I iterations.
    let mut j_start = 0;
    while j_start < n {
        let j_end = (j_start + TILE_J).min(n);
        let j_count = j_end - j_start;

        let mut i_start = 0;
        while i_start < m {
            let i_end = (i_start + TILE_I).min(m);
            let i_count = i_end - i_start;

            let mut k_start = 0;
            while k_start < k {
                let k_end = (k_start + TILE_K).min(k);
                let k_len = k_end - k_start;

                if i_count == TILE_I && j_count == TILE_J && k_len >= 8 {
                    // SAFETY: This branch owns a full 4×8 tile. Each four-float
                    // load ends before k_end, even on the last K panel.
                    // Process four columns at once so the 16 sums and their
                    // operands fit without changing a dot product's reduction.
                    const _: () = assert!(TILE_I == 4 && TILE_J == 8);
                    let k_scalar_start = k_start + (k_len / 4) * 4;
                    for j in [j_start, j_start + 4] {
                        let mut sums = [[vdupq_n_f32(0.0); 4]; TILE_I];
                        let mut p = k_start;
                        while p < k_scalar_start {
                            let b = b_ptr.add(j * k + p);
                            let b0 = vld1q_f32(b);
                            let b1 = vld1q_f32(b.add(k));
                            let b2 = vld1q_f32(b.add(2 * k));
                            let b3 = vld1q_f32(b.add(3 * k));
                            for (ii, row) in sums.iter_mut().enumerate() {
                                let a = vld1q_f32(a_ptr.add((i_start + ii) * k + p));
                                row[0] = vfmaq_f32(row[0], a, b0);
                                row[1] = vfmaq_f32(row[1], a, b1);
                                row[2] = vfmaq_f32(row[2], a, b2);
                                row[3] = vfmaq_f32(row[3], a, b3);
                            }
                            p += 4;
                        }
                        for (ii, row) in sums.into_iter().enumerate() {
                            let out = c_ptr.add((i_start + ii) * n + j);
                            for (jj, sum) in row.into_iter().enumerate() {
                                *out.add(jj) += vaddvq_f32(sum);
                            }
                        }
                    }

                    if k_scalar_start < k_end {
                        for ii in 0..TILE_I {
                            let i = i_start + ii;
                            for jj in 0..TILE_J {
                                let j = j_start + jj;
                                let mut sum = 0.0f32;
                                for p in k_scalar_start..k_end {
                                    // SAFETY: i < m, p < k, j < n — within bounds.
                                    sum += *a_ptr.add(i * k + p) * *b_ptr.add(j * k + p);
                                }
                                *c_ptr.add(i * n + j) += sum;
                            }
                        }
                    }
                } else {
                    // Edge tiles: partial I or J count, or k_len < 8.
                    // Still use NEON for the dot product along k where possible.
                    for ii in 0..i_count {
                        let i = i_start + ii;
                        let a_base = a_ptr.add(i * k + k_start);
                        for jj in 0..j_count {
                            let j = j_start + jj;
                            let b_base = b_ptr.add(j * k + k_start);
                            let kl = k_end - k_start;

                            let mut acc = vdupq_n_f32(0.0);
                            let k_vec = kl / 4;
                            for kk in 0..k_vec {
                                let off = kk * 4;
                                let av = vld1q_f32(a_base.add(off));
                                let bv = vld1q_f32(b_base.add(off));
                                acc = vfmaq_f32(acc, av, bv);
                            }
                            let mut sum = vaddvq_f32(acc);

                            for p in (k_vec * 4)..kl {
                                sum += *a_base.add(p) * *b_base.add(p);
                            }
                            *c_ptr.add(i * n + j) += sum;
                        }
                    }
                }

                k_start += TILE_K;
            }
            i_start += TILE_I;
        }
        j_start += TILE_J;
    }
}
