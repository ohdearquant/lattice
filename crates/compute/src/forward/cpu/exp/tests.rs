use super::*;

// The grid spans [-ln(2)/2, ln(2)/2]. The 5e-6 bound accommodates
// floating-point error for both the degree-4 and previous degree-5 forms
// while remaining tighter than the 2e-5 softmax weight gate.
fn check<const N: usize>(floor: f32, tolerance: f64, evaluate: impl Fn([f32; N]) -> [f32; N]) {
    let half_ln2 = std::f64::consts::LN_2 / 2.0;
    let mut samples = Vec::new();
    for (lo, hi) in [(-half_ln2, half_ln2), (f64::from(floor), f64::from(EXP_HI))] {
        for index in 0..=100_000 {
            samples.push((lo + (hi - lo) * f64::from(index) / 100_000.0) as f32);
        }
    }
    samples.extend([0.0, 0.0f32.next_down(), 0.0f32.next_up()]);
    // Nominal boundaries and their neighbors are stress samples, not a certificate.
    for exponent in -127..=127 {
        for offset in [0.0, 0.5] {
            let center = ((f64::from(exponent) + offset) * std::f64::consts::LN_2) as f32;
            let mut below = center;
            let mut above = center;
            samples.push(center);
            for _ in 0..4 {
                below = below.next_down();
                above = above.next_up();
                samples.extend([below, above]);
            }
        }
    }
    samples.extend([floor.next_up(), EXP_HI.next_down()]);
    samples.retain(|&x| (floor..=EXP_HI).contains(&x));
    for chunk in samples.chunks(N) {
        let mut input = [0.0; N];
        input[..chunk.len()].copy_from_slice(chunk);
        for (&x, got) in chunk.iter().zip(evaluate(input)) {
            let want = f64::from(x).exp();
            let relative = (f64::from(got) - want).abs() / want;
            assert!(
                relative <= tolerance,
                "x={x}, got={got}, reference={want}, relative error={relative}"
            );
        }
    }

    // Clamp compatibility is separate from the unclamped f64 accuracy oracle.
    let mut edge = [
        floor - 1.0,
        floor,
        floor.next_down(),
        floor.next_up(),
        EXP_HI.next_down(),
        EXP_HI,
        EXP_HI.next_up(),
        EXP_HI + 1.0,
    ];
    for chunk in edge.chunks_exact_mut(N) {
        let input = chunk[..].try_into().unwrap();
        chunk.copy_from_slice(&evaluate(input));
    }
    for (lane, limit) in [(0, 1), (2, 1), (6, 5), (7, 5)] {
        assert_eq!(edge[lane].to_bits(), edge[limit].to_bits());
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_exp_reduced_interval_matches_f64_dense_grid() {
    use std::arch::aarch64::*;
    let run = |exp: unsafe fn(float32x4_t) -> float32x4_t, floor, tolerance| {
        check(floor, tolerance, |input: [f32; 4]| {
            let mut output = [0.0; 4];
            // SAFETY: both arrays hold four f32 lanes; NEON is available on aarch64.
            unsafe {
                vst1q_f32(output.as_mut_ptr(), exp(vld1q_f32(input.as_ptr())));
            }
            output
        });
    };
    run(minimax_neon, EXP_LO, 5e-6);
    run(taylor6_neon, EXP_LO, 2e-6);
    run(fast_neon, -87.0, 0.062);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn helper_matches_f64_over_reduction_and_reconstruction_samples() {
    use std::arch::x86_64::*;
    let config = crate::forward::cpu::simd_config();
    if !config.avx2_enabled {
        return;
    }
    let run = |exp: unsafe fn(__m256) -> __m256, floor, tolerance| {
        check(floor, tolerance, |input: [f32; 8]| {
            let mut output = [0.0; 8];
            // SAFETY: both arrays have eight lanes. AVX2 was detected above
            // and the minimax call below separately requires FMA.
            unsafe {
                _mm256_storeu_ps(output.as_mut_ptr(), exp(_mm256_loadu_ps(input.as_ptr())));
            }
            output
        });
    };
    run(taylor5_avx2, EXP_LO, 5e-6);
    run(fast_avx2, -87.0, 0.062);
    if config.fma_enabled {
        run(minimax_avx2_fma, EXP_LO, 5e-6);
        eprintln!("softmax avx2-fma: completed helper accuracy and clamp controls");
    }
}
