//! The 8, 16 and 32 row Q4 tiles against the naive kernel on the same inputs.
//!
//! An incomplete 8x8 output matrix, or a row stride that is not a multiple of 8,
//! goes through the staged path of `q4_store_tile` in `gemm_q4_short.metal`.
//! Widths 10 and 43 stage every row and leave a partial last column tile. Width
//! 64 stages only the last, incomplete row tile.

use super::*;

/// Filled into the output before each run. Any entry the kernel leaves out keeps
/// this value, far outside the tolerance.
const UNWRITTEN: f32 = 1.0e6;

/// Entries after the last output row. No kernel may write them.
const GUARD: usize = 1024;

/// The kernel-to-kernel bound of `gemm_q4_tiled_vs_naive_numeric_differential`,
/// which has the same K and the same input ranges.
const TOLERANCE: f32 = 0.012;

const K: usize = 64;

#[test]
fn gemm_q4_short_tiles_match_the_naive_kernel() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    if !device.supports_family(MTLGPUFamily::Apple7) {
        return;
    }
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let state = MetalQwen35State::new(&weights, &cfg, 4).expect("tiny MetalQwen35State fixture");
    let pipelines = &state.engine.pipelines;
    let tiles = pipelines
        .gemm_q4_short
        .as_ref()
        .expect("the short Q4 tiles must be present on Apple7+ (else this test passes vacuously)");

    let mut rng = 0xDEAD_BEEF_u64;
    let mut next_x = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 11) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let run = |pipeline: &ComputePipelineState,
               qw: &Buffer,
               x: &Buffer,
               m: usize,
               n: usize,
               groups: (usize, usize)| {
        let filled = vec![UNWRITTEN; m * n + GUARD];
        let y = device.new_buffer_with_data(
            filled.as_ptr() as *const _,
            std::mem::size_of_val(filled.as_slice()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        run_gemm_q4_kernel(
            &state.engine.queue,
            pipeline,
            qw,
            x,
            &y,
            m as u32,
            n as u32,
            K as u32,
            groups.0 as u64,
            groups.1 as u64,
        );
        // SAFETY: StorageModeShared, GPU work completed, length matches the allocation.
        let y = unsafe { std::slice::from_raw_parts(y.contents() as *const f32, filled.len()) };
        let (out, guard) = y.split_at(m * n);
        assert!(
            guard.iter().all(|&v| v == UNWRITTEN),
            "m={m} n={n}: wrote past the last output row"
        );
        out.to_vec()
    };

    let rows = [[2, 7, 8], [9, 13, 16], [17, 29, 32]];
    for (index, (tile, rows)) in tiles.iter().zip(rows).enumerate() {
        let tile_rows = 8usize << index;
        let mut worst = 0.0f32;
        for n in [10usize, 43, 64] {
            let (qw, _) = make_q4_weight_ref(&device, 0xABCD_1234 + n as u64, n, K);
            let x: Vec<f32> = (0..(tile_rows + 1) * K).map(|_| next_x()).collect();
            let x = device.new_buffer_with_data(
                x.as_ptr() as *const _,
                std::mem::size_of_val(x.as_slice()) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let naive = |m: usize| {
                let groups = (n.div_ceil(2), m.div_ceil(4));
                run(&pipelines.gemm_q4, &qw, &x, m, n, groups)
            };
            // One threadgroup covers all rows, as `dispatch_gemm_q4` sends it.
            let short = |m: usize| run(tile, &qw, &x, m, n, (n.div_ceil(32), 1));
            for m in rows {
                assert!(
                    std::ptr::eq(
                        super::super::pipelines::tile_for_rows(
                            m as u32,
                            pipelines.gemm_q4_tiled.as_ref(),
                            Some(tiles)
                        )
                        .unwrap(),
                        tile
                    ),
                    "{m} rows must select the {tile_rows} row tile"
                );
                let diff = max_abs_diff(&short(m), &naive(m));
                assert!(
                    diff < TOLERANCE,
                    "{tile_rows} row tile, m={m} n={n}: max_abs_diff={diff:.4e}"
                );
                worst = worst.max(diff);
            }
            // One row past the range: the tile leaves that row out, and the same
            // comparison has to say so.
            let m = tile_rows + 1;
            let diff = max_abs_diff(&short(m), &naive(m));
            assert!(
                diff > TOLERANCE,
                "{tile_rows} row tile at {m} rows must miss the bound, got {diff:.4e}"
            );
        }
        eprintln!("[q4 short tiles] {tile_rows} rows: worst max_abs_diff={worst:.4e}");
    }
}

#[test]
fn q4_prefill_ranges_cover_the_rows_once() {
    use super::super::dispatch::prefill_ranges;
    for m in 2..=1024 {
        for short in [false, true] {
            let mut ranges = Vec::new();
            prefill_ranges(m, short, |at, rows| ranges.push((at, rows)));
            let r = m % 64;
            if !short || m <= 32 || r == 0 || r > 48 {
                assert_eq!(ranges, [(0, m)]);
            } else {
                let mut want = vec![(0, m - r), (m - r, r.min(32))];
                if r > 32 {
                    want.push((m - r + 32, r - 32));
                }
                want.retain(|&(_, rows)| rows != 0);
                assert_eq!(ranges, want);
            }
        }
    }
}

#[test]
fn q4_prefill_tail_matches_naive_at_both_offsets() {
    use super::rms_reduce_854_parity::{f32_buf, read_f32};
    const MAX: usize = 513;
    let _guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    if !device.supports_family(MTLGPUFamily::Apple7) {
        return;
    }
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let mut state = MetalQwen35State::new(&weights, &cfg, 4).unwrap();
    state.engine.quant_format = QuantFormat::Q4_0;
    let p = &state.engine.pipelines;
    assert!(p.gemm_q4_short.is_some() && p.gemm_q4_tiled.is_some());
    let input: Vec<_> = (0..8 + MAX * K)
        .map(|i| ((i * 79 + i / 53) % 293) as f32 / 147.0 - 1.0)
        .collect();
    let x = f32_buf(&device, &input[8..]);
    let x_at = f32_buf(&device, &input);
    for n in [10usize, 43, 64] {
        let mut packed = vec![0x55; 32];
        let mut seed = 0x1234_ABCD_u64;
        for _ in 0..n {
            let row: [f32; K] = std::array::from_fn(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 11) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
            });
            packed.extend(quantize_row_q4_0(&row).unwrap());
        }
        let make = |data: &[u8]| {
            Q4WeightBuf::from_buffer(device.new_buffer_with_data(
                data.as_ptr().cast(),
                data.len() as u64,
                MTLResourceOptions::StorageModeShared,
            ))
        };
        let plain = make(&packed[32..]);
        let mut offset = make(&packed);
        offset.payload_offset = 16;
        let (nn, kk) = (n as u32, K as u32);
        // Each naive row is independent. Compute the entire reference once.
        let reference = f32_buf(&device, &vec![f32::NAN; MAX * n]);
        run_gemm_q4_kernel(
            &state.engine.queue,
            &p.gemm_q4,
            &plain.buffer,
            &x,
            &reference,
            MAX as u32,
            nn,
            kk,
            n.div_ceil(2) as u64,
            MAX.div_ceil(4) as u64,
        );
        let expected = read_f32(&reference, MAX * n);
        assert!(expected.iter().all(|v| v.is_finite()));
        let mut worst = 0.0_f32;
        let mut cases = 0;
        for m in (33..=200).chain(255..=257).chain(511..=MAX) {
            objc::rc::autoreleasepool(|| {
                let blank = vec![UNWRITTEN; 8 + m.next_multiple_of(64) * n + GUARD];
                let a = f32_buf(&device, &blank);
                let b = f32_buf(&device, &blank);
                let cmd = state.engine.queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                state.dispatch_gemm(enc, &x, 0, &plain, &a, 32, m as u32, nn, kk);
                state.dispatch_gemm_at(enc, &x_at, 32, &offset, 16, &b, 32, m as u32, nn, kk);
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
                for (path, y) in [("plain", &a), ("offset", &b)] {
                    let out = read_f32(y, blank.len());
                    assert_eq!(&out[..8], &blank[..8]);
                    assert_eq!(&out[8 + m * n..], &blank[8 + m * n..]);
                    let diff = max_abs_diff(&out[8..8 + m * n], &expected[..m * n]);
                    assert!(diff < TOLERANCE, "{path} m={m} n={n} max_abs_diff={diff}");
                    worst = worst.max(diff);
                }
            });
            cases += 1;
        }
        assert_eq!(cases, 174);
        eprintln!("Q4_TAIL n={n} cases={cases} offsets=2 worst={worst:.8}");
    }
}
