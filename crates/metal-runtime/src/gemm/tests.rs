//! Grouped products at both tile sizes against single-vector Metal and independent FP64 sums.

use super::*;
use crate::blocks::{BLOCK_WEIGHTS, BlockFormat, BlockMatrix, GemmBlocks, GemvBlocks};
use crate::dense::{DenseFormat, DenseMatrix, GemmBf16, GemvDense};
use crate::measurement::gpu_test_lock;
use crate::q4::{GemmQ4, Q4Matrix};
use crate::testing::{Gpu, Random, both_formats, floats, largest_difference, push_block, wide};
use crate::u8_blocks::{GemmU8, U8Matrix};
use crate::{concat_msl, msl};
use metal::Buffer;

const SHADERS: &str = concat_msl!(
    msl::GEMV_Q4,
    msl::GEMV_U8,
    msl::GEMV_DENSE,
    msl::GEMM,
    msl::GEMM_U8
);

#[test]
fn expert_router_groups_from_16_vectors_below_the_standalone_cutoff() {
    for m in 1..16 {
        assert!(
            GemmGroup::router(256, m).unwrap().is_none(),
            "router GEMV at {m}"
        );
    }
    for (m, b) in [
        (16, 8),
        (17, 8),
        (32, 8),
        (63, 8),
        (64, 8),
        (96, 8),
        (97, 32),
        (1024, 32),
    ] {
        let group = GemmGroup::router(256, m).unwrap().unwrap();
        assert_eq!(group.vectors, m, "router group length");
        assert_eq!(group.tile, b, "router tile for {m} vectors");
    }
    for m in [0, 1025] {
        assert!(GemmGroup::router(256, m).is_err(), "router length {m}");
    }
}

#[test]
fn dispatch_fits_the_shader_and_covers_every_vector() {
    for vectors in 2usize..=1024 {
        for b in [8, 32] {
            let plan = GemmGroup::tiled(vectors, b).unwrap().plan(33, 96).unwrap();
            assert_eq!(plan.tile, b, "forced B{b}");
            let groups = plan.groups();
            assert_eq!(groups.width, 2, "last weight row");
            assert_eq!(
                groups.height as usize,
                vectors.div_ceil(b as usize),
                "vectors {vectors} B{b}"
            );
            assert_eq!(groups.depth, 1);
        }
    }
    for (m, b) in [(0, 8), (1, 32), (1025, 8), (2, 0), (2, 16)] {
        assert!(
            GemmGroup::tiled(m, b).is_none(),
            "unsupported forced {m} B{b}"
        );
    }
    let limit = u32::MAX as usize;
    let grid = (limit / 128) * 32;
    for sizes in [[2, grid, limit / 2], [1024, limit / 1024, limit / 1024]] {
        assert!(Shape::new(sizes).is_ok(), "fits {sizes:?}");
    }
    for sizes in [
        [0, 1, 1],
        [1, 1, 1],
        [1025, 1, 1],
        [2, 0, 1],
        [2, 1, 0],
        [limit + 3, 1, 1],
        [2, limit + 2, 1],
        [2, 1, limit + 2],
        [2, grid + 1, 1],
        [2, 1, limit / 2 + 1],
        [1024, limit / 1024 + 1, 1],
    ] {
        assert!(Shape::new(sizes).is_err(), "refuse {sizes:?}");
    }
}

#[test]
fn standalone_and_expert_crossovers() {
    let standalone = |n, m| {
        GemmGroup::standalone(n, m)
            .unwrap()
            .map(|g| (g.vectors, g.tile))
    };
    let expert = |m| GemmGroup::expert(m).unwrap().map(|g| (g.vectors, g.tile));
    assert_eq!(standalone(255, 63), None, "few rows, single at 63");
    assert_eq!(standalone(255, 64), Some((64, 8)), "few rows, 64");
    assert_eq!(standalone(256, 23), None, "256 rows, single at 23");
    assert_eq!(standalone(256, 24), Some((24, 8)), "256 rows, 24");
    assert_eq!(standalone(512, 7), None, "512 rows, single at 7");
    assert_eq!(standalone(512, 8), Some((8, 8)), "512 rows, 8");
    assert_eq!(standalone(8192, 16), Some((16, 8)), "B8 at 16");
    assert_eq!(standalone(8192, 17), Some((17, 32)), "B32 at 17");
    assert_eq!(standalone(192, 128), Some((128, 8)), "24 groups");
    assert_eq!(standalone(129, 129), Some((129, 32)), "25 groups");
    assert_eq!(expert(2), None, "expert GEMV at 2");
    assert_eq!(expert(3), Some((3, 8)), "expert grouped at 3");
    assert_eq!(expert(16), Some((16, 8)), "expert B8 at 16");
    assert_eq!(expert(17), Some((17, 32)), "expert B32 at 17");
    for m in 1usize..=1024 {
        let choice = match m {
            1..=2 => None,
            3..=16 => Some((m, 8)),
            _ => Some((m, 32)),
        };
        assert_eq!(expert(m), choice, "expert at {m}");
        // The last row count that still fits in 24 wide blocks.
        let last = 32 * (24 / m.div_ceil(32));
        for n in [
            1,
            32,
            33,
            255,
            256,
            511,
            last.max(1),
            last + 1,
            512,
            513,
            2048,
        ] {
            let b = if m <= 16 || n <= last { 8 } else { 32 };
            let from = if n < 256 {
                64
            } else if n < 512 {
                24
            } else {
                8
            };
            assert_eq!(
                standalone(n, m),
                (m >= from).then_some((m, b)),
                "standalone {n} by {m}"
            );
        }
    }
    for m in [0, 1025, usize::MAX] {
        assert!(
            GemmGroup::standalone(32, m).is_err(),
            "invalid standalone count {m}"
        );
        assert!(GemmGroup::expert(m).is_err(), "invalid expert count {m}");
    }
    for n in [0, u32::MAX as usize + 1] {
        assert!(
            GemmGroup::standalone(n, 64).is_err(),
            "invalid matrix rows {n}"
        );
    }
}

fn at(buffer: &Buffer, offset: u64) -> At<'_> {
    At { buffer, offset }
}

fn relative_error(actual: &[f32], expected: &[f64], context: &str) -> f64 {
    assert!(
        actual.iter().all(|x| x.is_finite()) && expected.iter().all(|x| x.is_finite()),
        "{context}"
    );
    let peak = expected.iter().fold(0f64, |a, b| a.max(b.abs()));
    let error = largest_difference(actual, expected);
    assert!(
        error <= 1e-5 * peak,
        "{context}: error {error} at peak {peak}"
    );
    if peak == 0.0 { 0.0 } else { error / peak }
}

fn compare(
    gpu: &Gpu,
    sizes: [usize; 3],
    weights: &[f32],
    inputs: &[f32],
    encode: impl Fn(
        &ComputeCommandEncoderRef,
        At<'_>,
        At<'_>,
        Option<GemmGroup>,
    ) -> Result<(), InferenceError>,
) {
    let [m, n, k] = sizes;
    let x = gpu.buffer(&[&[f32::NAN], inputs, &[f32::NAN]].concat());
    let mut empty = vec![f32::NAN; m * n + 2];
    empty[0] = 101.0;
    empty[m * n + 1] = -103.0;
    let singles = gpu.buffer(&empty);
    let mut products = vec![
        ("B8", GemmGroup::tiled(m, 8).unwrap()),
        ("B32", GemmGroup::tiled(m, 32).unwrap()),
    ];
    if let Some(group) = GemmGroup::standalone(n, m).unwrap() {
        products.push(("standalone", group));
    }
    if let Some(group) = GemmGroup::expert(m).unwrap() {
        products.push(("expert", group));
    }
    let grouped: Vec<_> = products.iter().map(|_| gpu.buffer(&empty)).collect();
    let queue = crate::command_queue(&gpu.device).unwrap();
    let command = queue.new_command_buffer();
    let enc = command.new_compute_command_encoder();
    let result = products
        .iter()
        .zip(&grouped)
        .try_for_each(|(&(_, group), output)| encode(enc, at(&x, 4), at(output, 4), Some(group)))
        .and_then(|()| {
            (0..m).try_for_each(|i| {
                encode(
                    enc,
                    at(&x, (i * k + 1) as u64 * 4),
                    at(&singles, (i * n + 1) as u64 * 4),
                    None,
                )
            })
        });
    enc.end_encoding();
    result.unwrap();
    command.commit();
    command.wait_until_completed();
    assert_eq!(command.status(), metal::MTLCommandBufferStatus::Completed);

    let read = |output: &Buffer| {
        let values = floats(output);
        assert_eq!(
            [values[0], values[m * n + 1]],
            [101.0, -103.0],
            "output guard at {sizes:?}"
        );
        assert!(
            values.iter().all(|x| x.is_finite()),
            "missing or nonfinite output at {sizes:?}"
        );
        values
    };
    let one = read(&singles);
    let all: Vec<_> = grouped.iter().map(read).collect();
    let (mut single, mut cpu) = (0f64, 0f64);
    for (i, input) in inputs.chunks_exact(k).enumerate() {
        let expected: Vec<f64> = weights
            .chunks_exact(k)
            .map(|row| {
                row.iter()
                    .zip(input)
                    .map(|(&w, &x)| f64::from(w) * f64::from(x))
                    .sum()
            })
            .collect();
        let start = i * n + 1;
        let reference = wide(&one[start..start + n]);
        for (output, (name, _)) in all.iter().zip(&products) {
            let values = &output[start..start + n];
            single = single.max(relative_error(
                values,
                &reference,
                &format!("single {name} {m}×{n}×{k} vector {i}"),
            ));
            cpu = cpu.max(relative_error(
                values,
                &expected,
                &format!("CPU {name} {m}×{n}×{k} vector {i}"),
            ));
        }
    }
    eprintln!(
        "grouped product {m}×{n}×{k} worst per-vector ratio to single {single:e}, CPU {cpu:e}"
    );
}

fn inputs(random: &mut Random, m: usize, k: usize) -> Vec<f32> {
    let mut x = random.grid(m * k, 1.0 / 127.0);
    x[..k].fill(0.0);
    x[k] = 1.0 + 1.0 / 4096.0;
    x
}

fn products_of_blocks_match_single_vectors_and_cpu<F: BlockFormat>() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new_apple7(SHADERS) else {
        return;
    };
    let runtime = InferenceError::Inference;
    let gemm = GemmBlocks::<F>::new(&gpu.device, &gpu.library, runtime).unwrap();
    let gemv = GemvBlocks::<F>::new(&gpu.device, &gpu.library, runtime).unwrap();
    let mut random = Random(25);
    for [m, n, k] in [
        [2, 1, 32],
        [7, 31, 64],
        [8, 32, 2048],
        [9, 33, 96],
        [16, 39, 32],
        [17, 65, 160],
        [31, 7, 64],
        [32, 32, 256],
        [33, 37, 96],
        [64, 9, 8192],
        [1023, 3, 32],
        [1024, 33, 64],
        [4, 13, 32],
        [63, 17, 32],
        [64, 384, 32],
        [129, 129, 64],
        [8, 512, 32],
        [17, 512, 64],
        [24, 256, 64],
        [63, 513, 32],
    ] {
        let mut packed = vec![0xffu8; 4];
        let mut weights = Vec::with_capacity(n * k);
        for block in 0..n * k / BLOCK_WEIGHTS {
            let format = if block % 2 == 0 {
                [(1.0 + 1.0 / 1024.0, 0x3c01), (-0.5, 0xb800)]
            } else {
                [(-0.25, 0xb400), (0.25, 0x3400)]
            };
            let codes = if block == 0 {
                // Codes from the smallest to the largest at the even places, back at the odd ones.
                let step = ((1 << F::BITS) - 1) / 15;
                std::array::from_fn(|i| (if i % 2 == 0 { i / 2 } else { 15 - i / 2 } * step) as u8)
            } else {
                random.codes::<F>()
            };
            push_block::<F>(&mut packed, &mut weights, format, codes);
        }
        let matrix = BlockMatrix::<F>::new(&gpu.buffer(&packed), 4, n, k).unwrap();
        compare(
            &gpu,
            [m, n, k],
            &weights,
            &inputs(&mut random, m, k),
            |enc, x, y, group| match group {
                None => gemv.encode(enc, &matrix, x, y),
                Some(group) => gemm.encode(enc, &matrix, x, y, group),
            },
        );
    }
}

both_formats!(products_of_blocks_match_single_vectors_and_cpu);

#[test]
fn bf16_products_match_single_vectors_and_cpu() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new_apple7(SHADERS) else {
        return;
    };
    let runtime = InferenceError::Inference;
    let gemm = GemmBf16::new(&gpu.device, &gpu.library, runtime).unwrap();
    let gemv = GemvDense::new(&gpu.device, &gpu.library, runtime).unwrap();
    let mut random = Random(42);
    for [m, n, k] in [
        [2, 1, 1],
        [7, 35, 31],
        [8, 4, 8192],
        [9, 33, 33],
        [16, 32, 60],
        [17, 65, 63],
        [31, 19, 7],
        [32, 32, 256],
        [33, 37, 97],
        [64, 32, 2048],
        [1023, 3, 5],
        [1024, 35, 65],
        [4, 13, 31],
        [63, 17, 31],
        [64, 384, 31],
        [129, 129, 63],
        [8, 512, 31],
        [17, 512, 63],
        [24, 256, 65],
        [63, 513, 33],
    ] {
        let mut weights = random.grid(n * k, 1.0 / 128.0);
        if k == 1 {
            weights[0] = 65536.0;
        }
        let mut packed = vec![0x7fc0u16; 2];
        packed.extend(weights.iter().map(|w| (w.to_bits() >> 16) as u16));
        let matrix = DenseMatrix::new(&gpu.buffer(&packed), 4, [n, k], DenseFormat::Bf16).unwrap();
        compare(
            &gpu,
            [m, n, k],
            &weights,
            &inputs(&mut random, m, k),
            |enc, x, y, group| match group {
                None => gemv.encode(enc, &matrix, x, y),
                Some(group) => gemm.encode(enc, &matrix, x, y, group),
            },
        );
    }
}

// The last vector and the start of a nonzero weight range must both participate
// in the overlap checks. The valid calls use adjacent spans of a single buffer. Nothing is
// submitted, so a range that is wrongly accepted cannot run, and the results are checked once the
// encoder has ended: a panic before that aborts the process without a message.
#[test]
fn invalid_ranges_aliases_and_formats_are_refused() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new_apple7(SHADERS) else {
        return;
    };
    let runtime = InferenceError::Inference;
    let q4 = GemmQ4::new(&gpu.device, &gpu.library, runtime).unwrap();
    let u8 = GemmU8::new(&gpu.device, &gpu.library, runtime).unwrap();
    let bf16 = GemmBf16::new(&gpu.device, &gpu.library, runtime).unwrap();
    let storage = gpu.buffer(&[0u32; 28]);
    let io = gpu.buffer(&[0u32; 68]);
    let quant = Q4Matrix::new(&storage, 16, 2, 32).unwrap();
    let bytes = U8Matrix::new(&storage, 16, 2, 32).unwrap();
    let dense = |format| DenseMatrix::new(&storage, 16, [2, 3], format).unwrap();
    let half = dense(DenseFormat::Bf16);
    let full = dense(DenseFormat::F32);
    let group = GemmGroup::tiled(2, 8).unwrap();
    let queue = crate::command_queue(&gpu.device).unwrap();
    let enc = queue.new_command_buffer().new_compute_command_encoder();
    let accepted = bf16.encode(enc, &full, &io, at(&io, 24), group).is_ok();
    let mut seen = vec![("BF16", "F32 weights", accepted, false)];
    for (name, input_bytes, weight_end) in [("Q4", 256, 56), ("U8", 256, 88), ("BF16", 24, 28)] {
        let encode = |x, y| match name {
            "Q4" => q4.encode(enc, &quant, x, y, group),
            "U8" => u8.encode(enc, &bytes, x, y, group),
            _ => bf16.encode(enc, &half, x, y, group),
        };
        for (case, x, y, ok) in [
            ("adjacent", at(&io, 0), at(&io, input_bytes), true),
            (
                "short input",
                at(&io, 276 - input_bytes),
                at(&storage, 0),
                false,
            ),
            ("short output", at(&io, 0), at(&storage, 100), false),
            ("last input", at(&io, 0), at(&io, input_bytes - 4), false),
            ("before weights", at(&io, 0), at(&storage, 0), true),
            ("first weight", at(&io, 0), at(&storage, 4), false),
            (
                "last weight",
                at(&io, 0),
                at(&storage, weight_end - 4),
                false,
            ),
            ("after weights", at(&io, 0), at(&storage, weight_end), true),
            ("input alignment", at(&io, 2), at(&storage, 0), false),
            (
                "output alignment",
                at(&io, 0),
                at(&storage, weight_end + 2),
                false,
            ),
            (
                "input overflow",
                at(&io, u64::MAX - 3),
                at(&storage, 0),
                false,
            ),
            (
                "output overflow",
                at(&io, 0),
                at(&storage, u64::MAX - 3),
                false,
            ),
        ] {
            seen.push((name, case, encode(x, y).is_ok(), ok));
        }
    }
    enc.end_encoding();
    for (name, case, accepted, ok) in seen {
        assert_eq!(accepted, ok, "{name} {case}");
    }
}
