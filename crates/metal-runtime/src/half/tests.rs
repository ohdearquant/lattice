//! Products on the matrix units against exact and FP64 sums.

use super::*;
use crate::measurement::gpu_test_lock;
use crate::testing::{Gpu, Random, bits, floats as values_of};

/// `None` on a GPU without matrix units.
fn units() -> Option<(Gpu, HalfGemmQ4)> {
    let gpu = Gpu::new_apple7(msl::GEMV_Q4)?;
    let kernels = HalfGemmQ4::new(&gpu.device, InferenceError::Inference).unwrap();
    if kernels.is_none() {
        eprintln!("[METAL_TEST_SKIP] context=metal-runtime reason=requires_apple10");
    }
    Some((gpu, kernels?))
}

#[test]
fn the_tile_follows_the_vectors_and_then_the_groups() {
    for (vectors, rows, expected) in [
        (2, 1, 16),
        (16, 8192, 16),
        (17, 64, 32),
        (32, 8192, 32),
        (33, 1024, 32),
        (33, 1025, 64),
        (64, 1024, 32),
        (65, 512, 32),
        (65, 513, 64),
        (1024, 64, 32),
        (1024, 65, 64),
        (1024, u32::MAX, 64),
    ] {
        assert_eq!(TILES[tile(vectors, rows)], expected, "{vectors} by {rows}");
    }
}

/// The blocks of a matrix and the weights they decode to.
struct Weights {
    packed: Vec<u8>,
    values: Vec<f32>,
}

impl Weights {
    /// `formats` holds pairs of a scale and an offset with their bits as half values.
    fn new(random: &mut Random, count: usize, formats: &[[(f32, u16); 2]]) -> Self {
        let mut packed = vec![0xffu8; 4];
        let mut values = Vec::with_capacity(count);
        for block in 0..count / 32 {
            let [(scale, scale_bits), (offset, offset_bits)] = formats[block % formats.len()];
            packed.extend(scale_bits.to_le_bytes());
            packed.extend(offset_bits.to_le_bytes());
            for _ in 0..16 {
                let codes = (random.next() >> 56) as u8;
                packed.push(codes);
                values.extend([codes & 15, codes >> 4].map(|c| f32::from(c) * scale + offset));
            }
        }
        Self { packed, values }
    }
}

/// Run one product between guard values.
fn product(
    (gpu, kernels): &(Gpu, HalfGemmQ4),
    [m, n, k]: [usize; 3],
    weights: &Weights,
    inputs: &[f32],
) -> Vec<f32> {
    let matrix = Q4Matrix::new(&gpu.buffer(&weights.packed), 4, n, k).unwrap();
    let x = gpu.buffer(&[&[f32::NAN], inputs, &[f32::NAN]].concat());
    let mut empty = vec![f32::NAN; m * n + 2];
    (empty[0], empty[m * n + 1]) = (101.0, -103.0);
    let y = gpu.buffer(&empty);
    let rounded = HalfInputs::new(&gpu.device, m, k).unwrap();
    // What an earlier product left behind.
    for buffer in [&rounded.values, &rounded.scales] {
        let count = buffer.length() as usize / 4;
        // SAFETY: the buffer is shared memory and no command uses it yet.
        unsafe { crate::context::write_at(buffer, 0, &vec![f32::NAN; count]) };
    }
    let at = |buffer| At { buffer, offset: 4 };
    let mut result = Ok(());
    gpu.run(|enc| result = kernels.encode(enc, &matrix, at(&x), at(&y), m, &rounded));
    result.unwrap();
    let mut values = values_of(&y);
    assert_eq!(values.pop(), Some(-103.0), "the value after {m}×{n}×{k}");
    assert_eq!(values.remove(0), 101.0, "the value before {m}×{n}×{k}");
    values
}

const SHAPES: [[usize; 3]; 20] = [
    [2, 1, 32],
    [3, 63, 64],
    [8, 64, 96],
    [15, 65, 2048],
    [16, 512, 160],
    [17, 1, 128],
    [31, 129, 32],
    [32, 64, 8192],
    [33, 1024, 64],
    [33, 1025, 96],
    [48, 2048, 32],
    [63, 1100, 128],
    [64, 1088, 256],
    [65, 512, 224],
    [65, 513, 32],
    [127, 576, 64],
    [129, 384, 96],
    [1000, 100, 64],
    [1023, 3, 32],
    [1024, 130, 192],
];

// Small integers have no rounding anywhere, so a weight or an input in the wrong place, a missing
// step and a wrong scale all show.
#[test]
fn integer_products_are_exact() {
    let _gpu = gpu_test_lock();
    let Some(units) = units() else { return };
    let mut random = Random(7);
    // Codes minus 8, and 7 minus codes.
    let formats = [
        [(1.0, 0x3c00), (-8.0, 0xc800)],
        [(-1.0, 0xbc00), (7.0, 0x4700)],
    ];
    for [m, n, k] in SHAPES {
        let weights = Weights::new(&mut random, n * k, &formats);
        let mut inputs = random.grid(m * k, 1.0);
        // The largest values lie in the columns of different simdgroups.
        for (i, vector) in inputs.chunks_exact_mut(k).enumerate() {
            vector[37 * i % k] = 131072.0;
        }
        // Each vector has its own largest value and so its own scale. Some have only zeros.
        let factors = [
            1.0,
            0.0,
            4096.0,
            2f32.powi(-10),
            2f32.powi(90),
            2f32.powi(-90),
        ];
        for (vector, factor) in inputs.chunks_exact_mut(k).zip(factors.iter().cycle()) {
            vector.iter_mut().for_each(|x| *x *= factor);
        }
        let got = product(&units, [m, n, k], &weights, &inputs);
        for (i, x) in inputs.chunks_exact(k).enumerate() {
            for (j, w) in weights.values.chunks_exact(k).enumerate() {
                let terms = w.iter().zip(x).map(|(&w, &x)| f64::from(w) * f64::from(x));
                let sum: f64 = terms.sum();
                let value = got[i * n + j];
                assert_eq!(f64::from(value), sum, "{m}×{n}×{k} vector {i} row {j}");
            }
        }
    }
}

#[test]
fn each_product_stays_within_two_roundings() {
    let _gpu = gpu_test_lock();
    let Some(units) = units() else { return };
    let mut random = Random(8);
    let formats = [
        [(1.0 + 1.0 / 1024.0, 0x3c01), (-0.5, 0xb800)],
        [(-0.25, 0xb400), (1365.0 / 4096.0, 0x3555)],
    ];
    // Half a unit in the last of 11 binary digits for each factor, then the FP32 sum.
    let unit = 1.0 / 2048.0;
    let mut worst = 0f64;
    for [m, n, k] in SHAPES {
        let limit = 2.0 * unit + unit * unit + k as f64 * f64::from(f32::EPSILON);
        let weights = Weights::new(&mut random, n * k, &formats);
        let inputs = random.grid(m * k, 1.0 / 3.0);
        let got = product(&units, [m, n, k], &weights, &inputs);
        for (i, x) in inputs.chunks_exact(k).enumerate() {
            for (j, w) in weights.values.chunks_exact(k).enumerate() {
                let (mut sum, mut absolute) = (0f64, 0f64);
                for (&w, &x) in w.iter().zip(x) {
                    let term = f64::from(w) * f64::from(x);
                    sum += term;
                    absolute += term.abs();
                }
                let value = got[i * n + j];
                let error = (f64::from(value) - sum).abs();
                assert!(
                    error <= limit * absolute,
                    "{m}×{n}×{k} vector {i} row {j}: {value} for {sum}"
                );
                if absolute > 0.0 {
                    worst = worst.max(error / absolute);
                }
            }
        }
    }
    eprintln!("largest error of a half-precision product {worst:e} of its absolute sum");
    assert!(worst > 1e-6, "nothing was rounded");
}

#[test]
fn a_vector_that_is_not_finite_spoils_only_itself() {
    let _gpu = gpu_test_lock();
    let Some(units) = units() else { return };
    let mut random = Random(9);
    let [m, n, k] = [70, 65, 96];
    // Every weight is positive.
    let weights = Weights::new(&mut random, n * k, &[[(1.0, 0x3c00), (0.5, 0x3800)]]);
    let clean = random.grid(m * k, 1.0 / 7.0);
    let mut inputs = clean.clone();
    let spoiled = [
        (0, f32::NAN),
        (15, f32::INFINITY),
        (16, f32::NEG_INFINITY),
        (69, f32::NAN),
    ];
    for (vector, value) in spoiled {
        inputs[vector * k + 17 * vector % k] = value;
    }
    let expected = product(&units, [m, n, k], &weights, &clean);
    let got = product(&units, [m, n, k], &weights, &inputs);
    assert!(expected.iter().all(|value| value.is_finite()));
    for (i, (got, expected)) in got.chunks(n).zip(expected.chunks(n)).enumerate() {
        match spoiled.iter().find(|(vector, _)| *vector == i) {
            None => assert_eq!(bits(got), bits(expected), "vector {i}"),
            Some((_, value)) if value.is_nan() => {
                assert!(got.iter().all(|x| x.is_nan()), "vector {i}");
            }
            Some((_, value)) => assert!(got.iter().all(|x| x == value), "vector {i}"),
        }
    }
}

#[test]
fn the_largest_and_smallest_values_keep_their_digits() {
    let _gpu = gpu_test_lock();
    let Some(units) = units() else { return };
    let formats = [[(1.0 / 16.0, 0x2c00), (0.0, 0)]];
    let weights = Weights::new(&mut Random(10), 64 * 32, &formats);
    let values = [f32::MAX, f32::MIN_POSITIVE, -f32::MAX, 2f32.powi(-115)];
    let mut inputs = vec![0.0; 4 * 32];
    for (i, value) in values.into_iter().enumerate() {
        inputs[i * 32 + 5 + i] = value;
    }
    let got = product(&units, [4, 64, 32], &weights, &inputs);
    for (i, value) in values.into_iter().enumerate() {
        for (row, got) in got[i * 64..][..64].iter().enumerate() {
            let exact = f64::from(value) * f64::from(weights.values[row * 32 + 5 + i]);
            // The GPU may flush a subnormal product.
            let limit = exact.abs() / 2048.0 + f64::from(f32::MIN_POSITIVE);
            let error = (f64::from(*got) - exact).abs();
            assert!(error <= limit, "{value:e} row {row}: {got:e} for {exact:e}");
        }
    }
}

#[test]
fn only_weights_with_a_half_precision_value_fit() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new_apple7(msl::GEMV_Q4) else {
        return;
    };
    // Three rows of two blocks, with an infinite scale before and after them.
    let fits = |block: usize, scale: u16, offset: u16| {
        let mut words = [0x3c00u16; 2 + 6 * 10 + 2];
        for at in [0, 1, 62, 63] {
            words[at] = 0x7c00;
        }
        words[2 + 10 * block..][..2].copy_from_slice(&[scale, offset]);
        let matrix = Q4Matrix::new(&gpu.buffer(&words), 4, 3, 64).unwrap();
        // SAFETY: no command uses the buffer.
        unsafe { HalfGemmQ4::fits(&matrix) }.unwrap()
    };
    for block in 0..6 {
        for sign in [0, 0x8000] {
            let (below, above) = (0x6bff | sign, 0x6c00 | sign);
            assert!(fits(block, below, below), "block {block}");
            assert!(!fits(block, above, 0), "the scale of block {block}");
            assert!(!fits(block, 0x3c00, above), "the offset of block {block}");
        }
    }
    let mode = metal::MTLResourceOptions::StorageModePrivate;
    let matrix = Q4Matrix::new(&gpu.device.new_buffer(120, mode), 0, 3, 64).unwrap();
    // SAFETY: no command uses the buffer.
    let error = unsafe { HalfGemmQ4::fits(&matrix) }.unwrap_err();
    assert!(error.to_string().contains("shared memory"), "{error}");
}

#[test]
fn the_largest_weight_that_fits_is_finite() {
    let _gpu = gpu_test_lock();
    let Some(units) = units() else { return };
    for (sign, value) in [(0, 65504.0), (0x8000u16, -65504.0)] {
        let mut packed = vec![0xffu8; 4 + 2 * 20];
        for block in packed[4..].chunks_exact_mut(20) {
            block[..2].copy_from_slice(&(0x6bff | sign).to_le_bytes());
            block[2..4].copy_from_slice(&(0x6bff | sign).to_le_bytes());
        }
        let weights = Weights {
            packed,
            values: Vec::new(),
        };
        let mut inputs = vec![0.0; 2 * 32];
        (inputs[31], inputs[32]) = (1.0, -2.0);
        let got = product(&units, [2, 2, 32], &weights, &inputs);
        assert_eq!(got, [value, value, -2.0 * value, -2.0 * value]);
    }
}

// As for the FP32 products, nothing is submitted, and the results are checked once the encoder has
// ended: a panic before that aborts the process without a message.
#[test]
fn invalid_ranges_aliases_and_sizes_are_refused() {
    let _gpu = gpu_test_lock();
    let Some((gpu, kernels)) = units() else {
        return;
    };
    let storage = gpu.buffer(&[0u32; 20]);
    let io = gpu.buffer(&[0u32; 68]);
    let matrix = Q4Matrix::new(&storage, 16, 2, 32).unwrap();
    let at = |buffer, offset| At { buffer, offset };
    let room = |vectors, columns| HalfInputs::new(&gpu.device, vectors, columns).unwrap();
    let wide = Q4Matrix::new(&gpu.buffer(&[0u32; 20]), 0, 1, 128).unwrap();
    let (wide_input, wide_output) = (gpu.buffer(&[0u32; 256]), gpu.buffer(&[0u32; 2]));
    let queue = crate::command_queue(&gpu.device).unwrap();
    let enc = queue.new_command_buffer().new_compute_command_encoder();
    let mut seen = Vec::new();
    for (case, x, y, vectors, ok) in [
        ("adjacent", at(&io, 0), at(&io, 256), 2, true),
        ("short input", at(&io, 20), at(&storage, 0), 2, false),
        ("short output", at(&io, 0), at(&storage, 68), 2, false),
        ("last input", at(&io, 0), at(&io, 252), 2, false),
        ("before weights", at(&io, 0), at(&storage, 0), 2, true),
        ("first weight", at(&io, 0), at(&storage, 4), 2, false),
        ("last weight", at(&io, 0), at(&storage, 52), 2, false),
        ("after weights", at(&io, 0), at(&storage, 56), 2, true),
        ("input alignment", at(&io, 2), at(&storage, 0), 2, false),
        ("output alignment", at(&io, 0), at(&storage, 58), 2, false),
        (
            "input overflow",
            at(&io, u64::MAX - 3),
            at(&storage, 0),
            2,
            false,
        ),
        (
            "output overflow",
            at(&io, 0),
            at(&storage, u64::MAX - 3),
            2,
            false,
        ),
        ("one vector", at(&io, 0), at(&io, 256), 1, false),
    ] {
        // Any room is a whole tile.
        let accepted = kernels.encode(enc, &matrix, x, y, vectors, &room(2, 1));
        seen.push((case, accepted.is_ok(), ok));
    }
    for (case, rounded, ok) in [
        ("no room for the columns", room(2, 64), false),
        ("no room for the scales", room(1, 128), false),
        ("room for both", room(2, 128), true),
    ] {
        let accepted = kernels.encode(enc, &wide, &wide_input, &wide_output, 2, &rounded);
        seen.push((case, accepted.is_ok(), ok));
    }
    enc.end_encoding();
    for (case, accepted, ok) in seen {
        assert_eq!(accepted, ok, "{case}");
    }
    for (vectors, columns) in [(usize::MAX, 32), (2, usize::MAX)] {
        assert!(HalfInputs::new(&gpu.device, vectors, columns).is_err());
    }
}
