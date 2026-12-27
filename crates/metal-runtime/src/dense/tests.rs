use super::*;
use crate::measurement::gpu_test_lock;
use crate::msl;
use crate::testing::{Gpu, Random, floats, largest_difference};

fn kernels(gpu: &Gpu) -> GemvDense {
    GemvDense::new(&gpu.device, &gpu.library, InferenceError::Inference).unwrap()
}

#[test]
fn a_product_matches_the_reference_in_both_formats() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::GEMV_DENSE) else {
        return;
    };
    let kernels = kernels(&gpu);
    let random = &mut Random(21);
    let sizes = [(4, 8192), (32, 2048), (2, 1030), (5, 33), (3, 7), (1, 1)];
    for (rows, columns) in sizes {
        // BF16 holds these values exactly.
        let weights = random.grid(rows * columns, 1.0 / 256.0);
        let x = random.grid(columns, 1.0 / 32.0);
        let expected: Vec<f64> = weights
            .chunks_exact(columns)
            .map(|row| {
                let pairs = row.iter().zip(&x);
                pairs.map(|(w, x)| f64::from(*w) * f64::from(*x)).sum()
            })
            .collect();
        let largest = expected.iter().fold(0.0, |a: f64, b| a.max(b.abs()));
        let halves: Vec<u16> = weights.iter().map(|w| (w.to_bits() >> 16) as u16).collect();
        let padded = [&[0x7FC0; 2][..], &halves, &[0x7FC0; 2]].concat();
        for (buffer, format, offset) in [
            (gpu.buffer(&weights), DenseFormat::F32, 0),
            (gpu.buffer(&padded), DenseFormat::Bf16, 4),
        ] {
            let matrix = DenseMatrix::new(&buffer, offset, [rows, columns], format).unwrap();
            let input = gpu.buffer(&[&[f32::NAN], &x[..], &[f32::NAN]].concat());
            let output = gpu.buffer(&vec![7.0f32; rows + 2]);
            let at = |buffer| At { buffer, offset: 4 };
            gpu.run(|enc| {
                kernels
                    .encode(enc, &matrix, at(&input), at(&output))
                    .unwrap();
            });
            let output = floats(&output);
            let difference = largest_difference(&output[1..=rows], &expected);
            assert!(
                difference <= 1e-5 * largest,
                "{rows} by {columns}, {format:?}: {difference} of {largest}"
            );
            assert_eq!([output[0], output[rows + 1]], [7.0; 2]);
        }
    }
}

#[test]
fn an_f32_weight_keeps_what_bf16_would_round_away() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::GEMV_DENSE) else {
        return;
    };
    let kernels = kernels(&gpu);
    let weight = 1.0 + 1.0 / 4096.0;
    let input = gpu.buffer(&[1.0f32]);
    for (stored, format, expected) in [
        (gpu.buffer(&[weight]), DenseFormat::F32, weight),
        (gpu.buffer(&[0x3F80u16, 0]), DenseFormat::Bf16, 1.0),
    ] {
        let matrix = DenseMatrix::new(&stored, 0, [1, 1], format).unwrap();
        let output = gpu.buffer(&[7.0f32]);
        gpu.run(|enc| kernels.encode(enc, &matrix, &input, &output).unwrap());
        assert_eq!(floats(&output), [expected], "{format:?}");
    }
}

#[test]
fn sizes_that_do_not_fit_are_refused() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::GEMV_DENSE) else {
        return;
    };
    let words = |count: usize| gpu.buffer(&vec![0.0f32; count]);
    let (w4, w8, w16) = (words(4), words(8), words(16));
    let matrix = |offset, sides, format| DenseMatrix::new(&w16, offset, sides, format);
    for (sides, format, offset, expected) in [
        ([4, 4], DenseFormat::F32, 0, true),
        ([4, 4], DenseFormat::F32, 4, false),
        ([4, 5], DenseFormat::F32, 0, false),
        ([4, 8], DenseFormat::Bf16, 0, true),
        ([4, 7], DenseFormat::Bf16, 8, true),
        ([4, 7], DenseFormat::Bf16, 2, false),
        ([4, 8], DenseFormat::Bf16, 4, false),
        ([0, 4], DenseFormat::F32, 0, false),
        ([4, 0], DenseFormat::F32, 0, false),
        ([usize::MAX, 2], DenseFormat::F32, 0, false),
    ] {
        let result = matrix(offset, sides, format);
        assert_eq!(result.is_ok(), expected, "{sides:?} {format:?} {offset}");
    }
    let too_long = |width| {
        let result = matrix(0, [1, width], DenseFormat::Bf16);
        let error = result.unwrap_err().to_string();
        error.contains("more than 4294967264")
    };
    assert_eq!([4_294_967_264, 4_294_967_265].map(too_long), [false, true]);
    let kernels = kernels(&gpu);
    let matrix = matrix(32, [2, 4], DenseFormat::F32).unwrap();
    let at = |buffer, offset| At { buffer, offset };
    let mut results = Vec::new();
    gpu.run(|enc| {
        let mut check = |name, expected: bool, input, output| {
            let result = kernels.encode(enc, &matrix, input, output);
            results.push((name, expected, result.is_ok()));
        };
        check("fits", true, at(&w4, 0), at(&w8, 24));
        check("input", false, at(&w4, 4), at(&w8, 0));
        check("output", false, at(&w4, 0), at(&w8, 28));
        check("apart", true, at(&w8, 0), at(&w8, 16));
        check("overlap", false, at(&w8, 0), at(&w8, 12));
        check("before the matrix", true, at(&w4, 0), at(&w16, 24));
        check("on the matrix", false, at(&w4, 0), at(&w16, 28));
    });
    for (name, expected, result) in results {
        assert_eq!(result, expected, "{name}");
    }
}
