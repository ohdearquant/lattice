use super::*;
use crate::measurement::gpu_test_lock;
use crate::msl;
use crate::testing::{Gpu, Random, floats, largest_difference};

fn kernel(gpu: &Gpu) -> GroupNormKernel {
    GroupNormKernel::new(&gpu.device, &gpu.library, InferenceError::Inference).unwrap()
}

#[test]
fn each_group_is_scaled_by_its_own_mean_square() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::GROUP_NORM) else {
        return;
    };
    let kernel = kernel(&gpu);
    let random = &mut Random(23);
    for (groups, width) in [(4, 2048), (2, 1030), (3, 33), (2, 7), (1, 1)] {
        let mut x = random.grid(groups * width, 1.0 / 32.0);
        // Groups of different sizes, so that a mean over all of them is wrong.
        for (group, values) in x.chunks_exact_mut(width).enumerate() {
            for value in values {
                *value *= (1 << group) as f32;
            }
        }
        let weight = random.grid(groups * width, 1.0 / 256.0);
        let epsilon = 0.25;
        let expected: Vec<f64> = x
            .chunks_exact(width)
            .zip(weight.chunks_exact(width))
            .flat_map(|(x, weight)| {
                let square = x.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / width as f64;
                let scale = (square + epsilon).sqrt().recip();
                let values = x.iter().zip(weight);
                values.map(move |(&x, &w)| f64::from(x) * scale * (1.0 + f64::from(w)))
            })
            .collect();
        let sides = [groups, width];
        let norm = GroupNorm::new(&gpu.buffer(&weight), sides, epsilon as f32).unwrap();
        let input = gpu.buffer(&[&[f32::NAN], &x[..], &[f32::NAN]].concat());
        let output = gpu.buffer(&vec![7.0f32; groups * width + 2]);
        let at = |buffer| At { buffer, offset: 4 };
        gpu.run(|enc| {
            kernel.encode(enc, &norm, at(&input), at(&output)).unwrap();
        });
        let output = floats(&output);
        let difference = largest_difference(&output[1..=groups * width], &expected);
        assert!(difference <= 1e-5, "{groups} by {width}: {difference}");
        assert_eq!([output[0], output[groups * width + 1]], [7.0; 2]);
    }
}

#[test]
fn sizes_that_do_not_fit_are_refused() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::GROUP_NORM) else {
        return;
    };
    let words = |count: usize| gpu.buffer(&vec![0.0f32; count]);
    let (w8, w16) = (words(8), words(16));
    for (sides, expected) in [
        ([2, 4], true),
        ([3, 3], false),
        ([0, 4], false),
        ([2, 0], false),
        ([usize::MAX, 2], false),
    ] {
        let result = GroupNorm::new(&w8, sides, 1e-6);
        assert_eq!(result.is_ok(), expected, "{sides:?}");
    }
    let too_long = |width| {
        let result = GroupNorm::new(&w8, [1, width], 1e-6);
        let error = result.unwrap_err().to_string();
        error.contains("more than 4294967264")
    };
    assert_eq!([4_294_967_264, 4_294_967_265].map(too_long), [false, true]);
    let f8 = words(8);
    let norm = GroupNorm::new(&f8, [2, 4], 1e-6).unwrap();
    let kernel = kernel(&gpu);
    let at = |buffer, offset| At { buffer, offset };
    let mut results = Vec::new();
    gpu.run(|enc| {
        let mut check = |name, expected: bool, input, output| {
            let result = kernel.encode(enc, &norm, input, output);
            results.push((name, expected, result.is_ok()));
        };
        check("apart", true, at(&w16, 0), at(&w16, 32));
        check("overlap", false, at(&w16, 0), at(&w16, 28));
        check("input", false, at(&w16, 36), at(&w8, 0));
        check("output", false, at(&w16, 0), at(&w8, 4));
        check("on the weights", false, at(&w16, 0), at(&f8, 0));
    });
    for (name, expected, result) in results {
        assert_eq!(result, expected, "{name}");
    }
}
