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
    for mode in [NormScale::OnePlus, NormScale::Direct, NormScale::Unit] {
        let kernel =
            GroupNormKernel::with_scale(&gpu.device, &gpu.library, mode, InferenceError::Inference)
                .unwrap();
        let random = &mut Random(23);
        for (groups, width) in [
            (4, 2048),
            (2, 1030),
            (3, 33),
            (2, 7),
            (1, 1),
            (1, 2304),
            (24, 128),
            (2, 256),
        ] {
            let mut x = random.grid(groups * width, 1.0 / 32.0);
            // Groups of different sizes, so that a mean over all of them is wrong.
            for (group, values) in x.chunks_exact_mut(width).enumerate() {
                for value in values {
                    *value *= (1 << (group % 4)) as f32;
                }
            }
            let weight = random.grid(groups * width, 1.0 / 256.0);
            let epsilon = if width == 2304 { 1e-6_f32 } else { 0.25 };
            let n = x.len();
            x.extend_from_within(..);
            for value in &mut x[n..] {
                *value *= -0.125;
            }
            x.resize(3 * n, 0.0);
            let expected: Vec<f64> = x
                .chunks_exact(width)
                .zip(weight.chunks_exact(width).cycle())
                .flat_map(|(x, weight)| {
                    let square =
                        x.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / width as f64;
                    let scale = (square + f64::from(epsilon)).sqrt().recip();
                    let values = x.iter().zip(weight);
                    values.map(move |(&x, &w)| {
                        let factor = match mode {
                            NormScale::OnePlus => 1.0 + f64::from(w),
                            NormScale::Direct => f64::from(w),
                            NormScale::Unit => 1.0,
                        };
                        f64::from(x) * scale * factor
                    })
                })
                .collect();
            let sides = [groups, width];
            let weights = (mode != NormScale::Unit).then(|| gpu.buffer(&weight));
            let norm = GroupNorm::with_scale(mode, weights.as_ref(), sides, epsilon).unwrap();
            let input = gpu.buffer(&[&[f32::NAN], &x[..], &[f32::NAN]].concat());
            let output = gpu.buffer(&vec![7.0f32; x.len() + 2]);
            let at = |buffer| At { buffer, offset: 4 };
            let mut result = None;
            gpu.run(|enc| {
                result = Some(kernel.encode_rows(enc, &norm, 3, at(&input), at(&output)));
            });
            result.unwrap().unwrap();
            let output = floats(&output);
            let difference = largest_difference(&output[1..=x.len()], &expected);
            let limit = expected
                .iter()
                .map(|x| x.abs())
                .fold(0.0, f64::max)
                .min(1.0)
                * 1e-5;
            assert!(
                difference <= limit,
                "{mode:?} {groups} by {width}: {difference} > {limit}"
            );
            assert_eq!([output[0], output[x.len() + 1]], [7.0; 2]);
        }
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

#[test]
fn each_input_reuses_the_same_groups_of_weights() {
    use crate::testing::bits;
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::GROUP_NORM) else {
        return;
    };
    let kernel = kernel(&gpu);
    let mut random = Random(305);
    for (groups, width) in [(3, 33), (4, 2048), (1, 1)] {
        let n = groups * width;
        let weight = gpu.buffer(&random.grid(n, 1.0 / 32.0));
        let norm = GroupNorm::new(&weight, [groups, width], 1e-5).unwrap();
        let input = gpu.buffer(&random.grid(9 * n, 1.0 / 32.0));
        let single = gpu.buffer(&vec![f32::NAN; 9 * n]);
        let grouped = gpu.buffer(&vec![f32::NAN; 9 * n]);
        let short = gpu.buffer(&vec![0f32; 9 * n - 1]);
        // A panic inside `run` would drop an open encoder, which ends the process without a message.
        let (mut too_large, mut refused) = (None, Vec::new());
        let mut accepted = Vec::new();
        gpu.run(|enc| {
            let large = u32::MAX as usize / n + 1;
            too_large = kernel
                .encode_rows(enc, &norm, large, &input, &grouped)
                .err();
            for (rows, x, y) in [
                (0, &input, &grouped),
                (usize::MAX, &input, &grouped),
                (9, &short, &grouped),
                (9, &input, &short),
                (9, &input, &input),
            ] {
                refused.push(kernel.encode_rows(enc, &norm, rows, x, y).is_err());
            }
            accepted.push(kernel.encode_rows(enc, &norm, 9, &input, &grouped));
            for row in 0..9 {
                let at = |buffer| At {
                    buffer,
                    offset: (4 * row * n) as u64,
                };
                accepted.push(kernel.encode(enc, &norm, at(&input), at(&single)));
            }
        });
        for result in accepted {
            result.unwrap();
        }
        let error = too_large.unwrap().to_string();
        assert!(error.contains("exceeds u32 indexing"), "{error}");
        assert_eq!(refused, [true; 5]);
        let single = floats(&single);
        assert!(single.iter().all(|v| v.is_finite()));
        assert_eq!(bits(&single), bits(&floats(&grouped)));
    }
}

#[test]
fn invalid_scales_and_ranges_leave_buffers_untouched() {
    use NormScale::{Direct, OnePlus, Unit};
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::GROUP_NORM) else {
        return;
    };
    let weights = gpu.buffer(&[3.0f32; 6]);
    let input = gpu.buffer(&[2.0f32; 12]);
    let output = gpu.buffer(&[7.0f32; 12]);
    let short = gpu.buffer(&[0u8; 15]);
    let modes = [OnePlus, Direct, Unit];
    let norms = modes.map(|mode| {
        let new = |w| GroupNorm::with_scale(mode, w, [2, 2], 1e-6);
        assert!(new((mode == Unit).then_some(&weights)).is_err());
        assert!(new(Some(&short)).is_err());
        new((mode != Unit).then_some(&weights)).unwrap()
    });
    let at = |buffer, offset| At { buffer, offset };
    let a = at(&input, 0);
    let b = at(&output, 0);
    let mut results = Vec::new();
    for mode in modes {
        let kernel =
            GroupNormKernel::with_scale(&gpu.device, &gpu.library, mode, InferenceError::Inference)
                .unwrap();
        gpu.run(|enc| {
            for norm in &norms {
                if norm.scale != mode {
                    results.push(("mode", kernel.encode(enc, norm, a, b)));
                    continue;
                }
                for (name, x, y) in [
                    ("input short", at(&short, 0), b),
                    ("output short", a, at(&short, 0)),
                    ("input alignment", at(&input, 2), b),
                    ("output alignment", a, at(&output, 2)),
                    ("overlap", a, at(&input, 12)),
                ] {
                    results.push((name, kernel.encode(enc, norm, x, y)));
                }
                if mode != Unit {
                    results.push(("weights", kernel.encode(enc, norm, a, at(&weights, 8))));
                }
            }
        });
    }
    for (name, result) in results {
        assert!(result.is_err(), "accepted {name}");
    }
    assert_eq!(floats(&input), [2.0; 12]);
    assert_eq!(floats(&output), [7.0; 12]);
    assert_eq!(floats(&weights), [3.0; 6]);
    assert_eq!(floats(&short), [0.0; 3]);
}
