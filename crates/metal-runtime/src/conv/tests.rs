use super::*;
use crate::measurement::gpu_test_lock;
use crate::msl;
use crate::testing::{Gpu, Random, floats, largest_difference};

fn kernel(gpu: &Gpu) -> ConvKernel {
    ConvKernel::new(&gpu.device, &gpu.library, InferenceError::Inference).unwrap()
}

#[test]
fn each_token_adds_up_the_inputs_its_taps_reach() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CAUSAL_CONV) else {
        return;
    };
    let kernel = kernel(&gpu);
    let random = &mut Random(22);
    for (channels, taps, dilation) in [(300, 4, 1), (257, 4, 3), (5, 3, 2), (9, 1, 1), (1, 2, 5)] {
        let sizes = ConvSizes {
            channels,
            taps,
            dilation,
        };
        let weights = random.grid(channels * taps, 1.0 / 64.0);
        for activation in [ConvActivation::None, ConvActivation::Silu] {
            let conv = CausalConv::new(&gpu.buffer(&weights), sizes, activation).unwrap();
            assert_eq!(conv.kept_values(), (taps - 1) * dilation * channels);
            // Neither a new buffer nor the one of an earlier sequence is cleared.
            let kept = gpu.buffer(&vec![f32::NAN; conv.kept_values() + 1]);
            for length in [23, 4] {
                let inputs = random.grid(length * channels, 1.0 / 32.0);
                let inputs: Vec<&[f32]> = inputs.chunks_exact(channels).collect();
                for token in 0..length {
                    let input = gpu.buffer(&[&[f32::NAN], inputs[token]].concat());
                    let output = gpu.buffer(&vec![7.0f32; channels + 2]);
                    let at = |buffer| At { buffer, offset: 4 };
                    gpu.run(|enc| {
                        kernel
                            .encode(enc, &conv, token, at(&input), &kept, at(&output))
                            .unwrap();
                    });
                    let expected: Vec<f64> = (0..channels)
                        .map(|n| {
                            let sum: f64 = (0..taps)
                                .filter_map(|tap| {
                                    let at = token.checked_sub((taps - 1 - tap) * dilation)?;
                                    let weight = f64::from(weights[n * taps + tap]);
                                    Some(weight * f64::from(inputs[at][n]))
                                })
                                .sum();
                            match activation {
                                ConvActivation::None => sum,
                                ConvActivation::Silu => sum / (1.0 + (-sum).exp()),
                            }
                        })
                        .collect();
                    let output = floats(&output);
                    let difference = largest_difference(&output[1..=channels], &expected);
                    // Sums of these values are exact in 32 bits.
                    let limit = match activation {
                        ConvActivation::None => 0.0,
                        ConvActivation::Silu => 1e-5,
                    };
                    assert!(
                        difference <= limit,
                        "{sizes:?}, {activation:?}, token {token} of {length}: {difference}"
                    );
                    assert_eq!([output[0], output[channels + 1]], [7.0; 2]);
                }
            }
            assert!(floats(&kept)[conv.kept_values()].is_nan());
        }
    }
}

#[test]
fn sizes_that_do_not_fit_are_refused() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CAUSAL_CONV) else {
        return;
    };
    let words = |count: usize| gpu.buffer(&vec![0.0f32; count]);
    let (w8, w16, o8) = (words(8), words(16), words(8));
    let conv = |weights, [channels, taps, dilation]: [usize; 3]| {
        let sizes = ConvSizes {
            channels,
            taps,
            dilation,
        };
        CausalConv::new(weights, sizes, ConvActivation::None)
    };
    let large = u32::MAX as usize;
    for (sizes, expected) in [
        ([4, 4, 1], true),
        ([4, 4, 9], true),
        ([4, 5, 1], false),
        ([0, 4, 1], false),
        ([4, 0, 1], false),
        ([4, 4, 0], false),
        ([1, 1, large + 1], false),
        ([1, 2, large + 1], false),
        ([2, 2, large], false),
        ([usize::MAX, 4, 1], false),
    ] {
        assert_eq!(conv(&w16, sizes).is_ok(), expected, "{sizes:?}");
    }
    // 2 channels have 6 weights and keep 4 rows: 8 values.
    let f8 = words(8);
    let conv = conv(&f8, [2, 3, 2]).unwrap();
    let kernel = kernel(&gpu);
    let at = |buffer, offset| At { buffer, offset };
    let mut results = Vec::new();
    gpu.run(|enc| {
        let mut check = |name, expected: bool, input, kept, output| {
            let result = kernel.encode(enc, &conv, 0, input, kept, output);
            results.push((name, expected, result.is_ok()));
        };
        let short = words(7);
        check("fits", true, at(&o8, 0), &w8, at(&o8, 8));
        check("input", false, at(&o8, 28), &w8, at(&o8, 0));
        check("output", false, at(&o8, 0), &w8, at(&o8, 28));
        check("kept", false, at(&o8, 0), &short, at(&o8, 8));
        check("overlap", false, at(&o8, 0), &w8, at(&o8, 4));
        check("input in kept", false, at(&w16, 28), &w16, at(&o8, 0));
        check("input after kept", true, at(&w16, 32), &w16, at(&o8, 0));
        check("output in kept", false, at(&o8, 0), &w16, at(&w16, 28));
        check("output after kept", true, at(&o8, 0), &w16, at(&w16, 32));
        check("weights kept", false, at(&o8, 0), &f8, at(&o8, 8));
        check("output in weights", false, at(&o8, 0), &w8, at(&f8, 20));
        check("output after weights", true, at(&o8, 0), &w8, at(&f8, 24));
        for (name, expected, kept) in [
            ("two rows", true, &w8),
            ("two rows, weights kept", false, &f8),
        ] {
            let (input, output) = (at(&o8, 0), at(&o8, 16));
            let result = kernel.encode_rows(enc, &conv, 0, 2, input, kept, output);
            results.push((name, expected, result.is_ok()));
        }
    });
    for (name, expected, result) in results {
        assert_eq!(result, expected, "{name}");
    }
}

#[test]
fn a_group_wraps_the_filter_like_its_steps() {
    use crate::testing::bits;
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CAUSAL_CONV) else {
        return;
    };
    let kernel = kernel(&gpu);
    let mut random = Random(326);
    let channels = 257;
    for (taps, dilation) in [(4, 1), (3, 3), (1, 1)] {
        let weights = gpu.buffer(&random.grid(channels * taps, 1.0 / 64.0));
        let conv = CausalConv::new(
            &weights,
            ConvSizes {
                channels,
                taps,
                dilation,
            },
            ConvActivation::Silu,
        )
        .unwrap();
        let ring = || gpu.buffer(&vec![f32::NAN; conv.kept_values() + 1]);
        let (a, b) = (ring(), ring());
        let values = 23 * channels;
        let all = gpu.buffer(&random.grid(values, 1.0 / 32.0));
        let short = gpu.buffer(&vec![0f32; values - 1]);
        let single = gpu.buffer(&vec![7f32; values + 1]);
        let grouped = gpu.buffer(&vec![7f32; values + 1]);
        // A panic inside `run` would drop an open encoder, which ends the process without a message.
        let (mut too_large, mut refused) = (None, Vec::new());
        gpu.run(|enc| {
            let large = u32::MAX as usize / channels + 1;
            too_large = kernel
                .encode_rows(enc, &conv, 0, large, &all, &b, &grouped)
                .err();
            for (n, input, output) in [
                (0, &all, &grouped),
                (usize::MAX, &all, &grouped),
                (23, &short, &grouped),
                (23, &all, &short),
                (23, &all, &all),
            ] {
                let result = kernel.encode_rows(enc, &conv, 0, n, input, &b, output);
                refused.push(result.is_err());
            }
            for row in 0..23 {
                let at = |buffer| At {
                    buffer,
                    offset: (4 * row * channels) as u64,
                };
                kernel
                    .encode(enc, &conv, row, at(&all), &a, at(&single))
                    .unwrap();
            }
            for (start, n) in [(0, 3), (3, 17), (20, 3)] {
                let at = |buffer| At {
                    buffer,
                    offset: (4 * start * channels) as u64,
                };
                kernel
                    .encode_rows(enc, &conv, start, n, at(&all), &b, at(&grouped))
                    .unwrap();
            }
        });
        let error = too_large.unwrap().to_string();
        assert!(error.contains("exceeds u32 indexing"), "{error}");
        assert_eq!(refused, [true; 5]);
        assert!(floats(&single).iter().all(|x| x.is_finite()));
        assert_eq!(bits(&floats(&single)), bits(&floats(&grouped)));
        assert_eq!(bits(&floats(&a)), bits(&floats(&b)));
        assert_eq!(floats(&grouped)[values], 7.0);
    }
}
