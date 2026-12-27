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
                    let mut result = None;
                    gpu.run(|enc| {
                        result =
                            Some(kernel.encode(enc, &conv, token, at(&input), &kept, at(&output)));
                    });
                    result.unwrap().unwrap();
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
        let mut accepted = Vec::new();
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
                accepted.push(kernel.encode(enc, &conv, row, at(&all), &a, at(&single)));
            }
            for (start, n) in [(0, 3), (3, 17), (20, 3)] {
                let at = |buffer| At {
                    buffer,
                    offset: (4 * start * channels) as u64,
                };
                accepted.push(kernel.encode_rows(enc, &conv, start, n, at(&all), &b, at(&grouped)));
            }
        });
        for result in accepted {
            result.unwrap();
        }
        let error = too_large.unwrap().to_string();
        assert!(error.contains("exceeds u32 indexing"), "{error}");
        assert_eq!(refused, [true; 5]);
        assert!(floats(&single).iter().all(|x| x.is_finite()));
        assert_eq!(bits(&floats(&single)), bits(&floats(&grouped)));
        assert_eq!(bits(&floats(&a)), bits(&floats(&b)));
        assert_eq!(floats(&grouped)[values], 7.0);
    }
}

fn check_options(
    gpu: &Gpu,
    mode: ConvMode,
    [channels, taps, dilation, heads]: [usize; 4],
    activation: ConvActivation,
    skip: Option<f32>,
) {
    use crate::testing::bits;
    let kernel =
        ConvKernel::with_mode(&gpu.device, &gpu.library, mode, InferenceError::Inference).unwrap();
    let dynamic = matches!(mode, ConvMode::TokenTaps | ConvMode::TokenTapsAndSkip);
    let mut random = Random(931);
    let weights = random.grid(channels * taps, 1.0 / 96.0);
    // Dynamic convolutions publish [lag, channel] with the newest tap first.
    let stored = if dynamic {
        let reordered: Vec<_> = (0..channels * taps)
            .map(|i| weights[(taps - 1 - i % taps) * channels + i / taps])
            .collect();
        gpu.buffer(&reordered)
    } else {
        gpu.buffer(&weights)
    };
    let sizes = ConvSizes {
        channels,
        taps,
        dilation,
    };
    let mut conv = CausalConv::new(&stored, sizes, activation).unwrap();
    let bias = (mode == ConvMode::Bias).then(|| random.grid(channels, 1.0 / 48.0));
    if let Some(bias) = &bias {
        conv = conv.with_bias(&gpu.buffer(bias)).unwrap();
    }
    for rows in [1, 3, 12, 64, 1024] {
        let mut x = random.grid(rows * channels + 1, 1.0 / 80.0);
        let mut plus = random.grid(rows * heads * taps + 1, 1.0 / 128.0);
        x[0] = f32::NAN;
        plus[0] = f32::NAN;
        let input = gpu.buffer(&x);
        let extra = gpu.buffer(&plus);
        let ring = || gpu.buffer(&vec![f32::NAN; conv.kept_values() + 1]);
        let output = || gpu.buffer(&vec![17.0f32; rows * channels + 2]);
        let (a, b, single, grouped) = (ring(), ring(), output(), output());
        let mut results = Vec::new();
        gpu.run(|enc| {
            let mut run = |start: usize, count, kept, out| {
                let at = |buffer, width: usize| At {
                    buffer,
                    offset: 4 * (1 + start * width) as u64,
                };
                let additions = dynamic.then_some((heads, at(&extra, heads * taps)));
                results.push(kernel.encode_with_options(
                    enc,
                    &conv,
                    start,
                    count,
                    at(&input, channels),
                    kept,
                    at(out, channels),
                    skip,
                    additions,
                ));
            };
            for start in 0..rows {
                run(start, 1, &a, &single);
            }
            if rows == 12 {
                run(0, 3, &b, &grouped);
                run(3, 5, &b, &grouped);
                run(8, 4, &b, &grouped);
            } else {
                run(0, rows, &b, &grouped);
            }
        });
        for result in results {
            result.unwrap();
        }
        let y = floats(&grouped);
        assert_eq!([y[0], y[rows * channels + 1]], [17.0; 2]);
        assert!(
            y.iter()
                .zip(floats(&single))
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "{mode:?} {sizes:?} {rows} rows"
        );
        assert_eq!(bits(&floats(&a)), bits(&floats(&b)));
        assert!(floats(&a)[conv.kept_values()].is_nan());
        let mut peak = 0.0_f64;
        let mut diff = 0.0_f64;
        for (i, &actual) in y[1..=rows * channels].iter().enumerate() {
            let (t, c) = (i / channels, i % channels);
            let head = c / (channels / heads);
            let mut sum = bias.as_ref().map_or(0.0, |bias| f64::from(bias[c]));
            for lag in 0..taps {
                let Some(row) = t.checked_sub(lag * dilation) else {
                    break;
                };
                let w = if dynamic {
                    f64::from(weights[lag * channels + c])
                        + f64::from(plus[1 + (t * heads + head) * taps + lag])
                } else {
                    f64::from(weights[(c + 1) * taps - 1 - lag])
                };
                sum += w * f64::from(x[1 + row * channels + c]);
            }
            if let Some(divisor) = skip {
                sum = (sum + f64::from(x[1 + i])) / f64::from(divisor);
            }
            if activation == ConvActivation::Silu {
                sum /= 1.0 + (-sum).exp();
            }
            assert!(actual.is_finite(), "{mode:?} {t} {c}");
            peak = peak.max(sum.abs());
            diff = diff.max((f64::from(actual) - sum).abs());
        }
        assert!(
            diff <= peak * 1e-5,
            "{mode:?} {sizes:?} {rows} rows: {diff} with peak {peak}"
        );
    }
}

#[test]
fn all_tap_and_skip_options_match_the_input_history() {
    use ConvMode::{Bias, Plain, Skip, TokenTaps, TokenTapsAndSkip};
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CAUSAL_CONV) else {
        return;
    };
    for mode in [Plain, Bias, Skip, TokenTaps, TokenTapsAndSkip] {
        let skip = matches!(mode, Skip | TokenTapsAndSkip).then_some(2.75);
        check_options(&gpu, mode, [15, 4, 2, 3], ConvActivation::Silu, skip);
    }
    check_options(
        &gpu,
        TokenTapsAndSkip,
        [5, 1, 1, 5],
        ConvActivation::None,
        Some(3.0_f32.sqrt()),
    );
    check_options(&gpu, Bias, [5, 1, 1, 1], ConvActivation::None, None);
}

#[test]
fn published_widths_match_the_input_history() {
    use ConvMode::{Bias, Plain, Skip, TokenTapsAndSkip};
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CAUSAL_CONV) else {
        return;
    };
    for width in [1024, 2304] {
        check_options(
            &gpu,
            Skip,
            [width, 4, 1, 1],
            ConvActivation::None,
            Some(5.0_f32.sqrt()),
        );
    }
    check_options(
        &gpu,
        TokenTapsAndSkip,
        [1024, 4, 1, 8],
        ConvActivation::None,
        Some(3.0),
    );
    for (mode, dilation) in [(Plain, 1), (Plain, 3), (Bias, 1)] {
        check_options(
            &gpu,
            mode,
            [8192, 4, dilation, 1],
            ConvActivation::Silu,
            None,
        );
    }
}

#[test]
fn invalid_options_and_ranges_leave_buffers_untouched() {
    use ConvMode::{Bias, Plain, Skip, TokenTaps, TokenTapsAndSkip};
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CAUSAL_CONV) else {
        return;
    };
    let [weights, input, kept, output, extra, bias] =
        [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].map(|x| gpu.buffer(&[x; 24]));
    let short = gpu.buffer(&[0u8; 31]);
    let short_taps = gpu.buffer(&[0u8; 47]);
    let sizes = ConvSizes {
        channels: 4,
        taps: 3,
        dilation: 1,
    };
    let make = |w| CausalConv::new(w, sizes, ConvActivation::None);
    assert!(make(&short_taps).is_err());
    let conv = make(&weights).unwrap();
    let three = gpu.buffer(&[0.0f32; 3]);
    assert!(make(&weights).unwrap().with_bias(&three).is_err());
    let biased = |bias| make(&weights).unwrap().with_bias(bias).unwrap();
    let at = |buffer, offset| At { buffer, offset };
    let (x, y, t) = (at(&input, 0), at(&output, 0), at(&extra, 0));
    let taps = Some((2, t));
    let cases = [
        (Plain, None, None),
        (Skip, Some(3.0), None),
        (TokenTaps, None, taps),
        (TokenTapsAndSkip, Some(3.0), taps),
    ];
    let mut results = Vec::new();
    for (mode, _, _) in cases {
        let kernel =
            ConvKernel::with_mode(&gpu.device, &gpu.library, mode, InferenceError::Inference)
                .unwrap();
        gpu.run(|enc| {
            for (other, skip, plus) in cases {
                if mode != other {
                    results.push((
                        "mode",
                        kernel.encode_with_options(enc, &conv, 0, 2, x, &kept, y, skip, plus),
                    ));
                }
                // No kernel combines a bias with another option.
                results.push((
                    "bias",
                    kernel.encode_with_options(enc, &biased(&bias), 0, 2, x, &kept, y, skip, plus),
                ));
            }
            if mode != TokenTapsAndSkip {
                return;
            }
            let mut check = |name, count, divisor, heads, input, ring, output, additions| {
                results.push((
                    name,
                    kernel.encode_with_options(
                        enc,
                        &conv,
                        0,
                        count,
                        input,
                        ring,
                        output,
                        Some(divisor),
                        Some((heads, additions)),
                    ),
                ));
            };
            for divisor in [0.0, -1.0, f32::NAN, f32::INFINITY] {
                check("divisor", 2, divisor, 2, x, &kept, y, t);
            }
            for heads in [0, 3, 5, usize::MAX] {
                check("heads", 2, 3.0, heads, x, &kept, y, t);
            }
            check("empty", 0, 3.0, 2, x, &kept, y, t);
            check(
                "token tap count",
                u32::MAX as usize / 6 + 1,
                3.0,
                2,
                x,
                &kept,
                y,
                t,
            );
            for (name, a, b, c, d) in [
                ("input short", at(&short, 0), &kept, y, t),
                ("kept short", x, &short, y, t),
                ("output short", x, &kept, at(&short, 0), t),
                ("token taps short", x, &kept, y, at(&short_taps, 0)),
                ("input alignment", at(&input, 2), &kept, y, t),
                ("output alignment", x, &kept, at(&output, 2), t),
                ("taps alignment", x, &kept, y, at(&extra, 2)),
                ("taps offset", x, &kept, y, at(&extra, u64::MAX - 3)),
                ("taps vs output", x, &kept, y, at(&output, 28)),
                ("taps vs kept", x, &kept, y, at(&kept, 28)),
                ("input vs output", at(&output, 28), &kept, y, t),
                ("input vs kept", at(&kept, 28), &kept, y, t),
                ("output vs kept", x, &kept, at(&kept, 28), t),
                ("weights vs kept", x, &weights, y, t),
                ("weights vs output", x, &kept, at(&weights, 44), t),
            ] {
                check(name, 2, 3.0, 2, a, b, c, d);
            }
        });
    }
    let kernel =
        ConvKernel::with_mode(&gpu.device, &gpu.library, Bias, InferenceError::Inference).unwrap();
    gpu.run(|enc| {
        for (_, skip, plus) in cases {
            for (name, conv) in [("no bias", &conv), ("bias option", &biased(&bias))] {
                if name == "no bias" || skip.is_some() || plus.is_some() {
                    let result =
                        kernel.encode_with_options(enc, conv, 0, 2, x, &kept, y, skip, plus);
                    results.push((name, result));
                }
            }
        }
        for (name, conv) in [
            ("bias vs kept", biased(&kept)),
            ("bias vs output", biased(&output)),
        ] {
            results.push((name, kernel.encode_rows(enc, &conv, 0, 2, x, &kept, y)));
        }
    });
    for (name, result) in results {
        let Err(error) = result else {
            panic!("accepted {name}");
        };
        if name == "token tap count" {
            assert!(
                error
                    .to_string()
                    .contains("convolution token taps exceeds u32"),
                "{error}"
            );
        }
    }
    for (i, buffer) in [&weights, &input, &kept, &output, &extra, &bias]
        .iter()
        .enumerate()
    {
        assert_eq!(floats(buffer), [(i + 1) as f32; 24]);
    }
    assert_eq!(floats(&short), [0.0; 7]);
}
