//! Keep the former one-token dispatch independent of the decoder library.

use lattice_metal_runtime::{compile_library, scalar, simd_pipeline};
use metal::{ComputePipelineState, MTLSize};

use super::*;

fn old_step(
    enc: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    buffers: [&Buffer; 9],
    params: &[u32; 7],
    row: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    let [kw, vw, h, heads, _, _, _] = *params;
    let values = vw * heads;
    let steps = [
        2 * kw * h + values,
        values,
        heads,
        heads,
        0,
        0,
        0,
        0,
        values,
    ];
    for (i, (buffer, stride)) in (0..).zip(buffers.into_iter().zip(steps)) {
        enc.set_buffer(i, Some(buffer), 4 * row as u64 * u64::from(stride));
    }
    scalar(enc, 9, params);
    enc.dispatch_thread_groups(
        MTLSize::new(u64::from(heads), 1, 1),
        MTLSize::new(128, 1, 1),
    );
}

fn exact(expected: &[f32], actual: &[f32], what: &str) {
    assert_eq!(expected.len(), actual.len(), "{what}");
    for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
        assert!(a.is_finite(), "{what} at {i}: {a}");
        assert_eq!(a.to_bits(), b.to_bits(), "{what} at {i}: {a} vs {b}");
    }
}

pub(super) fn compare(device: &Device) {
    let context = Context::new(device).unwrap();
    let source = include_str!("linear_step.metal");
    let library = compile_library(device, source, InferenceError::Inference).unwrap();
    let old = simd_pipeline(
        device,
        &library,
        "qwen4_linear_attention",
        128,
        InferenceError::Inference,
    )
    .unwrap();
    for (kw, vw, h, heads) in [
        (37, 19, 2, 4),
        (128, 128, 16, 32),
        (256, 256, 1, 2),
        (31, 33, 3, 3),
        (1, 1, 1, 1),
    ] {
        let mut config = published().linear_attention;
        config.key_head_dim = kw;
        config.value_head_dim = vw;
        config.num_key_heads = h;
        config.num_value_heads = heads;
        let kernels = Kernels::new(device, HistoryFormat::F32, &config).unwrap();
        println!(
            "qwen4_linear_scan K={kw} V={vw} maxTotalThreadsPerThreadgroup = {}",
            kernels.scan_threads()
        );
        if (kw, vw, h, heads) == (128, 128, 16, 32) {
            prefixes(device, &context, &kernels, &old);
        }
        let n = 11;
        let (keys, values) = (kw * h, vw * heads);
        let width = keys * 2 + values;
        let initial = spread(values * kw, 8);
        let mut qkv = spread(n * width, 5);
        let mut zeros = qkv.clone();
        // Only the offending head may be zeroed. Leave the other entries of that head nonzero.
        for (row, start, bad) in [
            (3, 0, f32::NAN),
            (5, 2 * keys - kw, f32::INFINITY),
            (7, keys, 1e20),
        ] {
            let offset = row * width + start;
            qkv[offset + kw - 1] = bad;
            zeros[offset..offset + kw].fill(0.0);
        }
        let z = spread(n * values, 73);
        let a = spread(n * heads, 79);
        let b = spread(n * heads, 811);
        let fixed =
            [spread(heads, 12), spread(heads, 13), spread(vw, 14)].map(|x| buffer(device, &x));
        let [rate, bias, gamma] = &fixed;
        for silu_gate in [0, 1] {
            let params = LinearParams {
                epsilon: 1e-6,
                silu_gate,
                count: 1,
            };
            let legacy = [
                kw as u32,
                vw as u32,
                h as u32,
                heads as u32,
                params.epsilon.to_bits(),
                silu_gate,
                1,
            ];
            let grouped = |x: &[f32]| {
                let inputs = [x, &z, &a, &b].map(|v| buffer(device, v));
                let [q, g, d, w] = &inputs;
                let memory = buffer(device, &initial);
                let out = buffer(device, &vec![f32::NAN; values * n]);
                context
                    .run(|enc| {
                        kernels.linear_attention(
                            enc,
                            [q, g, d, w, rate, bias, gamma, &memory, &out],
                            &LinearParams {
                                count: n as u32,
                                ..params
                            },
                        );
                        Ok(())
                    })
                    .unwrap();
                (read(&out, values * n), read(&memory, initial.len()))
            };
            let (all, final_state) = grouped(&qkv);
            let (clean, state) = grouped(&zeros);
            exact(&clean, &all, "nonfinite readout");
            exact(&state, &final_state, "nonfinite state");

            let before = buffer(device, &initial);
            let now = buffer(device, &initial);
            for r in 0..n {
                let row = || {
                    [
                        buffer(device, &qkv[r * width..(r + 1) * width]),
                        buffer(device, &z[r * values..(r + 1) * values]),
                        buffer(device, &a[r * heads..(r + 1) * heads]),
                        buffer(device, &b[r * heads..(r + 1) * heads]),
                        buffer(device, &vec![f32::NAN; values]),
                    ]
                };
                let control = row();
                let single = row();
                context
                    .run(|enc| {
                        let [x, g, d, w, o] = &control;
                        old_step(
                            enc,
                            &old,
                            [x, g, d, w, rate, bias, gamma, &before, o],
                            &legacy,
                            0,
                        );
                        let [x, g, d, w, o] = &single;
                        kernels.linear_attention(
                            enc,
                            [x, g, d, w, rate, bias, gamma, &now, o],
                            &params,
                        );
                        Ok(())
                    })
                    .unwrap();
                let expected = read(&control[4], values);
                let case = format!("K={kw} V={vw} SiLU={silu_gate} row={r}");
                exact(
                    &expected,
                    &read(&single[4], values),
                    &format!("single output {case}"),
                );
                exact(
                    &expected,
                    &all[r * values..(r + 1) * values],
                    &format!("grouped output {case}"),
                );
                exact(
                    &read(&before, initial.len()),
                    &read(&now, initial.len()),
                    &format!("single state {case}"),
                );
            }
            exact(&read(&before, initial.len()), &final_state, "grouped state");
            println!("old vs single vs grouped: K={kw} V={vw} SiLU={silu_gate} rows={n}");
        }
    }
}

// The earlier step and the grouped call consume independent states. Replay only
// the new rows of the reference, but restart the grouped arm at each length.
fn prefixes(device: &Device, ctx: &Context, kernels: &Kernels, old: &ComputePipelineState) {
    use lattice_metal_runtime::At;
    const LENGTHS: [usize; 17] = [
        1, 2, 7, 8, 11, 31, 32, 33, 63, 64, 65, 255, 256, 257, 784, 1023, 1024,
    ];
    const N: usize = 1024;
    const GUARD: usize = 16;
    const MEMORY: usize = 4096 * 128;
    let mut qkv = spread(8192 * N, 5);
    qkv[32 * 8192 + 127] = f32::NAN;
    qkv[255 * 8192 + 4095] = f32::INFINITY;
    qkv[(N - 1) * 8192 + 2048] = 1e20;
    let data = [
        qkv,
        spread(N * 4096, 73),
        spread(N * 32, 79),
        spread(N * 32, 811),
        spread(32, 12),
        spread(32, 13),
        spread(128, 14),
        spread(MEMORY, 8),
        vec![f32::NAN; N * 4096],
    ];
    let alloc = |n| floats(device, "linear prefixes", &[n]).unwrap();
    let buffers = data.each_ref().map(|s| alloc(s.len() + GUARD));
    let guards = alloc(9 * GUARD);
    for gate in [0, 1] {
        let params = LinearParams {
            epsilon: 1e-6,
            silu_gate: gate,
            count: 1,
        };
        let legacy = [128, 128, 16, 32, params.epsilon.to_bits(), gate, 1];
        let before = buffer(device, &data[7]);
        let expected = buffer(device, &data[8]);
        let mut control = buffers.each_ref();
        control[7] = &before;
        control[8] = &expected;
        let mut first = 0;
        for rows in LENGTHS {
            let lengths = [
                rows * 8192,
                rows * 4096,
                rows * 32,
                rows * 32,
                32,
                32,
                128,
                MEMORY,
                rows * 4096,
            ];
            for (i, (dst, src)) in buffers.iter().zip(&data).enumerate() {
                write_at(dst, 0, &src[..lengths[i]]);
                let tail: [f32; GUARD] = std::array::from_fn(|j| (1 + i * GUARD + j) as f32);
                write_at(dst, lengths[i], &tail);
            }
            write_at(&guards, 0, &[f32::NAN; 9 * GUARD]);
            ctx.run(|enc| {
                for row in first..rows {
                    old_step(enc, old, control, &legacy, row);
                }
                kernels.linear_attention(
                    enc,
                    buffers.each_ref(),
                    &LinearParams {
                        count: rows as u32,
                        ..params
                    },
                );
                for (i, buf) in buffers.iter().enumerate() {
                    let src = At {
                        buffer: buf,
                        offset: (lengths[i] * 4) as u64,
                    };
                    let dst = At {
                        buffer: &guards,
                        offset: (i * GUARD * 4) as u64,
                    };
                    kernels.copy(enc, src, dst, GUARD)?;
                }
                Ok(())
            })
            .unwrap();
            for (i, v) in read(&guards, 9 * GUARD).iter().enumerate() {
                assert_eq!(
                    *v,
                    (i + 1) as f32,
                    "prefix guard slot {} rows={rows}",
                    i / GUARD
                );
            }
            exact(
                &read(&expected, lengths[8]),
                &read(&buffers[8], lengths[8]),
                &format!("prefix output rows={rows} gate={gate}"),
            );
            exact(
                &read(&before, MEMORY),
                &read(&buffers[7], MEMORY),
                &format!("prefix state rows={rows} gate={gate}"),
            );
            println!("linear prefix rows={rows} SiLU={gate}");
            first = rows;
        }
    }
}

#[test]
fn no_later_reader_needs_the_linear_inputs() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let r = reference();
    let mut clean = load(&device, r, HistoryFormat::F16);
    let mut marked = load(&device, r, HistoryFormat::F16);
    let mut a = clean.sequence(r.steps.len()).unwrap();
    let mut b = marked.sequence(r.steps.len()).unwrap();
    let s = &marked.streams;
    let lengths = [&s.scratch[1], &s.alpha, &s.beta].map(|x| (x.length() / 4) as usize);
    for layer in &mut marked.layers {
        if let Mixer::Linear(linear) = &mut layer.mixer {
            let poison = buffer(&device, &vec![f32::NAN; *lengths.iter().max().unwrap()]);
            let seen = lengths.map(|n| buffer(&device, &vec![0.0; n]));
            linear.poison_inputs = Some((poison, seen));
        }
    }
    fn snapshots(decoder: &Decoder) -> impl Iterator<Item = &[Buffer; 3]> {
        decoder
            .layers
            .iter()
            .filter_map(|layer| match &layer.mixer {
                Mixer::Linear(linear) => Some(&linear.poison_inputs.as_ref().unwrap().1),
                Mixer::Sparse(_) => None,
            })
    }
    assert!(snapshots(&marked).count() >= 2);
    let config = &r.config.text.linear_attention;
    let projected = 2 * config.key_width() + config.value_width();
    let retained = |seq: &Sequence| {
        let kept = seq.tokens().min(config.conv_kernel - 1) * projected;
        let mut values = Vec::new();
        for layer in &seq.layers {
            if let MixerState::Linear(linear) = &layer.mixer {
                values.extend(read(&linear.memory, (linear.memory.length() / 4) as usize));
                values.extend(read(&linear.filter, kept));
            }
        }
        values
    };
    for (i, (input, _)) in r.steps.iter().enumerate() {
        // Re-arm the witness so a skipped overwrite cannot inherit a previous step's pass.
        for seen in snapshots(&marked) {
            for (buf, n) in seen.iter().zip(lengths) {
                write_at(buf, 0, &vec![0.0; n]);
            }
        }
        let expected = clean.step(&mut a, *input).unwrap();
        let actual = marked.step(&mut b, *input).unwrap();
        for seen in snapshots(&marked) {
            for ((buf, n), name) in seen.iter().zip(lengths).zip(["qkv", "alpha", "beta"]) {
                assert!(
                    n > 0 && read(buf, n).iter().all(|x| x.is_nan()),
                    "{name} not overwritten at {i}"
                );
            }
        }
        assert_eq!(expected.choices, actual.choices, "poison choices {i}");
        exact(
            &expected.logits,
            &actual.logits,
            &format!("poison logits {i}"),
        );
        let before = retained(&a);
        assert!(!before.is_empty());
        exact(&before, &retained(&b), &format!("poison retained {i}"));
    }
    assert_eq!(b.tokens(), r.steps.len());
    println!("consumed qkv alpha beta: {} steps", b.tokens());
}
