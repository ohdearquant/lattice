//! Keep the former one-token dispatch independent of the decoder library.

use lattice_metal_runtime::{bind, compile_library, scalar, simd_pipeline};
use metal::{ComputePipelineState, MTLSize};

use super::*;

fn old_step(
    enc: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    buffers: [&Buffer; 9],
    params: &LinearParams,
) {
    enc.set_compute_pipeline_state(pipeline);
    for (i, buffer) in (0..).zip(buffers) {
        bind(enc, i, buffer);
    }
    scalar(enc, 9, params);
    enc.dispatch_thread_groups(
        MTLSize::new(u64::from(params.value_heads), 1, 1),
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
    let kernels = Kernels::new(device, HistoryFormat::F32).unwrap();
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
    println!(
        "qwen4_linear_scan maxTotalThreadsPerThreadgroup = {}",
        kernels.scan_threads()
    );
    for (kw, vw, h, heads) in [
        (37, 19, 2, 4),
        (128, 128, 16, 32),
        (256, 256, 1, 2),
        (31, 33, 3, 3),
        (1, 1, 1, 1),
    ] {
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
                key_width: kw as u32,
                value_width: vw as u32,
                key_heads: h as u32,
                value_heads: heads as u32,
                epsilon: 1e-6,
                silu_gate,
                count: 1,
            };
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
                            &params,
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
