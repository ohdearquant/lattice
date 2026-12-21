//! One Qwen3.5 d256/g4 attention dispatch per command buffer on synthetic data.
//! Compare the last 512 query rows ending at BENCH_CACHE_LEN (default sweep
//! 8192, 16384, 32768, 32785). BENCH_ROUNDS sets timed pairs per case (8).
//! Run with --release --features metal-gpu,bench-internals,qwen35 on macOS.

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("bench_prefill_attention_tile requires macOS and Metal");
    std::process::exit(1);
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();
    run()
}

#[cfg(any(target_os = "macos", test))]
fn setting(name: &str, value: Option<&str>, min: u32, max: u32) -> Result<Option<u32>, String> {
    value
        .map(|s| {
            s.parse()
                .ok()
                .filter(|n| (min..=max).contains(n))
                .ok_or_else(|| format!("{name} must be an integer in {min}..={max}"))
        })
        .transpose()
}

#[cfg(any(target_os = "macos", test))]
fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_unstable_by(f64::total_cmp);
    let n = samples.len();
    (samples[(n - 1) / 2] + samples[n / 2]) * 0.5
}

#[cfg(any(target_os = "macos", test))]
fn check(a: &[f32], b: &[f32]) -> Result<f32, String> {
    if a.len() != b.len() {
        return Err("different output lengths".into());
    }
    let mut peak = 0.0_f32;
    let mut gap = 0.0_f32;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let delta = (x - y).abs();
        if !delta.is_finite() || delta > 4e-6 {
            return Err(format!("coordinate {i}: current={x} tile={y}"));
        }
        peak = peak.max(x.abs());
        gap = gap.max(delta);
    }
    if peak == 0.0 {
        return Err("no signal in baseline".into());
    }
    Ok(gap)
}

#[cfg(target_os = "macos")]
fn run() -> Result<(), String> {
    use lattice_inference_core::InferenceError::{Inference, InvalidInput};
    use lattice_metal_runtime::measurement::completed_command_buffer_gpu_ms;
    use lattice_metal_runtime::{
        BufferPolicy, UploadCopy, ZeroLengthPolicy, bind, make_pipeline, scalar, upload,
    };
    use lattice_model_qwen35::forward::metal_qwen35::bench_support::PREFILL_ATTENTION_SOURCES;
    use lattice_weights::half_bits::f32_to_f16_bits;
    use metal::{CompileOptions, Device, Library, MTLSize};
    use std::time::Instant;

    const ROWS: u32 = 512;
    const OUTPUT: usize = ROWS as usize * 2048;
    let knob = |name: &str, min, max| {
        let raw = std::env::var_os(name);
        let value = raw
            .as_deref()
            .map(|s| s.to_str().ok_or_else(|| format!("invalid {name}")))
            .transpose()?;
        setting(name, value, min, max)
    };
    // Bound each full-precision cache buffer to 128 MiB.
    let lengths = match knob("BENCH_CACHE_LEN", ROWS, 65536)? {
        Some(n) => vec![n],
        None => vec![8192, 16384, 32768, 32785],
    };
    let rounds = knob("BENCH_ROUNDS", 1, 100)?.unwrap_or(8);
    let device = Device::system_default().ok_or("no Metal device")?;
    let queue = device.new_command_queue();
    let compile = |src: &str| device.new_library_with_source(src, &CompileOptions::new());
    let [current, tiled] = PREFILL_ATTENTION_SOURCES.map(compile);
    let (current, tiled) = (current?, tiled?);
    let send = |values: &[f32], label: &str| {
        let policy = BufferPolicy {
            zero_length: ZeroLengthPolicy::Exact,
            invalid: InvalidInput,
            runtime: Inference,
        };
        upload(&device, values, label, policy, UploadCopy::Direct).map_err(|e| e.to_string())
    };
    println!(
        "device={} rounds={rounds} rows={ROWS} d=256 q=8 kv=2",
        device.name()
    );
    for (kv, suffix) in [("f32", ""), ("f16", "_f16")] {
        let build = |lib: &Library, name: &str| {
            make_pipeline(&device, lib, &format!("{name}{suffix}"), 256, Inference)
                .map_err(|e| e.to_string())
        };
        let pipes = [
            build(&current, "prefill_attention_batched_causal_g4")?,
            build(&tiled, "prefill_attention_tile_g4")?,
        ];
        if pipes.iter().any(|p| p.thread_execution_width() != 32) {
            return Err("expected SIMD width 32".into());
        }
        for &n in &lengths {
            // Identical, exactly half-representable inputs across formats and arms.
            let mut seed = 42_u32;
            let mut next = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 24) as i8 as f32 / 128.0
            };
            let q = send(&(0..OUTPUT).map(|_| next()).collect::<Vec<_>>(), "q")?;
            let mut cache = |label: &str| {
                let len = n as usize * 512;
                // The checked shared upload copies 32-bit words verbatim.
                let data: Vec<_> = if suffix.is_empty() {
                    (0..len).map(|_| next()).collect()
                } else {
                    (0..len / 2)
                        .map(|_| {
                            let lo = u32::from(f32_to_f16_bits(next()));
                            let hi = u32::from(f32_to_f16_bits(next()));
                            f32::from_bits(lo | (hi << 16))
                        })
                        .collect()
                };
                send(&data, label)
            };
            let k = cache("keys")?;
            let v = cache("values")?;
            let poison = vec![f32::NAN; OUTPUT];
            let out = [send(&poison, "current")?, send(&poison, "tile")?];
            let base = n - ROWS;
            let dispatch = |arm: usize| {
                objc::rc::autoreleasepool(|| {
                    let start = Instant::now();
                    let cmd = queue.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(&pipes[arm]);
                    for (i, buf) in [&q, &k, &v, &out[arm]].into_iter().enumerate() {
                        bind(enc, i as u64, buf);
                    }
                    let args = [base, ROWS, n, 256, 8, 2, 2048, 512];
                    for (i, arg) in args.iter().enumerate() {
                        scalar(enc, 4 + i as u64, arg);
                    }
                    scalar(enc, 12, &0.0625_f32);
                    let height = [1_u64, 8][arm];
                    enc.dispatch_thread_groups(
                        MTLSize::new(2, u64::from(ROWS) / height, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                    let wall = start.elapsed().as_secs_f64() * 1e3;
                    completed_command_buffer_gpu_ms(cmd)
                        .map(|gpu| (gpu, wall))
                        .map_err(|e| e.to_string())
                })
            };
            let mut pairs = Vec::with_capacity(rounds as usize);
            let mut worst = 0.0_f32;
            for round in 0..=rounds {
                let mut samples = [(0.0, 0.0); 2];
                let first = (round as usize + 1) % 2;
                for arm in [first, 1 - first] {
                    samples[arm] = dispatch(arm)?;
                }
                // SAFETY: both uploads own OUTPUT aligned, initialized shared f32s.
                // Both GPU writers completed. Consume the slices in this iteration
                // before either buffer can be submitted again.
                let [a, b] = out.each_ref().map(|buf| unsafe {
                    std::slice::from_raw_parts(buf.contents().cast::<f32>(), OUTPUT)
                });
                let gap = check(a, b).map_err(|e| format!("kv={kv} n={n} round={round}: {e}"))?;
                worst = worst.max(gap);
                if round > 0 {
                    pairs.push(samples);
                }
            }
            for (i, [(a, aw), (b, bw)]) in pairs.iter().enumerate() {
                println!(
                    "kv={kv} n={n} pair={} first={} gpu_ms={a:.6},{b:.6} wall_ms={aw:.6},{bw:.6}",
                    i + 1,
                    ["current", "tile"][i % 2]
                );
            }
            let [a, b] = [0_usize, 1].map(|i| median(pairs.iter().map(|p| p[i].0).collect()));
            let [aw, bw] = [0_usize, 1].map(|i| median(pairs.iter().map(|p| p[i].1).collect()));
            println!(
                "kv={kv} n={n} base={base} max_abs={worst:.3e} current_gpu_ms={a:.6} tile_gpu_ms={b:.6} gpu_speedup={:.6} current_wall_ms={aw:.6} tile_wall_ms={bw:.6}",
                a / b
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_samples_cannot_pass_parity() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e-5] {
            assert!(check(&[0.5, 0.0], &[0.5, bad]).is_err());
            assert!(check(&[bad, 0.5], &[0.0, 0.5]).is_err());
        }
        assert!(check(&[1.0], &[1.0, 0.0]).is_err());
        assert!(check(&[0.0], &[0.0]).is_err());
        assert_eq!(check(&[1.0, 0.0], &[1.0, 1e-6]), Ok(1e-6));
    }

    #[test]
    fn bounds_and_medians() {
        let n = |s| setting("N", s, 512, 65536);
        assert!(setting("rounds", Some("0"), 1, 100).is_err());
        assert_eq!(n(None), Ok(None));
        assert_eq!(n(Some("32785")), Ok(Some(32785)));
        for bad in ["", "511", "65537", "-1", "x"] {
            assert!(n(Some(bad)).is_err());
        }
        assert_eq!(median(vec![9.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(vec![8.0, 1.0, 2.0, 4.0]), 3.0);
    }
}
