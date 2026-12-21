/// Benchmark: Qwen3.5-0.8B Q8 forward_prefill latency (512-token prompt).
/// Measures the gemm_q8_tiled simdgroup-matrix batch GEMM path on Q8_0 models.
///
/// Set BENCH_Q8_DRIFT=1 for a fixed-input Metal step vs batch comparison instead of timing.
///
/// Usage:
///   LATTICE_MODEL_DIR=~/.lattice/models/qwen3.5-0.8b \
///   cargo run --release --example bench_q8_prefill -p lattice-inference --features "f16,metal-gpu"
fn main() {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        eprintln!("bench_q8_prefill requires macOS + metal-gpu feature.");
        std::process::exit(1);
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    run();
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run() {
    use lattice_model_qwen35::forward::metal_qwen35::MetalQwen35State;
    use lattice_model_qwen35::model::qwen35::Qwen35Model;
    use std::time::Instant;

    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();

    let home = std::env::var("HOME").expect("HOME not set");
    let model_dir_str = std::env::var("LATTICE_MODEL_DIR")
        .unwrap_or_else(|_| format!("{home}/.lattice/models/qwen3.5-0.8b"));
    let dir = std::path::Path::new(&model_dir_str);

    if !dir.exists() {
        eprintln!("[bench] Model directory not found: {}", dir.display());
        eprintln!(
            "[bench] Set LATTICE_MODEL_DIR to a Q8 safetensors model directory \
             (e.g. ~/.lattice/models/qwen3.5-0.8b)"
        );
        std::process::exit(1);
    }

    eprintln!("[bench] Loading Q8 model from {} ...", dir.display());
    let t0 = Instant::now();
    let model = Qwen35Model::from_safetensors(dir).expect("from_safetensors failed");
    eprintln!(
        "[bench] Weights loaded in {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    let t1 = Instant::now();
    let mut state = MetalQwen35State::new(model.weights(), model.config(), 4096)
        .expect("MetalQwen35State::new failed — MSL compile or weight upload error");
    eprintln!(
        "[bench] GPU state initialized in {:.1}s",
        t1.elapsed().as_secs_f64()
    );

    let prompt = |n: usize| {
        (0u32..n as u32)
            .map(|i| 100 + (i % 1000))
            .collect::<Vec<_>>()
    };
    let drift = std::env::var_os("BENCH_Q8_DRIFT").unwrap_or_else(|| "0".into());
    assert!(
        drift == "0" || drift == "1",
        "BENCH_Q8_DRIFT must be 0 or 1"
    );
    if drift == "1" {
        use std::hash::{DefaultHasher, Hasher};
        let cfg = model.config();
        let shape = (
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_hidden_layers,
        );
        assert_eq!(shape, (1024, 3584, 24), "expected Qwen3.5-0.8B");
        assert_eq!((cfg.vocab_size, cfg.head_dim), (248_320, 256));
        if let Some(format) = std::env::var_os("LATTICE_QUANT_FORMAT") {
            let name = format.to_string_lossy().to_ascii_uppercase();
            assert!(matches!(name.as_str(), "Q8" | "Q8_0"), "expected Q8_0");
        }
        let kv_f16 = state.path_proof_snapshot().kv_f16;
        for len in [5, 300, 511, 512, 513, 1024] {
            // A fixed continuation keeps both paths on the same prefix after an argmax split.
            let ids = prompt(len + 6);
            state.reset_state();
            let first = state
                .try_forward_prefill(&ids[..len])
                .expect("batch prefill");
            let mut rows = vec![first];
            for (i, &id) in ids[len..].iter().enumerate() {
                rows.push(state.try_forward_step(id, len + i).expect("forced step"));
            }
            state.reset_state();
            for (pos, &id) in ids.iter().enumerate() {
                let row = state.try_forward_step(id, pos).expect("serial step");
                if pos + 1 < len {
                    continue;
                }
                let suffix = pos + 1 - len;
                let batch = &rows[suffix];
                let (s, b, gap) = compare_rows(&row, batch, cfg.vocab_size)
                    .expect("expected two finite, full-vocabulary logit rows");
                let mut control = DefaultHasher::new();
                for x in &row {
                    control.write_u32(x.to_bits());
                }
                let tag = control.finish();
                println!(
                    "Q8_DRIFT len={len} suffix={suffix} id={id} kv_f16={kv_f16} step_tag={tag:016x} \
                     step_top={s} batch_top={b} gap_nats={gap:.9e} \
                     step_regret_nats={:.9e} batch_regret_nats={:.9e}",
                    f64::from(row[s]) - f64::from(row[b]),
                    f64::from(batch[b]) - f64::from(batch[s])
                );
            }
        }
        return;
    }

    eprintln!("[bench] gemm_q8_tiled: active on Apple7+ (M1 and up)");

    // Synthetic token IDs cycling through mid-vocabulary (stable, repeatable).
    let seq_len: usize = std::env::var("LATTICE_SEQ_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let prompt_ids = prompt(seq_len);

    let n_warmup = 1usize;
    let n_measure = 3usize;

    eprintln!("[bench] Warmup ({n_warmup} run)...");
    for _ in 0..n_warmup {
        state.reset_state();
        let _ = state.forward_prefill(&prompt_ids);
    }

    eprintln!("[bench] Measuring ({n_measure} runs, seq_len={seq_len})...");
    let mut latencies_ms: Vec<f64> = Vec::with_capacity(n_measure);
    for run in 0..n_measure {
        state.reset_state();
        let t = Instant::now();
        let _ = state.forward_prefill(&prompt_ids);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        latencies_ms.push(ms);
        eprintln!(
            "  run {}: {:.1} ms  ({:.1} tok/s)",
            run + 1,
            ms,
            seq_len as f64 / (ms / 1000.0)
        );
    }

    let mean = latencies_ms.iter().sum::<f64>() / n_measure as f64;
    let min = latencies_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max = latencies_ms
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let variance = latencies_ms.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n_measure as f64;
    let std_dev = variance.sqrt();

    eprintln!("\n[bench] Results (seq_len={seq_len})");
    eprintln!(
        "  mean:    {mean:.1} ms  ({:.1} tok/s)",
        seq_len as f64 / (mean / 1000.0)
    );
    eprintln!("  min:     {min:.1} ms");
    eprintln!("  max:     {max:.1} ms");
    eprintln!("  std_dev: {std_dev:.1} ms");

    println!(
        "BENCH_RESULT seq_len={seq_len} mean_ms={mean:.1} min_ms={min:.1} \
         max_ms={max:.1} std_dev_ms={std_dev:.1} mean_toks_per_sec={:.1}",
        seq_len as f64 / (mean / 1000.0)
    );
}

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
fn compare_rows(step: &[f32], batch: &[f32], vocab: usize) -> Option<(usize, usize, f64)> {
    use lattice_arch::sampling::argmax_f32_first_wins_usize as top;
    if vocab == 0
        || step.len() != vocab
        || batch.len() != vocab
        || !step.iter().chain(batch).all(|x| x.is_finite())
    {
        return None;
    }
    let normalizer = |row: &[f32], best: usize| {
        let peak = f64::from(row[best]);
        let log_sum = row
            .iter()
            .map(|&v| (f64::from(v) - peak).exp())
            .sum::<f64>()
            .ln();
        move |v: f32| (f64::from(v) - peak) - log_sum
    };
    let (s, b) = (top(step), top(batch));
    let serial = normalizer(step, s);
    let batched = normalizer(batch, b);
    let gap = step
        .iter()
        .zip(batch)
        .map(|(&x, &y)| (serial(x) - batched(y)).abs())
        .fold(0.0, f64::max);
    Some((s, b, gap))
}

#[test]
fn drift_needs_complete_rows_and_normalizes_each_distribution() {
    let tied = [3.0, 3.0];
    let (s, b, gap) = compare_rows(&tied, &[0.0, 3.0_f32.ln()], 2).unwrap();
    assert_eq!((s, b), (0, 1));
    assert!((gap - std::f64::consts::LN_2).abs() < 1e-7);
    assert!(compare_rows(&tied, &[7.0, 7.0], 2).unwrap().2 < 1e-12);
    assert!(compare_rows(&[], &[], 0).is_none());
    assert!(compare_rows(&tied, &tied, 3).is_none());
    assert!(compare_rows(&tied, &[0.0], 2).is_none());
    assert!(compare_rows(&[0.0], &tied, 2).is_none());
    assert!(compare_rows(&[0.0, f32::NAN], &tied, 2).is_none());
    assert!(compare_rows(&tied, &[0.0, f32::NEG_INFINITY], 2).is_none());
}
