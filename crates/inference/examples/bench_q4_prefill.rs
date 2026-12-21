/// Benchmark: Qwen3.6-27B Q4 forward_prefill latency (512-token prompt).
/// Measures the gemm_q4 batch path introduced to eliminate the M-dispatch loop.
///
/// Usage:
///   LATTICE_MODEL_DIR=~/.lattice/models/qwen3.6-27b-q4 \
///   LATTICE_TOKENIZER_DIR=~/.lattice/models/qwen3.6-27b \
///   cargo run --release --example bench_q4_prefill -p lattice-inference --features "f16,metal-gpu"
/// Add `bench-internals` and set BENCH_PREFILL_GROUPS=1 for paired 0.8B Q4
/// traces at BENCH_SEQ_LEN=512, 513, 1024, or 4096.
fn main() {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        eprintln!("bench_q4_prefill requires macOS + metal-gpu feature.");
        std::process::exit(1);
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    run();
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run() {
    use lattice_arch::qwen35_config::Qwen35Config;
    use lattice_model_qwen35::forward::metal_qwen35::MetalQwen35State;
    use std::time::Instant;

    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();

    let home = std::env::var("HOME").expect("HOME not set");
    let model_dir_str = std::env::var("LATTICE_MODEL_DIR")
        .unwrap_or_else(|_| format!("{home}/.lattice/models/qwen3.6-27b-q4"));
    let tokenizer_dir_str = std::env::var("LATTICE_TOKENIZER_DIR")
        .unwrap_or_else(|_| format!("{home}/.lattice/models/qwen3.6-27b"));

    let dir = std::path::Path::new(&model_dir_str);
    let tokenizer_path = std::path::Path::new(&tokenizer_dir_str).join("tokenizer.json");

    let cfg = Qwen35Config::from_model_dir(dir).expect("load model config.json");

    eprintln!("[bench] Loading Q4 model from {} ...", dir.display());
    let t0 = Instant::now();
    let mut state = MetalQwen35State::from_q4_dir(dir, &tokenizer_path, &cfg, 4096)
        .expect("from_q4_dir failed — MSL compile or weight load error");
    #[cfg(feature = "bench-internals")]
    if state.bench_prefill_groups().expect("Q4 prefill groups") {
        return;
    }
    eprintln!("[bench] Model loaded in {:.1}s", t0.elapsed().as_secs_f64());

    // Synthetic token IDs cycling through mid-vocabulary (stable, repeatable).
    // Sequence length is configurable via LATTICE_SEQ_LEN (default 512) to
    // characterize the prefill throughput curve across context lengths.
    let seq_len: usize = std::env::var("LATTICE_SEQ_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let prompt_ids: Vec<u32> = (0u32..seq_len as u32).map(|i| 100 + (i % 1000)).collect();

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

    // Structured output for benchmarks.md
    println!(
        "BENCH_RESULT seq_len={seq_len} mean_ms={mean:.1} min_ms={min:.1} max_ms={max:.1} std_dev_ms={std_dev:.1} mean_toks_per_sec={:.1}",
        seq_len as f64 / (mean / 1000.0)
    );
}
