#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
mod prefill;

/// Benchmark: Qwen3.6-27B Q4 forward_prefill latency (512 tokens by default).
/// Measures the gemm_q4 batch path introduced to eliminate the M-dispatch loop.
///
/// Set BENCH_SEQ_LEN (fallback LATTICE_SEQ_LEN) to measure different context lengths.
/// If both are set, they must specify the same length.
/// Usage:
///   LATTICE_MODEL_DIR=~/.lattice/models/qwen3.6-27b-q4 \
///   LATTICE_TOKENIZER_DIR=~/.lattice/models/qwen3.6-27b \
///   cargo run --release --example bench_q4_prefill -p lattice-inference --features "f16,metal-gpu"
/// Add `bench-internals` and set BENCH_PREFILL_GROUPS=1 for paired 0.8B Q4
/// traces at BENCH_SEQ_LEN=64, 512, 513, 1024, or 4096. For a 64-row
/// suffix set BENCH_HISTORY=0 or 10000 and BENCH_KV_F16=0 or 1.
/// BENCH_PREFILL_FINE=1 separates projections and the dense MLP.
fn main() {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        eprintln!("bench_q4_prefill requires macOS + metal-gpu feature.");
        std::process::exit(1);
    }

    #[cfg(all(
        target_os = "macos",
        feature = "metal-gpu",
        feature = "bench-internals"
    ))]
    if std::env::var("BENCH_PREFILL_GROUPS").as_deref() == Ok("1")
        && std::env::var("BENCH_KV_F16").as_deref() == Ok("1")
        && std::env::var_os("LATTICE_KV_F16").is_none()
    {
        use std::os::unix::process::CommandExt;
        // The loader and session must agree before either allocates KV. Re-exec
        // before taking the Metal lock, without mutating a live environment.
        let error = std::process::Command::new(std::env::current_exe().expect("example path"))
            .args(std::env::args_os().skip(1))
            .env("LATTICE_KV_F16", "1")
            .exec();
        panic!("starting with FP16 KV failed: {error}");
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    run();
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn capacity(normal: usize) -> usize {
    #[cfg(feature = "bench-internals")]
    if std::env::var("BENCH_PREFILL_GROUPS").as_deref() == Ok("1")
        && std::env::var("BENCH_SEQ_LEN").as_deref() == Ok("64")
    {
        return 16_384;
    }
    normal
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run() {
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

    let (cfg, prompt_ids, cache_len) = prefill::setup(dir);

    eprintln!("[bench] Loading Q4 model from {} ...", dir.display());
    let t0 = Instant::now();
    let mut state = MetalQwen35State::from_q4_dir(dir, &tokenizer_path, &cfg, capacity(cache_len))
        .expect("from_q4_dir failed — MSL compile or weight load error");
    #[cfg(feature = "bench-internals")]
    if state.bench_prefill_groups().expect("Q4 prefill groups") {
        return;
    }
    eprintln!("[bench] Model loaded in {:.1}s", t0.elapsed().as_secs_f64());

    let seq_len = prompt_ids.len();
    let n_warmup = 1usize;

    eprintln!("[bench] Warmup ({n_warmup} run)...");
    for _ in 0..n_warmup {
        state.reset_state();
        let _ = state.forward_prefill(&prompt_ids);
    }

    let mut samples = [0.0; 3];
    let n_measure = samples.len();
    eprintln!("[bench] Measuring ({n_measure} runs, seq_len={seq_len})...");
    for (run, sample) in samples.iter_mut().enumerate() {
        state.reset_state();
        let t = Instant::now();
        let _ = state.forward_prefill(&prompt_ids);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        *sample = ms;
        let rate = seq_len as f64 / (ms / 1000.0);
        eprintln!("  run {}: {ms:.1} ms  ({rate:.1} tok/s)", run + 1);
    }

    prefill::report(seq_len, &samples);
}
