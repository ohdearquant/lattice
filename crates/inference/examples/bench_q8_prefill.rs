#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
mod prefill;

/// Benchmark: Qwen3.5-0.8B Q8 forward_prefill latency (512 tokens by default).
/// Measures the gemm_q8_tiled simdgroup-matrix batch GEMM path on Q8_0 models.
///
/// Set BENCH_SEQ_LEN (fallback LATTICE_SEQ_LEN) to measure different context lengths.
/// If both are set, they must specify the same length.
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

    let (_, prompt_ids, cache_len) = prefill::setup(dir);
    eprintln!("[bench] Loading Q8 model from {} ...", dir.display());
    let t0 = Instant::now();
    let model = Qwen35Model::from_safetensors(dir).expect("from_safetensors failed");
    eprintln!(
        "[bench] Weights loaded in {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    let t1 = Instant::now();
    let mut state = MetalQwen35State::new(model.weights(), model.config(), cache_len)
        .expect("MetalQwen35State::new failed — MSL compile or weight upload error");
    eprintln!(
        "[bench] GPU state initialized in {:.1}s",
        t1.elapsed().as_secs_f64()
    );

    eprintln!("[bench] gemm_q8_tiled: active on Apple7+ (M1 and up)");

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
