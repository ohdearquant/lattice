//! Partition-size sweep for the partitioned Metal decode-attention kernels.
//!
//! Runs the production `decode_attention_flash_partial*` and
//! `decode_attention_flash_reduce*` pipelines, built for the Qwen3.5-0.8B
//! configuration, on synthetic inputs at several partition sizes, and reports
//! the GPU time of one command buffer holding the partial and reduce dispatches
//! of every full-attention layer of that configuration, each layer with its own
//! K/V buffers. No model weights are read. Each partition size's layer-0 output
//! is checked against an f64 CPU reference and against the first size in the
//! list before any timing starts.
//!
//! Env:
//!   BENCH_CACHE_LEN    cached tokens (default 32768)
//!   BENCH_PARTITIONS   comma-separated partition sizes (default 128,256,512)
//!   BENCH_ROUNDS       timed rounds per size (default 20)
//!   BENCH_KV_F16       1 for an f16 KV cache, 0 for f32 (default 0, the
//!                      decoder's default)
//!
//! Output:
//!   SHAPE cache_len=<n> q_heads=<n> kv_heads=<n> head_dim=<n> kv=<f32|f16> layers=<n> rounds=<n>
//!   CHECK partition=<n> partitions=<n> max_abs_vs_cpu=<e> max_abs_vs_first=<e>
//!   RESULT partition=<n> partitions=<n> median_ms=<f> min_ms=<f> max_ms=<f> mean_ms=<f>
//!
//! Takes the machine-wide GPU lock itself, so it cannot run under
//! `scripts/bench-command.sh` without `--gpu-handoff`; hold the bench window and
//! let this binary acquire the GPU lock, as for the other self-locking targets.

fn main() {
    #[cfg(not(all(
        target_os = "macos",
        feature = "metal-gpu",
        feature = "bench-internals"
    )))]
    {
        eprintln!("bench_decode_partition_sweep requires macOS + metal-gpu + bench-internals.");
        std::process::exit(1);
    }

    #[cfg(all(
        target_os = "macos",
        feature = "metal-gpu",
        feature = "bench-internals"
    ))]
    {
        if let Err(e) = run() {
            eprintln!("bench_decode_partition_sweep failed: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(all(
    target_os = "macos",
    feature = "metal-gpu",
    feature = "bench-internals"
))]
fn env_u32(name: &str, default: u32) -> Result<u32, String> {
    match std::env::var(name) {
        Ok(raw) => raw
            .trim()
            .parse()
            .map_err(|_| format!("{name}={raw:?} is not a non-negative integer")),
        Err(_) => Ok(default),
    }
}

#[cfg(all(
    target_os = "macos",
    feature = "metal-gpu",
    feature = "bench-internals"
))]
fn run() -> Result<(), String> {
    use lattice_arch::qwen35_config::Qwen35Config;
    use lattice_model_qwen35::forward::metal_qwen35::bench_support::decode_attention_partition_sweep;

    let cfg = Qwen35Config::qwen35_0_8b();
    let cache_len = env_u32("BENCH_CACHE_LEN", 32768)?;
    let kv_f16 = env_u32("BENCH_KV_F16", 0)? == 1;
    let rounds = env_u32("BENCH_ROUNDS", 20)? as usize;
    let partitions_raw =
        std::env::var("BENCH_PARTITIONS").unwrap_or_else(|_| "128,256,512".to_string());
    let partitions = partitions_raw
        .split(',')
        .map(|item| {
            item.trim()
                .parse::<u32>()
                .map_err(|_| format!("BENCH_PARTITIONS item {item:?} is not an integer"))
        })
        .collect::<Result<Vec<u32>, String>>()?;

    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();

    println!(
        "SHAPE cache_len={} q_heads={} kv_heads={} head_dim={} kv={} layers={} rounds={}",
        cache_len,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        if kv_f16 { "f16" } else { "f32" },
        cfg.num_full_attention_layers(),
        rounds
    );
    let results = decode_attention_partition_sweep(&cfg, cache_len, kv_f16, &partitions, rounds)?;
    for result in &results {
        println!(
            "CHECK partition={} partitions={} max_abs_vs_cpu={:.3e} max_abs_vs_first={:.3e}",
            result.partition_tokens,
            result.num_partitions,
            result.max_abs_diff_vs_cpu,
            result.max_abs_diff_vs_first
        );
    }
    for result in &results {
        let mut sorted = result.gpu_ms.clone();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let median = if n % 2 == 1 {
            sorted[n / 2]
        } else {
            (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
        };
        let mean = sorted.iter().sum::<f64>() / n as f64;
        println!(
            "RESULT partition={} partitions={} median_ms={:.4} min_ms={:.4} max_ms={:.4} mean_ms={:.4}",
            result.partition_tokens,
            result.num_partitions,
            median,
            sorted[0],
            sorted[n - 1],
            mean
        );
    }
    Ok(())
}
