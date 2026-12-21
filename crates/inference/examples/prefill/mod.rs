use std::ffi::OsStr;

fn lengths(bench: Option<&OsStr>, legacy: Option<&OsStr>, limit: usize) -> Option<(usize, usize)> {
    let parse = |value: &OsStr| value.to_str()?.parse::<usize>().ok();
    let seq_len = match bench.or(legacy) {
        Some(value) => parse(value)?,
        None => 512,
    };
    if let (Some(_), Some(other)) = (bench, legacy)
        && parse(other)? != seq_len
    {
        return None;
    }
    // Preserve the original cache footprint for short runs where the model permits it.
    let cache_len = seq_len.max(limit.min(4096));
    (1..=limit)
        .contains(&seq_len)
        .then_some((seq_len, cache_len))
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(super) fn setup(
    dir: &std::path::Path,
) -> (lattice_arch::qwen35_config::Qwen35Config, Vec<u32>, usize) {
    let cfg = lattice_arch::qwen35_config::Qwen35Config::from_model_dir(dir)
        .expect("load model config.json");
    let limit = cfg.max_position_embeddings;
    let bench = std::env::var_os("BENCH_SEQ_LEN");
    let legacy = std::env::var_os("LATTICE_SEQ_LEN");
    let Some((seq_len, cache_len)) = lengths(bench.as_deref(), legacy.as_deref(), limit) else {
        eprintln!(
            "[bench] BENCH_SEQ_LEN and LATTICE_SEQ_LEN must be integers in 1..={limit} \
             and agree when both are set (default 512)"
        );
        std::process::exit(1);
    };
    // Synthetic token IDs cycling through mid-vocabulary (stable, repeatable).
    let prompt_ids = (100..1100).cycle().take(seq_len).collect();
    (cfg, prompt_ids, cache_len)
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(super) fn report(seq_len: usize, samples: &[f64]) {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let min = samples.iter().copied().fold(f64::INFINITY, f64::min);
    let max = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let variance = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    let std_dev = variance.sqrt();
    let rate = seq_len as f64 / (mean / 1000.0);

    eprintln!("\n[bench] Results (seq_len={seq_len})");
    eprintln!("  mean:    {mean:.1} ms  ({rate:.1} tok/s)");
    eprintln!("  min:     {min:.1} ms");
    eprintln!("  max:     {max:.1} ms");
    eprintln!("  std_dev: {std_dev:.1} ms");

    // Structured output for benchmarks.md
    println!(
        "BENCH_RESULT seq_len={seq_len} mean_ms={mean:.1} min_ms={min:.1} max_ms={max:.1} std_dev_ms={std_dev:.1} mean_toks_per_sec={rate:.1}"
    );
}

#[test]
fn validates_sequence_and_cache_lengths() {
    let plan = |a: Option<&OsStr>, b: Option<&OsStr>| lengths(a, b, 8192);
    let valid = Some(OsStr::new("4097"));
    assert_eq!(plan(None, None), Some((512, 4096)));
    assert_eq!(lengths(None, None, 1024), Some((512, 1024)));
    assert_eq!(lengths(None, None, 511), None);
    assert_eq!(plan(valid, Some(OsStr::new("4096"))), None);
    assert_eq!(plan(valid, Some(OsStr::new("04097"))), Some((4097, 4097)));
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let invalid = Some(OsStr::from_bytes(b"\xff"));
        assert_eq!(plan(invalid, None), None);
        assert_eq!(plan(valid, invalid), None);
    }
    for n in [1usize, 4096, 4097, 4149, 8192] {
        let value = n.to_string();
        let raw = Some(OsStr::new(&value));
        for (a, b) in [(raw, None), (None, raw), (raw, raw)] {
            assert_eq!(plan(a, b), Some((n, n.max(4096))));
        }
    }
    for s in [
        "",
        "0",
        "-1",
        "bad",
        "8193",
        "4294967297",
        "18446744073709551616",
    ] {
        let bad = Some(OsStr::new(s));
        for (a, b) in [(bad, None), (None, bad), (bad, valid), (valid, bad)] {
            assert_eq!(plan(a, b), None);
        }
    }
}
