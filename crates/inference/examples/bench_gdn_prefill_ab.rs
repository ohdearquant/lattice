/// Benchmark: Qwen3.5-0.8B Metal `forward_prefill` latency for serial vs chunked GDN prefill.
///
/// Chunked GDN prefill is the default; set LATTICE_GDN_CHUNKED=0 to force serial.
///
/// Usage (single mode — uses whatever is default or set by env):
///   BENCH_PREFILL_LENS=145,289,529,1009 BENCH_RUNS=5 \
///   cargo run --release --example bench_gdn_prefill_ab -p lattice-inference --features "f16,metal-gpu"
///
/// Usage (interleaved A/B — requires chunked GDN to be enabled):
///   BENCH_INTERLEAVED_AB=1 BENCH_PREFILL_LENS=145,289,529,1009 BENCH_RUNS=5 \
///   cargo run --release --example bench_gdn_prefill_ab -p lattice-inference --features "f16,metal-gpu"
fn main() {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        eprintln!("bench_gdn_prefill_ab requires macOS + metal-gpu feature.");
        std::process::exit(1);
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    run();
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run() {
    use lattice_model_qwen35::forward::metal_qwen35::MetalQwen35State;
    use lattice_model_qwen35::model::qwen35::Qwen35Model;
    use std::path::PathBuf;
    use std::time::Instant;

    let home = std::env::var("HOME").expect("HOME not set");
    let model_dir = std::env::var("LATTICE_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(home).join(".lattice/models/qwen3.5-0.8b"));
    let lens = parse_lens();
    let runs = parse_env_usize("BENCH_RUNS", 5);
    let warmups = parse_env_usize("BENCH_WARMUPS", 1);
    let (default_cache, min_cache) = cache_limits(&lens, runs).expect(
        "need positive BENCH_RUNS and BENCH_PREFILL_LENS >= 2 with room for 64 extra positions",
    );
    let max_cache_len = parse_env_usize("BENCH_MAX_CACHE_LEN", default_cache).max(min_cache);
    if std::env::var_os("BENCH_INTERLEAVED_AB").is_some() {
        run_interleaved(&model_dir, &lens, runs, warmups, max_cache_len);
        return;
    }

    let mode = if requested_chunked_scan(false) {
        "chunked"
    } else {
        "serial"
    };
    eprintln!("[bench_gdn_prefill_ab] mode={mode}");
    eprintln!("[bench_gdn_prefill_ab] model_dir={}", model_dir.display());
    eprintln!("[bench_gdn_prefill_ab] lens={lens:?} warmups={warmups} runs={runs}");

    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();
    let t_load = Instant::now();
    let model = Qwen35Model::from_safetensors(&model_dir).expect("load qwen3.5-0.8b");
    check_scan(model.config(), mode == "chunked").expect("GDN prefill measurement");
    let mut state =
        MetalQwen35State::new(model.weights(), model.config(), max_cache_len).expect("Metal state");
    eprintln!(
        "[bench_gdn_prefill_ab] loaded in {:.2}s active_gdn_layers={}",
        t_load.elapsed().as_secs_f64(),
        model.config().num_active_linear_attention_layers()
    );

    for seq_len in lens {
        let prompt_ids: Vec<u32> = (100..1100).cycle().take(seq_len).collect();

        for _ in 0..warmups {
            state.reset_state();
            let _ = state.forward_prefill(&prompt_ids);
        }

        let mut ms = Vec::with_capacity(runs);
        for run in 0..runs {
            state.reset_state();
            let t = Instant::now();
            let logits = state.forward_prefill(&prompt_ids);
            let elapsed_ms = t.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(logits.len(), model.config().vocab_size);
            eprintln!(
                "  mode={mode} seq_len={seq_len} run={} ms={elapsed_ms:.3} tok_s={:.3}",
                run + 1,
                seq_len as f64 / (elapsed_ms / 1000.0)
            );
            ms.push(elapsed_ms);
        }

        let Summary {
            mean_ms: mean,
            median_ms: median,
            std_dev_ms: std_dev,
            cv_pct,
            mean_toks_per_sec: mean_tps,
            median_toks_per_sec: median_tps,
        } = summarize(seq_len, &mut ms);

        println!(
            "PREFILL_BENCH_RESULT mode={mode} seq_len={seq_len} runs={} \
             mean_ms={mean:.3} median_ms={median:.3} std_dev_ms={std_dev:.3} \
             cv_pct={cv_pct:.3} mean_toks_per_sec={mean_tps:.3} \
             median_toks_per_sec={median_tps:.3}",
            ms.len()
        );
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run_interleaved(
    model_dir: &std::path::Path,
    lens: &[usize],
    runs: usize,
    warmups: usize,
    max_cache_len: usize,
) {
    use lattice_model_qwen35::forward::metal_qwen35::MetalQwen35State;
    use lattice_model_qwen35::model::qwen35::Qwen35Model;
    use std::time::Instant;

    let chunked = requested_chunked_scan(true);
    eprintln!("[bench_gdn_prefill_ab] mode=interleaved_ab");
    eprintln!("[bench_gdn_prefill_ab] model_dir={}", model_dir.display());
    eprintln!("[bench_gdn_prefill_ab] lens={lens:?} warmups={warmups} runs={runs}");

    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();
    let t_load = Instant::now();
    let model = Qwen35Model::from_safetensors(model_dir).expect("load qwen3.5-0.8b");
    check_scan(model.config(), chunked).expect("interleaved GDN prefill measurement");
    let mut state =
        MetalQwen35State::new(model.weights(), model.config(), max_cache_len).expect("Metal state");
    eprintln!(
        "[bench_gdn_prefill_ab] loaded in {:.2}s active_gdn_layers={}",
        t_load.elapsed().as_secs_f64(),
        model.config().num_active_linear_attention_layers()
    );

    for &seq_len in lens {
        let prompt_ids: Vec<u32> = (100..1100).cycle().take(seq_len).collect();

        for _ in 0..warmups {
            let _ = run_one(&mut state, &prompt_ids, false);
            let _ = run_one(&mut state, &prompt_ids, true);
        }

        let mut serial_ms = Vec::with_capacity(runs);
        let mut chunked_ms = Vec::with_capacity(runs);
        for pair in 0..runs {
            let serial_first = pair % 2 == 0;
            if serial_first {
                serial_ms.push(run_one(&mut state, &prompt_ids, false));
                chunked_ms.push(run_one(&mut state, &prompt_ids, true));
            } else {
                chunked_ms.push(run_one(&mut state, &prompt_ids, true));
                serial_ms.push(run_one(&mut state, &prompt_ids, false));
            }
            eprintln!(
                "  pair={} seq_len={seq_len} serial_ms={:.3} chunked_ms={:.3} order={}",
                pair + 1,
                serial_ms[pair],
                chunked_ms[pair],
                if serial_first {
                    "serial_first"
                } else {
                    "chunked_first"
                }
            );
        }

        let serial = summarize(seq_len, &mut serial_ms);
        let chunked = summarize(seq_len, &mut chunked_ms);
        let delta_mean_pct = (chunked.mean_toks_per_sec - serial.mean_toks_per_sec)
            / serial.mean_toks_per_sec
            * 100.0;
        let delta_median_pct = (chunked.median_toks_per_sec - serial.median_toks_per_sec)
            / serial.median_toks_per_sec
            * 100.0;

        println!(
            "PREFILL_AB_RESULT seq_len={seq_len} runs={runs} \
             serial_mean_ms={:.3} serial_median_ms={:.3} serial_cv_pct={:.3} \
             serial_mean_toks_per_sec={:.3} serial_median_toks_per_sec={:.3} \
             chunked_mean_ms={:.3} chunked_median_ms={:.3} chunked_cv_pct={:.3} \
             chunked_mean_toks_per_sec={:.3} chunked_median_toks_per_sec={:.3} \
             delta_mean_pct={delta_mean_pct:.3} delta_median_pct={delta_median_pct:.3}",
            serial.mean_ms,
            serial.median_ms,
            serial.cv_pct,
            serial.mean_toks_per_sec,
            serial.median_toks_per_sec,
            chunked.mean_ms,
            chunked.median_ms,
            chunked.cv_pct,
            chunked.mean_toks_per_sec,
            chunked.median_toks_per_sec,
        );
    }
    state.set_gdn_chunked(false);
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run_one(
    state: &mut lattice_model_qwen35::forward::metal_qwen35::MetalQwen35State,
    prompt_ids: &[u32],
    chunked: bool,
) -> f64 {
    // `use_gdn_chunked` is latched from the env at construction, so a mid-run env
    // toggle is a no-op (the bug this replaces compared chunked-against-itself).
    // Flip the live state's path directly via the runtime setter.
    state.set_gdn_chunked(chunked);
    state.reset_state();
    let t = std::time::Instant::now();
    let _ = state.forward_prefill(prompt_ids);
    t.elapsed().as_secs_f64() * 1000.0
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
struct Summary {
    mean_ms: f64,
    median_ms: f64,
    std_dev_ms: f64,
    cv_pct: f64,
    mean_toks_per_sec: f64,
    median_toks_per_sec: f64,
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn summarize(seq_len: usize, ms: &mut [f64]) -> Summary {
    ms.sort_by(f64::total_cmp);
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    let median = if ms.len().is_multiple_of(2) {
        (ms[ms.len() / 2 - 1] + ms[ms.len() / 2]) / 2.0
    } else {
        ms[ms.len() / 2]
    };
    let variance = ms.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / ms.len() as f64;
    let std_dev = variance.sqrt();
    let cv_pct = if mean > 0.0 {
        std_dev / mean * 100.0
    } else {
        0.0
    };
    Summary {
        mean_ms: mean,
        median_ms: median,
        std_dev_ms: std_dev,
        cv_pct,
        mean_toks_per_sec: seq_len as f64 / (mean / 1000.0),
        median_toks_per_sec: seq_len as f64 / (median / 1000.0),
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn check_scan(
    cfg: &lattice_arch::qwen35_config::Qwen35Config,
    chunked: bool,
) -> Result<(), &'static str> {
    use lattice_model_qwen35::forward::metal_qwen35::MetalQwen35State;

    if cfg.num_active_linear_attention_layers() == 0 {
        return Err("the model has no active GDN layers");
    }
    if chunked && !MetalQwen35State::supports_gdn_chunked_prefill(cfg) {
        return Err("chunked GDN prefill would fall back to serial for this model");
    }
    Ok(())
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn requested_chunked_scan(interleaved: bool) -> bool {
    let setting = std::env::var("LATTICE_GDN_CHUNKED").ok();
    chunked_scan(interleaved, setting.as_deref()).expect("GDN benchmark mode")
}

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
fn chunked_scan(interleaved: bool, setting: Option<&str>) -> Result<bool, &'static str> {
    let enabled = !matches!(setting, Some("0" | "false"));
    if interleaved && !enabled {
        return Err("unset LATTICE_GDN_CHUNKED to compare both scans with BENCH_INTERLEAVED_AB");
    }
    Ok(enabled)
}

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
fn cache_limits(lens: &[usize], runs: usize) -> Option<(usize, usize)> {
    // Zero tokens return empty-prompt logits and one token takes the single-step path.
    if runs == 0 || lens.iter().any(|&len| len < 2) {
        return None;
    }
    let max_len = *lens.iter().max()?;
    Some((max_len.checked_add(64)?, max_len.checked_add(1)?))
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn parse_lens() -> Vec<usize> {
    let raw = std::env::var("BENCH_PREFILL_LENS").unwrap_or_else(|_| "145,289,529,1009".into());
    raw.split(',')
        .map(|s| {
            s.trim()
                .parse::<usize>()
                .unwrap_or_else(|_| panic!("invalid BENCH_PREFILL_LENS entry: {s}"))
        })
        .collect()
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn parse_env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .map(|v| {
            v.parse::<usize>()
                .unwrap_or_else(|_| panic!("{name} must be usize, got {v}"))
        })
        .unwrap_or(default)
}

#[test]
fn serial_opt_out_only_allows_a_single_scan() {
    for setting in [Some("0"), Some("false")] {
        assert_eq!(chunked_scan(false, setting), Ok(false));
        assert!(chunked_scan(true, setting).is_err());
    }
    for setting in [None, Some("1")] {
        assert_eq!(chunked_scan(false, setting), Ok(true));
        assert_eq!(chunked_scan(true, setting), Ok(true));
    }
}

#[test]
fn requires_batched_prompts_and_nonzero_runs() {
    assert_eq!(cache_limits(&[65, 2, 64], 1), Some((129, 66)));
    for lens in [&[][..], &[2, 0], &[1, 65], &[usize::MAX]] {
        assert_eq!(cache_limits(lens, 1), None);
    }
    assert_eq!(cache_limits(&[65], 0), None);
}

#[cfg(all(test, target_os = "macos", feature = "metal-gpu"))]
#[test]
fn requires_the_requested_gdn_scan() {
    use lattice_arch::qwen35_config::Qwen35Config;

    let cfg = Qwen35Config::qwen35_0_8b();
    assert!(check_scan(&cfg, true).is_ok());
    let serial = Qwen35Config::qwen36_27b();
    assert!(check_scan(&serial, false).is_ok());
    assert!(check_scan(&serial, true).is_err());
    let no_gdn = cfg.pruned_config(
        (0..cfg.num_hidden_layers)
            .map(|i| cfg.is_full_attention(i))
            .collect(),
    );
    assert!(check_scan(&no_gdn, false).is_err());
    assert!(check_scan(&no_gdn, true).is_err());
}
