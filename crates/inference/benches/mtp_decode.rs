//! MTP decode throughput benchmark.
//!
//! Measures end-to-end decode tok/s for two paths:
//!   - **baseline**: greedy decode (MTP weights loaded but MTP gate disabled).
//!   - **mtp**: MTP-enabled greedy decode.
//!
//! Both paths load the **Q4-quantized** model via `from_q4_dir`, which is the
//! only constructor that populates MTP weights.  The f32 `new()` constructor
//! never loads MTP weights, so it cannot benchmark the MTP path.
//!
//! # Env
//! - `LATTICE_MODEL_DIR` — path to Q4 model dir (default `~/.lattice/models/qwen3.5-0.8b-q4`).
//!   Candidates have `config.json` and either `mtp_fc_weight.q4` or `mtp_fc_weight.f16`.
//!   Both arms require a loaded MTP head and report the hidden tap before timing.
//! - `LATTICE_TOKENIZER_DIR` — path to dir with `tokenizer.json`
//!   (default `~/.lattice/models/qwen3.5-0.8b`).
//!
//! # Run
//! ```text
//! cargo bench -p lattice-inference --features metal-gpu,f16,qwen35 --bench mtp_decode
//! ```
//!
//! # CI note
//! Gated on `#[cfg(all(target_os = "macos", feature = "metal-gpu"))]` and
//! model-dir existence, so no GPU calls occur in CI.
#![allow(clippy::field_reassign_with_default)]
use criterion::{Criterion, criterion_group, criterion_main};
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use {
    criterion::{BenchmarkId, Throughput},
    lattice_inference::{
        GenerateConfig,
        forward::metal_qwen35::{ChatMessage, MetalQwen35State},
        model::qwen35_config::Qwen35Config,
        tokenizer::bpe::BpeTokenizer,
    },
    std::{path::PathBuf, time::Duration},
};

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[path = "support/mtp_input.rs"]
mod mtp_input;

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
const N_TOKENS: usize = 32;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
const BENCH_PROMPT: &str =
    "Explain the theory of general relativity in simple terms, covering spacetime curvature and";

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn directory(var: &str, default: &str) -> Option<PathBuf> {
    if let Ok(path) = std::env::var(var) {
        return Some(PathBuf::from(path));
    }
    let home = std::env::var("HOME").ok()?;
    Some(PathBuf::from(format!("{home}/.lattice/models/{default}")))
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn inputs(label: &str) -> Option<(PathBuf, PathBuf, Qwen35Config, BpeTokenizer)> {
    let Some(dir) =
        directory("LATTICE_MODEL_DIR", "qwen3.5-0.8b-q4").filter(|dir| mtp_input::candidate(dir))
    else {
        eprintln!(
            "SKIP mtp_decode/{label}: need config.json and mtp_fc_weight.q4 or mtp_fc_weight.f16"
        );
        return None;
    };
    let Some(tok_dir) = directory("LATTICE_TOKENIZER_DIR", "qwen3.5-0.8b")
        .filter(|dir| dir.join("tokenizer.json").exists())
    else {
        eprintln!("SKIP mtp_decode/{label}: tokenizer.json not found");
        return None;
    };

    let cfg = match Qwen35Config::from_config_json(&dir.join("config.json")) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SKIP mtp_decode/{label}: config parse failed: {e}");
            return None;
        }
    };

    let tok_path = tok_dir.join("tokenizer.json");
    let tokenizer = match BpeTokenizer::from_tokenizer_json(&tok_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("SKIP mtp_decode/{label}: tokenizer load failed: {e}");
            return None;
        }
    };
    Some((dir, tok_path, cfg, tokenizer))
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn measure(
    c: &mut Criterion,
    mut state: MetalQwen35State,
    tokenizer: BpeTokenizer,
    enable_mtp: bool,
) {
    let label = if enable_mtp { "mtp" } else { "baseline" };
    let Some(tap) = mtp_input::active_tap(state.has_mtp(), state.mtp_hidden_tap()) else {
        eprintln!("SKIP mtp_decode/{label}: no active MTP head with a known hidden tap");
        return;
    };
    eprintln!("mtp_decode/{label}: hidden tap={tap:?}");

    let mut gen_cfg = GenerateConfig::default();
    gen_cfg.max_new_tokens = N_TOKENS;
    gen_cfg.temperature = 0.0;
    gen_cfg.top_k = 1;
    gen_cfg.top_p = 1.0;
    gen_cfg.repetition_penalty = 1.0;
    gen_cfg.seed = Some(42);
    gen_cfg.stop_token_ids = vec![];
    gen_cfg.enable_thinking = false;
    gen_cfg.enable_mtp = Some(enable_mtp);

    let history = vec![ChatMessage::user(BENCH_PROMPT)];

    state.reset_state();
    let Ok(warmup) = state.chat_completion(&history, &tokenizer, &gen_cfg) else {
        eprintln!("SKIP mtp_decode/{label}: warmup generation failed");
        return;
    };
    let actual_tokens = warmup.completion_tokens;
    if actual_tokens < N_TOKENS {
        eprintln!(
            "WARN mtp_decode/{label}: warmup produced {actual_tokens}/{N_TOKENS} tokens \
                 (early stop). Throughput based on actual count."
        );
    }

    let mut group = c.benchmark_group("mtp_decode");
    group.warm_up_time(Duration::from_secs(5));
    group.measurement_time(Duration::from_secs(20));
    group.sample_size(10);
    group.throughput(Throughput::Elements(actual_tokens as u64));

    group.bench_function(BenchmarkId::new("greedy", label), |b| {
        b.iter(|| {
            state.reset_state();
            let out = state
                .chat_completion(&history, &tokenizer, &gen_cfg)
                .expect("generation failed");
            out.completion_tokens
        });
    });

    group.finish();
}

fn bench_baseline(c: &mut Criterion) {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        let _ = c;
        eprintln!("SKIP mtp_decode/baseline: requires macOS + metal-gpu feature");
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        let Some((dir, tok_path, cfg, tokenizer)) = inputs("baseline") else {
            return;
        };
        let state = match MetalQwen35State::from_q4_dir(&dir, &tok_path, &cfg, 4096) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("SKIP mtp_decode/baseline: Metal Q4 init failed: {e}");
                return;
            }
        };
        measure(c, state, tokenizer, false);
    }
}

fn bench_mtp(c: &mut Criterion) {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        let _ = c;
        eprintln!("SKIP mtp_decode/mtp: requires macOS + metal-gpu feature");
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        let Some((dir, tok_path, cfg, tokenizer)) = inputs("mtp") else {
            return;
        };
        let state = match MetalQwen35State::from_q4_dir(&dir, &tok_path, &cfg, 4096) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("SKIP mtp_decode/mtp: Metal Q4 init failed: {e}");
                return;
            }
        };
        measure(c, state, tokenizer, true);
    }
}

fn bench_locked_mtp_decode(c: &mut Criterion) {
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();

    bench_baseline(c);
    bench_mtp(c);
}

criterion_group!(benches, bench_locked_mtp_decode);
criterion_main!(benches);
