//! Metal Qwen3.5 decode and prefill throughput benchmarks.
//!
//! Measures single-token decode tok/s on M2 Max with both QuaRot Q4 and naive Q8 weights, and
//! Metal prefill latency directly (prompt-length parameterized) rather than diluted inside
//! `metal_decode_q4`'s `forward_step` iterations, where the one-time prefill cost sits below
//! the decode group's per-token noise floor (#1301).
//! Requires:
//! - Q4 model at `~/.lattice/models/qwen3.5-0.8b-q4-quarot/`
//! - Q8/safetensors at `~/.lattice/models/qwen3.5-0.8b/`
//! - tokenizer at `~/.lattice/models/qwen3.5-0.8b/tokenizer.json`
//!
//! Run: `cargo bench -p lattice-inference --features metal-gpu,f16 -- metal_decode`
//! Run (prefill only): `cargo bench -p lattice-inference --features metal-gpu,f16 -- metal_prefill`

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use lattice_inference::InferenceError;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use lattice_inference::forward::metal_qwen35::{LoraLayerData, MetalQwen35State};
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use lattice_inference::model::qwen35_config::Qwen35Config;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use lattice_inference::quant::quarot::prefusion::PrefusionNorms;

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[derive(Debug)]
enum Q4SetupError {
    HomeUnset,
    ModelDirectoryMissing(PathBuf),
    TokenizerMissing(PathBuf),
    Config(String),
    State(String),
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
impl std::fmt::Display for Q4SetupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Q4SetupError::HomeUnset => write!(f, "HOME environment variable is not set"),
            Q4SetupError::ModelDirectoryMissing(path) => {
                write!(f, "Q4 model not found at {}", path.display())
            }
            Q4SetupError::TokenizerMissing(path) => {
                write!(f, "tokenizer not found at {}", path.display())
            }
            Q4SetupError::Config(msg) => write!(f, "config load failed: {msg}"),
            Q4SetupError::State(msg) => write!(f, "Q4 state construction failed: {msg}"),
        }
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn q4_model_dir_checked() -> Result<PathBuf, Q4SetupError> {
    let home = std::env::var("HOME").map_err(|_| Q4SetupError::HomeUnset)?;
    let quarot = PathBuf::from(format!("{home}/.lattice/models/qwen3.5-0.8b-q4-quarot"));
    if quarot.join("config.json").exists() {
        Ok(quarot)
    } else {
        Err(Q4SetupError::ModelDirectoryMissing(quarot))
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn tokenizer_path_checked() -> Result<PathBuf, Q4SetupError> {
    let home = std::env::var("HOME").map_err(|_| Q4SetupError::HomeUnset)?;
    let p = PathBuf::from(format!(
        "{home}/.lattice/models/qwen3.5-0.8b/tokenizer.json"
    ));
    if p.exists() {
        Ok(p)
    } else {
        Err(Q4SetupError::TokenizerMissing(p))
    }
}

fn safetensors_model_dir() -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let dir = PathBuf::from(format!("{home}/.lattice/models/qwen3.5-0.8b"));
    if dir.join("config.json").exists() {
        Some(dir)
    } else {
        None
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn load_q4_state() -> Result<(MetalQwen35State, Qwen35Config), Q4SetupError> {
    let dir = q4_model_dir_checked()?;
    let tok = tokenizer_path_checked()?;
    let cfg = Qwen35Config::from_config_json(&dir.join("config.json"))
        .map_err(|error| Q4SetupError::Config(error.to_string()))?;
    let state =
        MetalQwen35State::from_q4_dir(&dir, &tok, &cfg, 4096).map_err(Q4SetupError::State)?;
    Ok((state, cfg))
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn load_q8_state() -> Option<(MetalQwen35State, Qwen35Config)> {
    use lattice_inference::model::qwen35::Qwen35Model;
    let dir = safetensors_model_dir()?;
    let model = Qwen35Model::from_safetensors(&dir).ok()?;
    let cfg = model.config().clone();
    let state = MetalQwen35State::new(model.weights(), &cfg, 4096).ok()?;
    Some((state, cfg))
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn generate_random_lora(cfg: &Qwen35Config, rank: usize) -> Vec<LoraLayerData> {
    let hidden = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let mut layers = Vec::new();
    let mut rng_state: u64 = 12345;

    let mut next_f32 = || -> f32 {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng_state >> 11) as u32 as f32 / u32::MAX as f32) - 0.5
    };

    for layer_idx in 0..cfg.num_hidden_layers {
        let is_full = cfg.is_full_attention(layer_idx);

        let attn_modules: Vec<(&str, usize, usize)> = if is_full {
            vec![
                ("q_proj", hidden, 2 * cfg.full_q_dim()),
                ("k_proj", hidden, cfg.full_kv_dim()),
                ("v_proj", hidden, cfg.full_kv_dim()),
                ("o_proj", cfg.full_q_dim(), hidden),
            ]
        } else {
            vec![
                ("in_proj_qkv", hidden, cfg.linear_qkv_dim()),
                ("in_proj_z", hidden, cfg.linear_output_dim()),
                ("out_proj", cfg.linear_output_dim(), hidden),
            ]
        };

        let mlp_modules: Vec<(&str, usize, usize)> = vec![
            ("gate_proj", hidden, inter),
            ("up_proj", hidden, inter),
            ("down_proj", inter, hidden),
        ];

        for (module, d_in, d_out) in attn_modules.into_iter().chain(mlp_modules) {
            let a: Vec<f32> = (0..rank * d_in).map(|_| next_f32() * 0.02).collect();
            let b: Vec<f32> = (0..d_out * rank).map(|_| next_f32() * 0.02).collect();
            layers.push(LoraLayerData {
                layer_idx,
                module: module.to_string(),
                a,
                b,
                rank,
                d_in,
                d_out,
            });
        }
    }

    layers
}

/// Load the rank-8 adapter the `lora_rank8` group times. Returns the pre-fusion norms it
/// was loaded with when the base records none, so a reload takes the same path.
///
/// The adapter is random, so no pre-fusion `(1 + γ)` scale is correct for it. A QuaRot
/// base converted before `quantize_index.json` recorded `prefusion_norms` refuses an
/// input-side adapter with `InferenceError::QuarotPrefusionNormsMissing`. On such a base
/// the adapter loads with all-zero norms, whose `(1 + 0)` scale leaves A exactly as the
/// rotation alone leaves it.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn load_bench_adapter(state: &mut MetalQwen35State, cfg: &Qwen35Config) -> Option<PrefusionNorms> {
    // `None`, not a literal seed: the adapter is generated here, so it has no
    // QuaRot rotation of its own to declare, and `load_lora_adapter` resolves
    // `None` to the base model's own seed (rotating to match a rotated base,
    // staying unrotated against an unrotated one). Naming any literal here
    // refuses on every base except one rotated with exactly that value --
    // including unrotated bases, via the (Some(seed), None) arm -- which
    // aborted this whole target before the first group could run.
    match state.load_lora_adapter(generate_random_lora(cfg, 8), 1.0, None) {
        Ok(()) => None,
        Err(InferenceError::QuarotPrefusionNormsMissing { .. }) => {
            let zeros = vec![vec![0.0; cfg.hidden_size]; cfg.num_hidden_layers];
            let norms = PrefusionNorms::new(cfg.hidden_size, zeros.clone(), zeros)
                .expect("zero pre-fusion norms of the model's shape");
            state
                .load_lora_adapter_with_prefusion_norms(
                    generate_random_lora(cfg, 8),
                    1.0,
                    None,
                    &norms,
                )
                .expect("load_lora_adapter (rank 8, zero pre-fusion norms)");
            Some(norms)
        }
        Err(error) => panic!("load_lora_adapter (rank 8): {error:?}"),
    }
}

fn bench_metal_decode_q4(c: &mut Criterion) {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        eprintln!("SKIP: metal_decode bench requires macOS + metal-gpu feature");
        let _ = c;
        return;
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        let (mut state, cfg) = match load_q4_state() {
            Ok(loaded) => loaded,
            Err(error @ Q4SetupError::ModelDirectoryMissing(_)) => {
                eprintln!(
                    "SKIP: {error}\n\
                     (tokenizer expected at ~/.lattice/models/qwen3.5-0.8b/tokenizer.json)"
                );
                return;
            }
            // HomeUnset and TokenizerMissing indicate the environment or model
            // is simply absent (same class as ModelDirectoryMissing above), so
            // they skip too. Config and State mean a model IS present and
            // rejected the load -- that is a real regression, not an absent
            // fixture, so it must fail the bench loudly rather than exit 0.
            Err(error @ (Q4SetupError::HomeUnset | Q4SetupError::TokenizerMissing(_))) => {
                eprintln!("SKIP: {error}");
                return;
            }
            Err(error @ (Q4SetupError::Config(_) | Q4SetupError::State(_))) => {
                panic!("Q4 setup failed on a present model: {error}");
            }
        };

        let mut group = c.benchmark_group("metal_decode_q4");
        group.warm_up_time(Duration::from_secs(3));
        group.measurement_time(Duration::from_secs(10));
        group.sample_size(50);

        let prompt_tokens: Vec<u32> = vec![42, 100, 200, 300, 400];
        state.forward_prefill(&prompt_tokens);
        let mut pos = prompt_tokens.len();

        group.throughput(Throughput::Elements(1));
        group.bench_function(BenchmarkId::new("forward_step", "no_adapter"), |b| {
            b.iter(|| {
                let _logits = state.forward_step(42, pos);
                pos += 1;
                if pos > 500 {
                    state.reset_state();
                    state.forward_prefill(&prompt_tokens);
                    pos = prompt_tokens.len();
                }
            });
        });

        state.reset_state();
        let prefusion_norms = load_bench_adapter(&mut state, &cfg);
        state.forward_prefill(&prompt_tokens);
        pos = prompt_tokens.len();

        group.bench_function(BenchmarkId::new("forward_step", "lora_rank8"), |b| {
            b.iter(|| {
                let _logits = state.forward_step(42, pos);
                pos += 1;
                if pos > 500 {
                    state.reset_state();
                    state.unload_lora_adapter();
                    let layers = generate_random_lora(&cfg, 8);
                    match &prefusion_norms {
                        Some(norms) => {
                            state.load_lora_adapter_with_prefusion_norms(layers, 1.0, None, norms)
                        }
                        None => state.load_lora_adapter(layers, 1.0, None),
                    }
                    .expect("reload lora_rank8");
                    state.forward_prefill(&prompt_tokens);
                    pos = prompt_tokens.len();
                }
            });
        });

        state.unload_lora_adapter();
        group.finish();
    }
}

fn bench_metal_decode_q8(c: &mut Criterion) {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        eprintln!("SKIP: metal_decode bench requires macOS + metal-gpu feature");
        let _ = c;
        return;
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        let Some((mut state, _cfg)) = load_q8_state() else {
            eprintln!(
                "SKIP: Q8 model not found at ~/.lattice/models/qwen3.5-0.8b\n\
                 (needs config.json + model.safetensors)"
            );
            return;
        };

        let mut group = c.benchmark_group("metal_decode_q8");
        group.warm_up_time(Duration::from_secs(3));
        group.measurement_time(Duration::from_secs(10));
        group.sample_size(50);

        let prompt_tokens: Vec<u32> = vec![42, 100, 200, 300, 400];
        state.forward_prefill(&prompt_tokens);
        let mut pos = prompt_tokens.len();

        group.throughput(Throughput::Elements(1));
        group.bench_function(BenchmarkId::new("forward_step", "no_adapter"), |b| {
            b.iter(|| {
                let _logits = state.forward_step(42, pos);
                pos += 1;
                if pos > 500 {
                    state.reset_state();
                    state.forward_prefill(&prompt_tokens);
                    pos = prompt_tokens.len();
                }
            });
        });

        group.finish();
    }
}

/// Prompt lengths swept by `metal_prefill_q4`, matching issue #1301's suggestion.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
const PREFILL_PROMPT_LENGTHS: &[usize] = &[128, 512, 1024];

/// Deterministic in-vocab token ids; content doesn't matter for a latency bench, only
/// that every id is a valid embedding row (vocab_size is in the hundreds of thousands,
/// so a small fixed range comfortably avoids the tokenizer's special-token ids near 0).
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn synthetic_prompt_tokens(len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i % 4096)).collect()
}

fn bench_metal_prefill_q4(c: &mut Criterion) {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        eprintln!("SKIP: metal_prefill bench requires macOS + metal-gpu feature");
        let _ = c;
        return;
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        let (mut state, _cfg) = match load_q4_state() {
            Ok(loaded) => loaded,
            Err(error @ Q4SetupError::ModelDirectoryMissing(_)) => {
                eprintln!(
                    "SKIP: {error}\n\
                     (tokenizer expected at ~/.lattice/models/qwen3.5-0.8b/tokenizer.json)"
                );
                return;
            }
            // Same absent-vs-broken classification as bench_metal_decode_q4 above.
            Err(error @ (Q4SetupError::HomeUnset | Q4SetupError::TokenizerMissing(_))) => {
                eprintln!("SKIP: {error}");
                return;
            }
            Err(error @ (Q4SetupError::Config(_) | Q4SetupError::State(_))) => {
                panic!("Q4 setup failed on a present model: {error}");
            }
        };

        let mut group = c.benchmark_group("metal_prefill_q4");
        group.warm_up_time(Duration::from_secs(2));
        group.measurement_time(Duration::from_secs(8));
        group.sample_size(20);

        for &prompt_len in PREFILL_PROMPT_LENGTHS {
            let prompt_tokens = synthetic_prompt_tokens(prompt_len);
            group.throughput(Throughput::Elements(prompt_len as u64));
            group.bench_with_input(
                BenchmarkId::new("forward_prefill", prompt_len),
                &prompt_tokens,
                |b, tokens| {
                    // iter_custom keeps state.reset_state() (fresh KV cache + initial
                    // GDN state) and Instant::now() bracketing outside the callback
                    // Criterion measures: only forward_prefill itself is timed, so a
                    // leaked cache/state from a prior iteration or from the one-time
                    // model load above cannot show up in the reported duration.
                    b.iter_custom(|iters| {
                        let mut elapsed = Duration::ZERO;
                        for _ in 0..iters {
                            state.reset_state();
                            let start = Instant::now();
                            let logits = state.forward_prefill(std::hint::black_box(tokens));
                            elapsed += start.elapsed();
                            std::hint::black_box(logits);
                        }
                        elapsed
                    });
                },
            );
        }

        group.finish();
    }
}

fn bench_locked_metal_decode(c: &mut Criterion) {
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();

    bench_metal_decode_q4(c);
    bench_metal_decode_q8(c);
    bench_metal_prefill_q4(c);
}

criterion_group!(benches, bench_locked_metal_decode);
criterion_main!(benches);
