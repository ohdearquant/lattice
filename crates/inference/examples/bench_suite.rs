//! Unified benchmark suite with structured JSON output for autoresearch.
//!
//! Runs LLM generation, GDN layer, and embedding benchmarks, then outputs
//! structured results that can be consumed by the krons autoresearch pipeline.
//!
//! Usage:
//!   cargo run --release -p lattice-inference --example bench_suite
//!   cargo run --release -p lattice-inference --example bench_suite -- --json
//!   cargo run --release -p lattice-inference --example bench_suite -- --json --baseline benchmarks/baseline.json
//!
//! One wrapper per invocation (`base`, `f16`, `q8`, `q8_neon`, `metal`) with `--llm --wrapper <name>`.
//! A named wrapper whose call did not run or returned no metrics exits 2, and so does a standalone
//! wrapper (`f16`, `q8`, `q8_neon`) that prints `SKIP` or never prints `ROUTE`: a run that did not
//! exercise the wrapper must not read as "no metric changed". `--refusals` additionally runs each
//! standalone wrapper's refusal controls after its timed loop and prints one `REFUSAL` line per
//! control; a control that does not return its exact expected message also exits 2.
//! `--llm --wrapper q8_neon --q8-08b --refusals` uses local 0.8B weights
//! and emits Q8RUN on stdout. Both CPU Q8 arms default to 2B, disable EOS and
//! stop IDs, and check for 20 new tokens. Add `--q8-lengths` to the
//! 0.8B command with refusals to measure 5, 40 and 160 input tokens.
#![allow(clippy::field_reassign_with_default)]
// A test build replaces `main` with the harness, so everything only `main` reaches looks unused.
#![cfg_attr(test, allow(dead_code))]

use lattice_arch::generation::{GenerateConfig, GenerateOutput};
use lattice_inference_core::InferenceError;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Metric collection
// ---------------------------------------------------------------------------

struct Metric {
    name: &'static str,
    value: f64,
    unit: &'static str,
}

// ---------------------------------------------------------------------------
// Stdout markers, refusal controls and the certification gate
// ---------------------------------------------------------------------------

/// Wrappers that print `ROUTE` after a run and `SKIP` when their checkpoint is absent.
const MARKED_WRAPPERS: &[&str] = &["f16", "q8", "q8_neon"];

static ROUTE_SEEN: AtomicBool = AtomicBool::new(false);
static SKIP_SEEN: AtomicBool = AtomicBool::new(false);
static REFUSAL_MISMATCH: AtomicBool = AtomicBool::new(false);
static WRAPPER_MEASURED: AtomicBool = AtomicBool::new(false);

const Q8_SMALL: &str = "--q8-08b";
const Q8_LENGTHS: &str = "--q8-lengths";

fn q8_evidence(line: &str) {
    if std::env::args_os().any(|arg| arg == Q8_SMALL) {
        println!("Q8RUN {line}");
    }
}

fn marker(line: &str) {
    println!("{line}");
    q8_evidence(line);
}

fn emit_route(wrapper: &str, func: &str, calls: usize) {
    marker(&format!("ROUTE wrapper={wrapper} fn={func} calls={calls}"));
    ROUTE_SEEN.store(true, Ordering::Relaxed);
}

fn emit_skip(wrapper: &str, func: &str, model_dir: &str) {
    marker(&format!(
        "SKIP wrapper={wrapper} fn={func} reason=checkpoint_not_found path={model_dir}"
    ));
    SKIP_SEEN.store(true, Ordering::Relaxed);
}

/// Records one refusal arm's outcome. A single mismatch stays recorded for the whole process.
fn record_refusal_arm(all_matched: bool) {
    REFUSAL_MISMATCH.fetch_or(!all_matched, Ordering::Relaxed);
}

/// Appends the metrics one `--llm` wrapper call returned and records whether it returned any.
/// Only wrapper calls go through here, so metrics from the GDN and embedding benchmarks
/// never count as the named wrapper having measured.
fn collect_wrapper_metrics(metrics: &mut Vec<Metric>, returned: Vec<Metric>) {
    if !returned.is_empty() {
        WRAPPER_MEASURED.store(true, Ordering::Relaxed);
    }
    metrics.extend(returned);
}

/// Why this run must not be read as a measurement, or `None` when it may be.
///
/// A refusal-control mismatch refuses every run, whatever the selection. Without it a run
/// with no `--wrapper` is never refused. A run that names a wrapper is refused unless that
/// wrapper's call ran in this process and returned at least one metric (`wrapper_measured`):
/// `base` with no checkpoint, `metal` on a build without `metal-gpu`, and a wrapper named
/// without `--llm` all return nothing. The wrappers in `MARKED_WRAPPERS` are additionally held
/// to their markers: `SKIP` refuses, and a missing `ROUTE` refuses.
fn refusal_to_certify(
    wrapper: Option<&str>,
    routed: bool,
    skipped: bool,
    refusal_mismatch: bool,
    wrapper_measured: bool,
) -> Option<&'static str> {
    if refusal_mismatch {
        return Some("a refusal control did not return its expected message");
    }
    let wrapper = wrapper?;
    if MARKED_WRAPPERS.contains(&wrapper) {
        if skipped {
            return Some("the named wrapper printed SKIP");
        }
        if !routed {
            return Some("the named wrapper printed no ROUTE line");
        }
    }
    if !wrapper_measured {
        return Some("the named wrapper did not run or returned no metrics");
    }
    None
}

/// The gate as `main` applies it: every input but the wrapper name is read from the state the
/// emitters, the refusal recorder and the wrapper collector left in this process.
fn certification_refusal(wrapper: Option<&str>) -> Option<&'static str> {
    refusal_to_certify(
        wrapper,
        ROUTE_SEEN.load(Ordering::Relaxed),
        SKIP_SEEN.load(Ordering::Relaxed),
        REFUSAL_MISMATCH.load(Ordering::Relaxed),
        WRAPPER_MEASURED.load(Ordering::Relaxed),
    )
}

/// One control a standalone wrapper must refuse, and the exact `InvalidInput` text it returns.
struct RefusalControl {
    name: &'static str,
    apply: fn(&mut GenerateConfig),
    message: &'static str,
}

fn refusal_controls() -> [RefusalControl; 4] {
    use lattice_grammar::{GrammarEngine, GrammarSpec};

    [
        RefusalControl {
            name: "grammar",
            apply: |cfg: &mut GenerateConfig| {
                let spec = GrammarSpec::Gbnf("root ::= \"t\" | \"f\"\n".to_string());
                let engine = GrammarEngine::new(&spec, vec![b"t".to_vec(), b"f".to_vec()])
                    .expect("trivial grammar compiles");
                cfg.grammar = Some(std::sync::Arc::new(engine));
            },
            message: "grammar-constrained decoding is not yet supported on this path; \
                 use the Qwen3.5 CPU generate() / generate_streaming(), which implement \
                 grammar masking",
        },
        RefusalControl {
            name: "logprobs",
            apply: |cfg: &mut GenerateConfig| cfg.logprobs = Some(0),
            message: "per-token logprobs are not yet supported on this generation path; \
                 use the Qwen3.5 CPU generate() / generate_streaming() or the Metal \
                 generate_streaming(), which implement logprobs capture",
        },
        RefusalControl {
            name: "stop_strings",
            apply: |cfg: &mut GenerateConfig| cfg.stop_strings = vec!["</s>".to_string()],
            message: "stop_strings is not yet supported on this generation path; \
                 use the Qwen3.5 CPU generate() / generate_streaming() or the Metal \
                 generate() / generate_streaming(), which implement stop-string matching",
        },
        RefusalControl {
            name: "reasoning_budget",
            apply: |cfg: &mut GenerateConfig| cfg.reasoning_budget = Some(16),
            message: "reasoning_budget is not yet supported on this generation path; \
                 use the Qwen3.5 CPU generate() / generate_streaming() or the Metal \
                 generate_streaming(), which implement reasoning-budget forcing",
        },
    ]
}

/// Calls a wrapper once per refusal control and prints one `REFUSAL` line each. Returns whether
/// every control came back as an `InvalidInput` carrying exactly its expected message.
fn run_refusal_arm(
    wrapper: &str,
    call: &dyn Fn(&GenerateConfig) -> Result<GenerateOutput, InferenceError>,
) -> bool {
    let mut all_matched = true;
    for control in refusal_controls() {
        let mut gen_cfg = GenerateConfig::default();
        gen_cfg.max_new_tokens = 1;
        (control.apply)(&mut gen_cfg);
        let matched = matches!(
            call(&gen_cfg),
            Err(InferenceError::InvalidInput(message)) if message == control.message
        );
        marker(&format!(
            "REFUSAL wrapper={wrapper} control={} matched={}",
            control.name,
            u8::from(matched)
        ));
        all_matched &= matched;
    }
    all_matched
}

// ---------------------------------------------------------------------------
// GDN benchmark (no model files needed)
// ---------------------------------------------------------------------------

fn bench_gdn() -> Vec<Metric> {
    use lattice_arch::qwen35_config::Qwen35Config;
    use lattice_compute::attention::gdn::{
        GatedDeltaNetScratch, GatedDeltaNetState, GatedDeltaNetWeights,
    };
    use lattice_compute::attention::gdn_fused::GatedDeltaNetFusedScratch;
    use lattice_model_qwen35::attention::gdn::{gated_delta_net_step, qwen35_gdn_geometry};
    use lattice_model_qwen35::attention::gdn_fused::gated_delta_net_step_fused;

    let cfg = Qwen35Config::qwen35_2b();
    let hidden = cfg.hidden_size;
    let qkv_dim = cfg.linear_qkv_dim();
    let output_dim = cfg.linear_output_dim();
    let num_heads = cfg.linear_num_key_heads;
    let kernel_size = cfg.linear_conv_kernel_dim;

    let mut seed = 42u64;
    let mut rand_f32 = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
    };
    let make_vec =
        |n: usize, r: &mut dyn FnMut() -> f32| -> Vec<f32> { (0..n).map(|_| r() * 0.01).collect() };

    let weights = GatedDeltaNetWeights {
        in_proj_qkv: make_vec(qkv_dim * hidden, &mut rand_f32).into(),
        in_proj_qkv_rows: qkv_dim,
        in_proj_qkv_cols: hidden,
        in_proj_z: make_vec(output_dim * hidden, &mut rand_f32).into(),
        in_proj_z_rows: output_dim,
        in_proj_z_cols: hidden,
        in_proj_b: make_vec(num_heads * hidden, &mut rand_f32),
        in_proj_b_rows: num_heads,
        in_proj_b_cols: hidden,
        in_proj_a: make_vec(num_heads * hidden, &mut rand_f32),
        in_proj_a_rows: num_heads,
        in_proj_a_cols: hidden,
        a_log: make_vec(num_heads, &mut rand_f32),
        dt_bias: make_vec(num_heads, &mut rand_f32),
        conv1d_weight: make_vec(qkv_dim * kernel_size, &mut rand_f32),
        conv_dim: qkv_dim,
        kernel_size,
        norm_weight: make_vec(cfg.linear_value_head_dim, &mut rand_f32),
        out_proj: make_vec(hidden * output_dim, &mut rand_f32).into(),
        out_proj_rows: hidden,
        out_proj_cols: output_dim,
    };

    let input: Vec<f32> = make_vec(hidden, &mut rand_f32);
    let iters = 200;

    // Warmup + reference
    let ref_us = {
        let mut state = GatedDeltaNetState::from_geometry(
            &qwen35_gdn_geometry(&cfg).expect("preset geometry is valid"),
        );
        let mut scratch = GatedDeltaNetScratch::default();
        let mut output = vec![0.0f32; hidden];
        for _ in 0..10 {
            gated_delta_net_step(
                &input,
                &mut state,
                &weights,
                &cfg,
                &mut scratch,
                &mut output,
            );
        }
        state.reset();
        let t0 = Instant::now();
        for _ in 0..iters {
            gated_delta_net_step(
                &input,
                &mut state,
                &weights,
                &cfg,
                &mut scratch,
                &mut output,
            );
        }
        t0.elapsed().as_micros() as f64
    };

    // Warmup + fused
    let fused_us = {
        let mut state = GatedDeltaNetState::from_geometry(
            &qwen35_gdn_geometry(&cfg).expect("preset geometry is valid"),
        );
        let mut scratch = GatedDeltaNetFusedScratch::default();
        let mut output = vec![0.0f32; hidden];
        for _ in 0..10 {
            gated_delta_net_step_fused(
                &input,
                &mut state,
                &weights,
                &cfg,
                &mut scratch,
                &mut output,
                &lattice_compute::lora_hook::NoopLoraHook,
                0,
            );
        }
        state.reset();
        let t0 = Instant::now();
        for _ in 0..iters {
            gated_delta_net_step_fused(
                &input,
                &mut state,
                &weights,
                &cfg,
                &mut scratch,
                &mut output,
                &lattice_compute::lora_hook::NoopLoraHook,
                0,
            );
        }
        t0.elapsed().as_micros() as f64
    };

    let ref_per = ref_us / iters as f64;
    let fused_per = fused_us / iters as f64;
    let speedup = ref_per / fused_per;

    vec![
        Metric {
            name: "gdn_ref_us_per_step",
            value: ref_per,
            unit: "us",
        },
        Metric {
            name: "gdn_fused_us_per_step",
            value: fused_per,
            unit: "us",
        },
        Metric {
            name: "gdn_fused_speedup",
            value: speedup,
            unit: "x",
        },
    ]
}

// ---------------------------------------------------------------------------
// LLM benchmark (Qwen3.5-2B)
// ---------------------------------------------------------------------------

fn bench_llm() -> Vec<Metric> {
    let home = std::env::var("HOME").unwrap();
    let model_dir = format!("{home}/.lattice/models/qwen3.5-2b");
    let dir = std::path::Path::new(&model_dir);

    if !dir.join("model.safetensors").exists() {
        eprintln!("[bench_suite] Qwen3.5-2B model not found at {model_dir}, skipping LLM bench");
        return vec![];
    }

    use lattice_arch::generation::GenerateConfig;
    use lattice_model_qwen35::model::qwen35::Qwen35Model;

    // Load model
    let t_load = Instant::now();
    let model = Qwen35Model::from_safetensors(dir).expect("failed to load Qwen3.5-2B");
    let load_ms = t_load.elapsed().as_millis() as f64;

    let mut gen_cfg = GenerateConfig::default();
    gen_cfg.max_new_tokens = 20;
    gen_cfg.temperature = 0.0;
    gen_cfg.top_k = 1;
    gen_cfg.seed = Some(42);

    // Warmup
    let _ = model.generate("Hello", &gen_cfg);

    // Short prompt benchmark
    let short_prompt = "The capital of France is";
    let n_runs = 3;
    let mut total_tok = 0usize;
    let mut total_ms = 0f64;
    let mut ttft_ms_sum = 0f64;
    let mut prefill_ms_sum = 0f64;

    for _ in 0..n_runs {
        let t0 = Instant::now();
        let result = model
            .generate(short_prompt, &gen_cfg)
            .expect("generate failed");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let gen_tokens = result.generated_tokens;
        let prompt_tokens = result.prompt_tokens;

        // Estimate TTFT: total_time * (prompt_tokens / (prompt_tokens + gen_tokens))
        // This is approximate — true TTFT requires instrumented prefill
        let prefill_frac = prompt_tokens as f64 / (prompt_tokens + gen_tokens) as f64;
        let est_ttft = elapsed_ms * prefill_frac;
        let est_prefill_per_tok = est_ttft / prompt_tokens as f64;

        total_tok += gen_tokens;
        total_ms += elapsed_ms;
        ttft_ms_sum += est_ttft;
        prefill_ms_sum += est_prefill_per_tok;
    }

    let avg_ms = total_ms / n_runs as f64;
    let tok_per_sec = total_tok as f64 / (total_ms / 1000.0);
    let avg_ttft = ttft_ms_sum / n_runs as f64;
    let avg_prefill_per_tok = prefill_ms_sum / n_runs as f64;

    vec![
        Metric {
            name: "llm_load_ms",
            value: load_ms,
            unit: "ms",
        },
        Metric {
            name: "llm_tok_per_sec",
            value: tok_per_sec,
            unit: "tok/s",
        },
        Metric {
            name: "llm_ttft_ms",
            value: avg_ttft,
            unit: "ms",
        },
        Metric {
            name: "llm_prefill_ms_per_tok",
            value: avg_prefill_per_tok,
            unit: "ms/tok",
        },
        Metric {
            name: "llm_total_ms_20tok",
            value: avg_ms,
            unit: "ms",
        },
    ]
}

// ---------------------------------------------------------------------------
// F16 LLM benchmark (Qwen3.5-2B with half-precision weights)
// ---------------------------------------------------------------------------

#[cfg(feature = "f16")]
fn bench_llm_f16(refusals: bool) -> Vec<Metric> {
    let home = std::env::var("HOME").unwrap();
    let model_dir = format!("{home}/.lattice/models/qwen3.5-2b");
    let dir = std::path::Path::new(&model_dir);

    if !dir.join("model.safetensors").exists() {
        eprintln!("[bench_suite] Qwen3.5-2B model not found, skipping f16 LLM bench");
        // Machine-readable companion to the eprintln above: a paired run
        // (scripts/bench-command.sh --durable base/head) checks this line on
        // stdout so a checkpoint-absent invocation cannot silently read as a
        // clean "no metrics changed" measurement.
        emit_skip("f16", "generate_f16", &model_dir);
        return vec![];
    }

    use lattice_arch::generation::GenerateConfig;
    use lattice_arch::qwen35_config::Qwen35Config;
    use lattice_compute::rope::RopeTable;
    use lattice_model_qwen35::forward::cpu_f16::generate_f16;
    use lattice_model_qwen35::weights::f16_weights::load_f16_weights;
    use lattice_tokenizer::BpeTokenizer;
    use lattice_weights::SafetensorsFile;

    let cfg = Qwen35Config::qwen35_2b();
    let tokenizer = BpeTokenizer::from_tokenizer_json(&dir.join("tokenizer.json"))
        .expect("failed to load tokenizer");
    let rope_dim = cfg.rope_dim();
    let rope_max = cfg.max_position_embeddings.min(8192);
    let rope = RopeTable::new(rope_dim, rope_max, cfg.rope_theta);
    let sf =
        SafetensorsFile::open(&dir.join("model.safetensors")).expect("failed to open safetensors");

    let t_load = Instant::now();
    let f16_weights = load_f16_weights(&sf, &cfg).expect("failed to load f16 weights");
    let load_ms = t_load.elapsed().as_millis() as f64;

    let mut gen_cfg = GenerateConfig::default();
    gen_cfg.max_new_tokens = 20;
    gen_cfg.temperature = 0.0;
    gen_cfg.top_k = 1;
    gen_cfg.seed = Some(42);

    // Warmup
    let _ = generate_f16(&f16_weights, &cfg, &tokenizer, &rope, "Hello", &gen_cfg);

    let short_prompt = "The capital of France is";
    let n_runs = 3;
    let mut total_tok = 0usize;
    let mut total_ms = 0f64;

    for _ in 0..n_runs {
        let t0 = Instant::now();
        let result = generate_f16(
            &f16_weights,
            &cfg,
            &tokenizer,
            &rope,
            short_prompt,
            &gen_cfg,
        )
        .expect("f16 generate failed");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_tok += result.generated_tokens;
        total_ms += elapsed_ms;
    }

    // Printed only after `n_runs` successful `.expect()`-checked calls above
    // (the warmup call's result is discarded and does not gate this line): a
    // paired run greps for this to prove the wrapper it named actually ran,
    // rather than trusting an unchanged metric to mean "no regression".
    emit_route("f16", "generate_f16", n_runs);

    if refusals {
        let all_matched = run_refusal_arm("f16", &|refusal_cfg| {
            generate_f16(&f16_weights, &cfg, &tokenizer, &rope, "Hello", refusal_cfg)
        });
        record_refusal_arm(all_matched);
    }

    let tok_per_sec = total_tok as f64 / (total_ms / 1000.0);
    let avg_ms = total_ms / n_runs as f64;

    vec![
        Metric {
            name: "f16_load_ms",
            value: load_ms,
            unit: "ms",
        },
        Metric {
            name: "f16_tok_per_sec",
            value: tok_per_sec,
            unit: "tok/s",
        },
        Metric {
            name: "f16_total_ms_20tok",
            value: avg_ms,
            unit: "ms",
        },
    ]
}

fn q8_mode(args: &[String], wrapper: Option<&str>) -> Result<(&'static str, bool), &'static str> {
    let flags: Vec<_> = args
        .iter()
        .map(String::as_str)
        .filter(|s| s.starts_with("--q8-"))
        .collect();
    let sweep = match flags.as_slice() {
        [] => return Ok(("2b", false)),
        [Q8_SMALL] => false,
        [Q8_SMALL, Q8_LENGTHS] | [Q8_LENGTHS, Q8_SMALL]
            if args.iter().any(|s| s == "--refusals") =>
        {
            true
        }
        _ => return Err("use --q8-08b once, optionally with --q8-lengths and --refusals"),
    };
    if !matches!(wrapper, Some("q8" | "q8_neon"))
        || !args.iter().any(|s| s == "--llm")
        || args.iter().filter(|s| *s == "--wrapper").count() != 1
    {
        return Err("use --q8-08b once with --llm --wrapper q8 or q8_neon");
    }
    Ok(("0.8b", sweep))
}

fn bench_llm_q8(wrapper: &str, size: &str, refusals: bool, sweep: bool) -> Vec<Metric> {
    use lattice_compute::rope::RopeTable;
    use lattice_model_qwen35::forward::{cpu_q8, neon_forward};
    use lattice_model_qwen35::model::qwen35::Qwen35Model;

    let func = match wrapper {
        "q8" => "generate_q8",
        "q8_neon" => "generate_q8_neon",
        _ => panic!("invalid Q8 wrapper {wrapper}"),
    };
    let home = std::env::var("HOME").expect("HOME not set");
    let path = format!("{home}/.lattice/models/qwen3.5-{size}");
    let dir = std::path::Path::new(&path);
    if !dir.join("model.safetensors").is_file()
        && !dir.join("model.safetensors.index.json").is_file()
    {
        emit_skip(wrapper, func, &path);
        return vec![];
    }
    let mut model = Qwen35Model::from_safetensors(dir).expect("failed to load Qwen3.5");
    model.set_eos_token_id(u32::MAX);
    let cfg = model.config().clone();
    let tokenizer = model.tokenizer().clone();
    let rope = RopeTable::new(
        cfg.rope_dim(),
        cfg.max_position_embeddings.min(8192),
        cfg.rope_theta,
    );
    let start = Instant::now();
    let metrics = if wrapper == "q8" {
        let weights = cpu_q8::quantize_from_model(&model).expect("Q8 quantization failed");
        let ms = start.elapsed().as_millis() as f64;
        drop(model);
        time_q8(wrapper, func, ms, refusals, sweep, |prompt, gen_cfg| {
            cpu_q8::generate_q8(&weights, &cfg, &tokenizer, &rope, prompt, gen_cfg)
        })
    } else {
        let weights =
            neon_forward::quantize_model(model.weights(), &cfg).expect("Q8_0 quantization failed");
        let ms = start.elapsed().as_millis() as f64;
        drop(model);
        time_q8(wrapper, func, ms, refusals, sweep, |prompt, gen_cfg| {
            neon_forward::generate_q8_neon(&weights, &cfg, &tokenizer, &rope, prompt, gen_cfg)
        })
    };
    q8_evidence(&format!(
        "MODEL wrapper={wrapper} path={path} hidden={} layers={} vocab={}",
        cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size
    ));
    metrics
}

fn time_q8(
    wrapper: &str,
    func: &str,
    quant_ms: f64,
    refusals: bool,
    sweep: bool,
    generate: impl Fn(&str, &GenerateConfig) -> Result<GenerateOutput, InferenceError>,
) -> Vec<Metric> {
    use lattice_arch::stop_reason::StopReason;
    let mut cfg = GenerateConfig::default();
    cfg.max_new_tokens = 20;
    cfg.stop_token_ids.clear();
    cfg.temperature = 0.0;
    cfg.top_k = 1;
    cfg.seed = Some(42);

    let checked = |prompt: &str| {
        let start = Instant::now();
        let out = generate(prompt, &cfg).expect("Q8 generation failed");
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        assert!(out.prompt_tokens > 0 && !out.stopped);
        assert_eq!(out.stop_reason, Some(StopReason::Length));
        assert_eq!(out.generated_tokens, 20);
        assert_eq!(out.token_ids.len(), 20);
        (ms, out)
    };
    let (quant, series) = if wrapper == "q8" {
        (
            "q8_quant_ms",
            [
                ("q8_tok_per_sec", "q8_total_ms_20tok"),
                ("q8_tok_per_sec_40in", "q8_total_ms_20tok_40in"),
                ("q8_tok_per_sec_160in", "q8_total_ms_20tok_160in"),
            ],
        )
    } else {
        (
            "q8_neon_quant_ms",
            [
                ("q8_neon_tok_per_sec", "q8_neon_total_ms_20tok"),
                ("q8_neon_tok_per_sec_40in", "q8_neon_total_ms_20tok_40in"),
                ("q8_neon_tok_per_sec_160in", "q8_neon_total_ms_20tok_160in"),
            ],
        )
    };
    checked("Hello");
    let metric = |name, value, unit| Metric { name, value, unit };
    let mut metrics = vec![metric(quant, quant_ms, "ms")];
    let mut summaries = Vec::new();
    let mut calls = 0;
    let lengths: &[usize] = if sweep { &[5, 40, 160] } else { &[5] };
    for (&length, (rate, elapsed)) in lengths.iter().zip(series) {
        let text = "The capital of France is ".repeat(length / 5);
        let prompt = text.trim_end();
        let runs = [(); 3].map(|_| checked(prompt));
        for (index, (ms, out)) in runs.iter().enumerate() {
            if sweep {
                assert_eq!(out.prompt_tokens, length, "{wrapper} input length");
            }
            assert_eq!(out.token_ids, runs[0].1.token_ids, "{wrapper} IDs differ");
            q8_evidence(&format!(
                "RUN wrapper={wrapper} run={} ms={ms:.6} prompt={} ids={:?}",
                index + 1,
                out.prompt_tokens,
                out.token_ids
            ));
        }
        let total_ms: f64 = runs.iter().map(|run| run.0).sum();
        assert!(total_ms > 0.0);
        let avg_ms = total_ms / runs.len() as f64;
        let tok_s = 20_000.0 / avg_ms;
        let label = if sweep {
            format!(" prompt={length}")
        } else {
            String::new()
        };
        summaries.push(format!(
            "SUMMARY wrapper={wrapper} quant_ms={quant_ms} avg_ms={avg_ms:.6} tok_s={tok_s:.6}{label}"
        ));
        metrics.push(metric(rate, tok_s, "tok/s"));
        metrics.push(metric(elapsed, avg_ms, "ms"));
        calls += runs.len();
    }
    emit_route(wrapper, func, calls);
    if refusals {
        record_refusal_arm(run_refusal_arm(wrapper, &|config| {
            generate("Hello", config)
        }));
    }
    for summary in summaries {
        q8_evidence(&summary);
    }
    metrics
}

// ---------------------------------------------------------------------------
// Metal GPU LLM benchmark (Qwen3.5-2B on Metal)
// ---------------------------------------------------------------------------

#[cfg(feature = "metal-gpu")]
fn bench_llm_metal() -> Vec<Metric> {
    let home = std::env::var("HOME").unwrap();
    let model_dir = format!("{home}/.lattice/models/qwen3.5-2b");
    let dir = std::path::Path::new(&model_dir);

    if !dir.join("model.safetensors").exists() {
        eprintln!("[bench_suite] Qwen3.5-2B model not found, skipping Metal GPU bench");
        return vec![];
    }

    use lattice_arch::generation::GenerateConfig;
    use lattice_model_qwen35::forward::metal_qwen35::MetalQwen35State;
    use lattice_model_qwen35::model::qwen35::Qwen35Model;
    use lattice_tokenizer::BpeTokenizer;

    let model = Qwen35Model::from_safetensors(dir).expect("failed to load Qwen3.5-2B");
    let cfg = model.config().clone();
    let tokenizer = BpeTokenizer::from_tokenizer_json(&dir.join("tokenizer.json"))
        .expect("failed to load tokenizer");

    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();
    let t_init = Instant::now();
    let mut metal_state =
        MetalQwen35State::new(model.weights(), &cfg, 4096).expect("failed to init Metal GPU state");
    let init_ms = t_init.elapsed().as_millis() as f64;

    let mut gen_cfg = GenerateConfig::default();
    gen_cfg.max_new_tokens = 20;
    gen_cfg.temperature = 0.0;
    gen_cfg.top_k = 1;
    gen_cfg.seed = Some(42);

    // Warmup
    let _ = metal_state.generate("Hello", &tokenizer, &gen_cfg);
    metal_state.reset_state();

    let short_prompt = "The capital of France is";
    let n_runs = 3;
    let mut total_tok = 0usize;
    let mut total_ms = 0f64;

    for _ in 0..n_runs {
        metal_state.reset_state();
        let t0 = Instant::now();
        let result = metal_state
            .generate(short_prompt, &tokenizer, &gen_cfg)
            .expect("generation failed");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_tok += result.generated_tokens;
        total_ms += elapsed_ms;
    }

    let tok_per_sec = total_tok as f64 / (total_ms / 1000.0);
    let avg_ms = total_ms / n_runs as f64;

    // Drop f32 model to free memory
    drop(model);

    vec![
        Metric {
            name: "metal_init_ms",
            value: init_ms,
            unit: "ms",
        },
        Metric {
            name: "metal_tok_per_sec",
            value: tok_per_sec,
            unit: "tok/s",
        },
        Metric {
            name: "metal_total_ms_20tok",
            value: avg_ms,
            unit: "ms",
        },
    ]
}

// ---------------------------------------------------------------------------
// Embedding benchmark (Qwen3-0.6B)
// ---------------------------------------------------------------------------

fn bench_embedding() -> Vec<Metric> {
    let home = std::env::var("HOME").unwrap();
    let model_dir = format!("{home}/.lattice/models/qwen3-embedding-0.6b");
    let dir = std::path::Path::new(&model_dir);

    if !dir.join("model.safetensors").exists() {
        eprintln!(
            "[bench_suite] Qwen3-0.6B model not found at {model_dir}, skipping embedding bench"
        );
        return vec![];
    }

    let t_load = Instant::now();
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();
    let model =
        lattice_inference::QwenModel::from_directory(dir).expect("failed to load Qwen3-0.6B");
    let load_ms = t_load.elapsed().as_millis() as f64;

    // Warmup
    let _ = model.encode("warmup").unwrap();

    let short = "hello world";
    let medium = "The Qwen3 embedding model uses a decoder-only transformer architecture with \
                  grouped query attention, rotary position embeddings, SwiGLU FFN, and RMS \
                  normalization for efficient multilingual text representation across 100+ languages.";
    let long_text = "The Qwen3 embedding model uses a decoder-only transformer architecture \
                     with grouped query attention and rotary position embeddings for efficient \
                     multilingual text representation. "
        .repeat(25);

    let mut results = vec![Metric {
        name: "embed_load_ms",
        value: load_ms,
        unit: "ms",
    }];

    for (label, text, n) in [
        ("embed_short_ms", short, 10),
        ("embed_medium_ms", medium, 5),
        ("embed_long_ms", long_text.as_str(), 3),
    ] {
        let t = Instant::now();
        for _ in 0..n {
            let _ = model.encode(text).unwrap();
        }
        let ms = t.elapsed().as_millis() as f64 / n as f64;
        results.push(Metric {
            name: label,
            value: ms,
            unit: "ms",
        });
    }

    results
}

// ---------------------------------------------------------------------------
// Baseline comparison
// ---------------------------------------------------------------------------

fn load_baseline(path: &str) -> Vec<(String, f64)> {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[bench_suite] Failed to read baseline {path}: {e}");
            return vec![];
        }
    };

    // Minimal JSON parsing — extract "name": {"value": N} pairs
    let mut entries = Vec::new();
    let metrics_start = content.find("\"metrics\"").unwrap_or(0);
    let section = &content[metrics_start..];

    // Find each metric key and its value
    let mut pos = 0;
    while pos < section.len() {
        // Find next quoted key after "metrics"
        if let Some(key_start) = section[pos..].find('"') {
            let ks = pos + key_start + 1;
            if let Some(key_end) = section[ks..].find('"') {
                let key = &section[ks..ks + key_end];
                // Skip non-metric keys
                if key == "metrics"
                    || key == "version"
                    || key == "created"
                    || key == "device"
                    || key == "commit"
                    || key == "value"
                    || key == "unit"
                    || key == "description"
                {
                    pos = ks + key_end + 1;
                    continue;
                }
                // Look for "value": NUMBER
                let after_key = &section[ks + key_end..];
                if let Some(val_idx) = after_key.find("\"value\"") {
                    let val_section = &after_key[val_idx + 8..];
                    // Skip whitespace and colon
                    let trimmed =
                        val_section.trim_start_matches(|c: char| c == ':' || c.is_whitespace());
                    if !trimmed.starts_with("null") {
                        // Parse number
                        let num_end = trimmed
                            .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
                            .unwrap_or(trimmed.len());
                        if let Ok(val) = trimmed[..num_end].parse::<f64>() {
                            entries.push((key.to_string(), val));
                        }
                    }
                }
                pos = ks + key_end + 1;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    entries
}

// ---------------------------------------------------------------------------
// Output formatting
// ---------------------------------------------------------------------------

fn print_json(metrics: &[Metric]) {
    // Get commit hash
    let commit = std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());

    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    println!("{{");
    println!("  \"commit\": \"{commit}\",");
    println!("  \"timestamp\": {timestamp},");
    println!("  \"device\": \"{}\",", detect_device());
    println!("  \"metrics\": [");

    for (i, m) in metrics.iter().enumerate() {
        let comma = if i + 1 < metrics.len() { "," } else { "" };
        println!(
            "    {{\"name\": \"{}\", \"value\": {:.4}, \"unit\": \"{}\"}}{comma}",
            m.name, m.value, m.unit
        );
    }

    println!("  ]");
    println!("}}");
}

fn print_table(metrics: &[Metric], baseline: &[(String, f64)]) {
    println!("╔══════════════════════════════╦══════════════╦════════╦══════════╗");
    println!("║ Metric                       ║ Value        ║ Unit   ║ vs Base  ║");
    println!("╠══════════════════════════════╬══════════════╬════════╬══════════╣");

    for m in metrics {
        let base_delta = baseline
            .iter()
            .find(|(k, _)| k == m.name)
            .map(|(_, base)| {
                let pct = (m.value - base) / base * 100.0;
                if pct.abs() < 0.5 {
                    "  ~same ".to_string()
                } else if pct > 0.0 {
                    // For tok/s higher is better, for latency lower is better
                    let is_higher_better =
                        m.name.contains("tok_per_sec") || m.name.contains("speedup");
                    if (pct > 0.0) == is_higher_better {
                        format!(" +{pct:>5.1}% ")
                    } else {
                        format!(" {pct:>+5.1}% ")
                    }
                } else {
                    let is_higher_better =
                        m.name.contains("tok_per_sec") || m.name.contains("speedup");
                    if (pct < 0.0) != is_higher_better {
                        format!(" {pct:>5.1}% ")
                    } else {
                        format!(" {pct:>+5.1}% ")
                    }
                }
            })
            .unwrap_or_else(|| "   N/A  ".to_string());

        println!(
            "║ {:<28} ║ {:>12.2} ║ {:<6} ║{base_delta}║",
            m.name, m.value, m.unit
        );
    }

    println!("╚══════════════════════════════╩══════════════╩════════╩══════════╝");
}

fn detect_device() -> String {
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|| "Apple Silicon".to_string())
    }
    #[cfg(not(target_os = "macos"))]
    {
        "Unknown".to_string()
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let json_mode = args.iter().any(|a| a == "--json");
    let baseline_path = args
        .iter()
        .position(|a| a == "--baseline")
        .and_then(|i| args.get(i + 1))
        .map(std::string::String::as_str);

    // Select which benchmarks to run
    let run_all = !args
        .iter()
        .any(|a| a == "--llm" || a == "--gdn" || a == "--embed");
    let run_llm = run_all || args.iter().any(|a| a == "--llm");
    let run_gdn = run_all || args.iter().any(|a| a == "--gdn");
    let run_embed = run_all || args.iter().any(|a| a == "--embed");

    // Select one LLM route per invocation, inside the `--llm` category: one of
    // "base" (`Qwen35Model::generate`), "f16", "q8", "q8_neon", "metal". Absent
    // (the default), every route in the category runs, unchanged from before
    // this flag existed. Named, only that route runs -- so a paired
    // base-vs-head measurement can isolate one standalone wrapper's `ROUTE`
    // marker without the timing noise of running the other four.
    const VALID_WRAPPERS: &[&str] = &["base", "f16", "q8", "q8_neon", "metal"];
    let wrapper_filter: Option<&str> = match args.iter().position(|a| a == "--wrapper") {
        None => None,
        Some(i) => match args.get(i + 1).map(std::string::String::as_str) {
            Some(v) if VALID_WRAPPERS.contains(&v) => Some(v),
            Some(v) => {
                eprintln!("[bench_suite] --wrapper {v:?} is not one of {VALID_WRAPPERS:?}");
                std::process::exit(2);
            }
            None => {
                eprintln!("[bench_suite] --wrapper requires a value, one of {VALID_WRAPPERS:?}");
                std::process::exit(2);
            }
        },
    };
    let (size, sweep) = q8_mode(&args, wrapper_filter).unwrap_or_else(|message| {
        eprintln!("[bench_suite] {message}");
        std::process::exit(2);
    });
    let run_wrapper = |name: &str| wrapper_filter.is_none_or(|w| w == name);
    let refusals = args.iter().any(|a| a == "--refusals");

    eprintln!("[bench_suite] Starting benchmark suite...");
    let t_total = Instant::now();

    let mut metrics = Vec::new();

    if run_gdn {
        eprintln!("[bench_suite] Running GDN benchmark...");
        metrics.extend(bench_gdn());
    }

    if run_llm {
        if run_wrapper("base") {
            eprintln!("[bench_suite] Running LLM benchmark (Qwen3.5-2B)...");
            collect_wrapper_metrics(&mut metrics, bench_llm());
        }

        #[cfg(feature = "f16")]
        if run_wrapper("f16") {
            eprintln!("[bench_suite] Running F16 LLM benchmark (Qwen3.5-2B)...");
            collect_wrapper_metrics(&mut metrics, bench_llm_f16(refusals));
        }

        for wrapper in ["q8", "q8_neon"] {
            if run_wrapper(wrapper) {
                collect_wrapper_metrics(&mut metrics, bench_llm_q8(wrapper, size, refusals, sweep));
            }
        }
        #[cfg(feature = "metal-gpu")]
        if run_wrapper("metal") {
            eprintln!("[bench_suite] Running Metal GPU LLM benchmark (Qwen3.5-2B)...");
            collect_wrapper_metrics(&mut metrics, bench_llm_metal());
        }
    }

    if run_embed {
        eprintln!("[bench_suite] Running embedding benchmark (Qwen3-0.6B)...");
        metrics.extend(bench_embedding());
    }

    let total_s = t_total.elapsed().as_secs_f64();
    eprintln!(
        "[bench_suite] Done in {total_s:.1}s ({} metrics collected)",
        metrics.len()
    );

    if let Some(reason) = certification_refusal(wrapper_filter) {
        eprintln!("[bench_suite] refusing to certify this run: {reason}");
        std::process::exit(2);
    }

    // Load baseline for comparison
    let baseline = baseline_path.map(load_baseline).unwrap_or_default();

    if json_mode {
        print_json(&metrics);
    } else {
        print_table(&metrics, &baseline);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lattice_arch::qwen35_config::Qwen35Config;
    use lattice_compute::rope::RopeTable;
    use lattice_tokenizer::BpeTokenizer;

    #[test]
    fn small_checkpoint_requires_one_named_cpu_q8_arm() {
        let parse = |line: &str, wrapper| {
            let args: Vec<_> = line.split_whitespace().map(str::to_owned).collect();
            q8_mode(&args, wrapper)
        };
        assert_eq!(parse("--llm", None), Ok(("2b", false)));
        for name in ["q8", "q8_neon"] {
            let flags = format!("--llm --wrapper {name}");
            assert_eq!(parse(&flags, Some(name)), Ok(("2b", false)));
            let small = format!("{flags} --q8-08b");
            assert_eq!(
                parse(&format!("{small} --refusals"), Some(name)),
                Ok(("0.8b", false))
            );
            for mode in ["--q8-08b --q8-lengths", "--q8-lengths --q8-08b"] {
                let cmd = format!("{flags} {mode} --refusals");
                assert_eq!(parse(&cmd, Some(name)), Ok(("0.8b", true)));
                assert!(parse(&format!("{cmd} --q8-lengths"), Some(name)).is_err());
            }
            assert!(parse(&format!("{flags} --q8-lengths --refusals"), Some(name)).is_err());
            for suffix in [" --q8-08b", "=x", " --wrapper q8", " --q8-lengths"] {
                assert!(parse(&format!("{small}{suffix}"), Some(name)).is_err());
            }
        }
        assert!(parse("--llm --q8-08b", None).is_err());
        assert!(parse("--wrapper q8 --q8-08b", Some("q8")).is_err());
        assert!(parse("--llm --wrapper f16 --q8-08b", Some("f16")).is_err());
    }

    #[test]
    fn q8_lengths_measure_three_independent_triplets_and_keep_controls() {
        let _guard = clean_state();
        for (wrapper, sweep) in [("q8", false), ("q8", true), ("q8_neon", true)] {
            let inputs = std::cell::RefCell::new(Vec::new());
            let controls = std::cell::Cell::new(0usize);
            let metrics = time_q8(wrapper, "fixture", 7.0, true, sweep, |prompt, cfg| {
                if cfg.max_new_tokens == 1 {
                    let i = controls.get();
                    controls.set(i + 1);
                    return Err(InferenceError::InvalidInput(
                        refusal_controls()[i].message.into(),
                    ));
                }
                assert_eq!(cfg.max_new_tokens, 20);
                let n = prompt.split_whitespace().count();
                inputs.borrow_mut().push(n);
                Ok(GenerateOutput {
                    text: String::new(),
                    token_ids: vec![n as u32; 20],
                    prompt_tokens: n,
                    generated_tokens: 20,
                    stopped: false,
                    stop_reason: Some(lattice_arch::stop_reason::StopReason::Length),
                    token_logprobs: Vec::new(),
                })
            });
            let expected = [1, 5, 5, 5, 40, 40, 40, 160, 160, 160];
            let count = if sweep { 10 } else { 4 };
            assert_eq!(inputs.into_inner().as_slice(), &expected[..count]);
            assert_eq!(controls.get(), 4);
            assert!(!REFUSAL_MISMATCH.load(Ordering::Relaxed));
            let names: std::collections::HashSet<_> = metrics.iter().map(|m| m.name).collect();
            assert_eq!(names.len(), if sweep { 7 } else { 3 });
            assert_eq!(names.len(), metrics.len());
        }
    }

    #[test]
    fn named_wrapper_that_skips_is_not_certified() {
        for &wrapper in MARKED_WRAPPERS {
            assert_eq!(
                refusal_to_certify(Some(wrapper), false, true, false, true),
                Some("the named wrapper printed SKIP"),
                "{wrapper}"
            );
        }
    }

    #[test]
    fn named_wrapper_without_route_is_not_certified() {
        for &wrapper in MARKED_WRAPPERS {
            assert_eq!(
                refusal_to_certify(Some(wrapper), false, false, false, true),
                Some("the named wrapper printed no ROUTE line"),
                "{wrapper}"
            );
        }
    }

    #[test]
    fn routed_named_wrapper_is_certified() {
        for &wrapper in MARKED_WRAPPERS {
            assert_eq!(
                refusal_to_certify(Some(wrapper), true, false, false, true),
                None,
                "{wrapper}"
            );
        }
    }

    #[test]
    fn any_named_wrapper_that_measured_nothing_is_not_certified() {
        for wrapper in ["base", "f16", "q8", "q8_neon", "metal"] {
            assert_eq!(
                refusal_to_certify(Some(wrapper), true, false, false, false),
                Some("the named wrapper did not run or returned no metrics"),
                "{wrapper}"
            );
        }
        for wrapper in ["base", "metal"] {
            assert_eq!(
                refusal_to_certify(Some(wrapper), false, false, false, true),
                None,
                "{wrapper}"
            );
        }
    }

    #[test]
    fn default_run_is_not_held_to_any_wrapper_marker() {
        assert_eq!(refusal_to_certify(None, false, true, false, false), None);
        assert_eq!(refusal_to_certify(None, false, false, false, false), None);
        assert_eq!(refusal_to_certify(None, true, true, false, true), None);
    }

    #[test]
    fn refusal_mismatch_is_not_certified_for_any_selection() {
        for wrapper in [
            None,
            Some("base"),
            Some("f16"),
            Some("q8_neon"),
            Some("metal"),
        ] {
            assert_eq!(
                refusal_to_certify(wrapper, true, false, true, true),
                Some("a refusal control did not return its expected message"),
                "{wrapper:?}"
            );
        }
    }

    // The tests below read the process-wide flags the emitters, the refusal recorder and the
    // wrapper collector write, so they run one at a time and each starts from a clean state.
    static STATE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn clean_state() -> std::sync::MutexGuard<'static, ()> {
        let guard = STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for flag in [
            &ROUTE_SEEN,
            &SKIP_SEEN,
            &REFUSAL_MISMATCH,
            &WRAPPER_MEASURED,
        ] {
            flag.store(false, Ordering::Relaxed);
        }
        guard
    }

    fn one_metric() -> Vec<Metric> {
        vec![Metric {
            name: "m",
            value: 1.0,
            unit: "x",
        }]
    }

    #[test]
    fn clean_state_refuses_a_named_wrapper_and_passes_the_default_run() {
        let _guard = clean_state();
        assert_eq!(certification_refusal(None), None);
        for wrapper in ["base", "f16", "q8", "q8_neon", "metal"] {
            assert!(certification_refusal(Some(wrapper)).is_some(), "{wrapper}");
        }
    }

    #[test]
    fn emit_route_and_collected_metrics_certify_a_marked_wrapper() {
        let _guard = clean_state();
        let mut metrics = Vec::new();
        emit_route("q8", "generate_q8", 3);
        collect_wrapper_metrics(&mut metrics, one_metric());
        assert_eq!(metrics.len(), 1);
        assert_eq!(certification_refusal(Some("q8")), None);
    }

    #[test]
    fn emit_route_without_collected_metrics_is_not_certified() {
        let _guard = clean_state();
        emit_route("q8", "generate_q8", 3);
        assert_eq!(
            certification_refusal(Some("q8")),
            Some("the named wrapper did not run or returned no metrics")
        );
    }

    #[test]
    fn emit_skip_is_not_certified_even_with_a_route_and_metrics() {
        let _guard = clean_state();
        let mut metrics = Vec::new();
        emit_skip("f16", "generate_f16", "/nowhere");
        assert_eq!(
            certification_refusal(Some("f16")),
            Some("the named wrapper printed SKIP")
        );
        emit_route("f16", "generate_f16", 3);
        collect_wrapper_metrics(&mut metrics, one_metric());
        assert_eq!(
            certification_refusal(Some("f16")),
            Some("the named wrapper printed SKIP")
        );
    }

    #[test]
    fn collected_metrics_certify_an_unmarked_wrapper_only_when_non_empty() {
        let _guard = clean_state();
        let mut metrics = Vec::new();
        collect_wrapper_metrics(&mut metrics, Vec::new());
        assert!(metrics.is_empty());
        assert_eq!(
            certification_refusal(Some("base")),
            Some("the named wrapper did not run or returned no metrics")
        );
        collect_wrapper_metrics(&mut metrics, one_metric());
        assert_eq!(certification_refusal(Some("base")), None);
        assert_eq!(certification_refusal(Some("metal")), None);
    }

    #[test]
    fn a_recorded_refusal_mismatch_refuses_every_selection_and_stays_recorded() {
        let _guard = clean_state();
        record_refusal_arm(true);
        assert_eq!(certification_refusal(None), None);
        record_refusal_arm(false);
        let expected = Some("a refusal control did not return its expected message");
        assert_eq!(certification_refusal(None), expected);
        assert_eq!(certification_refusal(Some("base")), expected);
        record_refusal_arm(true);
        assert_eq!(certification_refusal(None), expected);
    }

    fn hollow_fixture() -> (Qwen35Config, BpeTokenizer, RopeTable) {
        let mut vocab = std::collections::HashMap::new();
        for (i, c) in ["h", "e", "l", "o"].iter().enumerate() {
            vocab.insert((*c).to_string(), i as u32);
        }
        let merges = vec![
            ("h".to_string(), "e".to_string()),
            ("he".to_string(), "l".to_string()),
        ];
        let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab, merges).unwrap();
        let cfg = Qwen35Config::qwen35_2b();
        let rope = RopeTable::new(cfg.rope_dim(), 8, cfg.rope_theta);
        (cfg, tokenizer, rope)
    }

    /// Each refusal fires before any weight is read, so empty weights are enough and the
    /// expected messages are checked against the real wrappers without a checkpoint.
    #[test]
    fn refusal_arm_matches_every_control_on_all_three_wrappers() {
        use lattice_model_qwen35::forward::cpu_f16::generate_f16;
        use lattice_model_qwen35::forward::cpu_q8::generate_q8;
        use lattice_model_qwen35::forward::neon_forward::{Q8NeonModel, generate_q8_neon};
        use lattice_model_qwen35::weights::q8_weights::Q8ModelWeights;
        use lattice_weights::f16_weights::F16ModelWeights;

        let (cfg, tokenizer, rope) = hollow_fixture();

        let f16_weights = F16ModelWeights {
            embed_tokens: vec![],
            final_norm: vec![],
            layers: vec![],
        };
        assert!(run_refusal_arm("f16", &|refusal_cfg| {
            generate_f16(&f16_weights, &cfg, &tokenizer, &rope, "hello", refusal_cfg)
        }));

        let q8_weights = Q8ModelWeights {
            embed_tokens: vec![],
            final_norm: vec![],
            layers: vec![],
        };
        assert!(run_refusal_arm("q8", &|refusal_cfg| {
            generate_q8(&q8_weights, &cfg, &tokenizer, &rope, "hello", refusal_cfg)
        }));

        let q8_model = Q8NeonModel {
            embed_tokens: vec![],
            final_norm: vec![],
            lm_head_packed: vec![],
            lm_head_rows: 0,
            lm_head_cols: 0,
            layers: vec![],
        };
        assert!(run_refusal_arm("q8_neon", &|refusal_cfg| {
            generate_q8_neon(&q8_model, &cfg, &tokenizer, &rope, "hello", refusal_cfg)
        }));
    }

    /// A wrapper that returns some other error, another error variant, or a successful
    /// generation instead of the refusal must be reported as a mismatch: the arm has to be
    /// able to fail.
    #[test]
    fn refusal_arm_reports_a_wrapper_with_the_wrong_message() {
        let wrong_message = run_refusal_arm("wrong", &|_| {
            Err(lattice_inference_core::InferenceError::InvalidInput(
                "a different message".to_string(),
            ))
        });
        assert!(!wrong_message);

        let wrong_variant = run_refusal_arm("wrong", &|_| {
            Err(lattice_inference_core::InferenceError::Inference(
                "reasoning_budget is not yet supported on this generation path".to_string(),
            ))
        });
        assert!(!wrong_variant);

        let does_not_refuse = run_refusal_arm("wrong", &|_| {
            Ok(lattice_arch::generation::GenerateOutput {
                text: String::new(),
                token_ids: Vec::new(),
                prompt_tokens: 0,
                generated_tokens: 0,
                stopped: false,
                stop_reason: None,
                token_logprobs: Vec::new(),
            })
        });
        assert!(!does_not_refuse);
    }
}
