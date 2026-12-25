//! Streaming-profile decode measurement consumer.
//!
//! Drives `MetalQwen35State::generate_streaming_with_cancel` end to end, the
//! entry the serving loops and `generate_streaming` share, and reports load,
//! first-text and decode time separately. It calls only public API, so the
//! same source builds and measures identically on both sides of a change to
//! the streaming decode loop.
//!
//! Arms, each with one untimed warmup and `BENCH_RUNS` measured repetitions:
//!   sampler=greedy   temperature 0, top_k 1
//!   sampler=sampled  temperature 0.8, top_k 40, top_p 1.0, fixed seed
//! each at prompt=short (one sentence) and prompt=long (padded to
//! `BENCH_LONG_PROMPT_TOKENS`). Both samplers are eligible for the compact
//! candidate readback, so `LATTICE_COMPACT_TOPK=1` versus unset selects the
//! compact or the dense arm of every run.
//!
//! Pass `--model-dir PATH [--tokenizer-dir PATH]` to pin the model and
//! tokenizer. With paths, the directory environment variables are ignored.
//! With `serving-support`, `--stage-bf16` uploads safetensors layer by layer.
//! STAGED reports tensors held in each CPU format during upload. At least one
//! matrix must stay BF16. This flag does not select Metal quantization.
//!
//! Env:
//!   LATTICE_MODEL_DIR         model dir, Q4 or safetensors
//!                             (default ~/.lattice/models/qwen3.5-0.8b)
//!   LATTICE_TOKENIZER_DIR     tokenizer dir (default: LATTICE_MODEL_DIR)
//!   BENCH_N                   completion tokens requested per run (default 128)
//!   BENCH_RUNS                measured repetitions per arm (default 5)
//!   BENCH_LONG_PROMPT_TOKENS  long-prompt length in tokens (default 1024)
//!   BENCH_WARM_UP             1 calls `warm_up` after loading, inside `load_ms`
//!   BENCH_EXPECT_COMPACT      when set to 1 or 0, requires
//!                             LATTICE_METAL_PATH_PROOF=1 and refuses any run
//!                             whose decode readbacks contradict it
//!
//! Output, one line per measured run:
//!   RESULT profile=streaming sampler=<s> prompt=<p> prompt_tokens=<n> n_req=<n>
//!     completion=<n> ttft_ms=<f> decode_ms=<f> total_ms=<f> readback=<...>
//! plus `INPUT` paths, `LOAD load_ms=<f>` and `FIRST ttft_ms=<f>`, the untimed first
//! request of the process. `ttft_ms` includes prefill up to the first
//! nonempty text delta. Both it and the remaining `decode_ms` are `none` if
//! nothing was delivered. STREAM records give the SHA-256 of little-endian
//! u32 token IDs and UTF-8 output. Use (completion - 1) / decode seconds only
//! with `first_is_token1=true`. A character may span several tokens.
//!
//! Takes the machine-wide GPU lock itself, so it cannot run under
//! `scripts/bench-command.sh` without `--gpu-handoff`; hold the bench window and
//! let this binary acquire the GPU lock, as for the other self-locking targets.
#![allow(clippy::field_reassign_with_default)]

fn main() {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        eprintln!("bench_decode_streaming requires macOS + the metal-gpu feature.");
        std::process::exit(1);
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        if let Err(e) = run() {
            eprintln!("bench_decode_streaming failed: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn env_usize(name: &str, default: usize) -> Result<usize, String> {
    match std::env::var(name) {
        Ok(raw) => raw
            .trim()
            .parse()
            .map_err(|_| format!("{name}={raw:?} is not a non-negative integer")),
        Err(_) => Ok(default),
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use lattice_arch::generation::GenerateConfig;
    use lattice_arch::qwen35_config::Qwen35Config;
    use lattice_model_qwen35::forward::metal_qwen35::MetalQwen35State;
    use lattice_model_qwen35::model::qwen35::Qwen35Model;
    use lattice_tokenizer::{BpeTokenizer, Tokenizer};
    use lattice_weights::model_format::{ModelFormat, detect_format};
    use sha2::{Digest, Sha256};
    use std::path::PathBuf;
    use std::time::Instant;

    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();

    let mut model = None;
    let mut tokenizer = None;
    let mut stage_bf16 = false;
    let mut args = std::env::args_os().skip(1);
    while let Some(flag) = args.next() {
        if flag == "--stage-bf16" {
            if !cfg!(feature = "serving-support") {
                return Err("--stage-bf16 requires serving-support".into());
            }
            if stage_bf16 {
                return Err("duplicate --stage-bf16".into());
            }
            stage_bf16 = true;
            continue;
        }
        let path = args
            .next()
            .filter(|s| !s.is_empty() && !s.as_encoded_bytes().starts_with(b"--"))
            .ok_or("missing path")?;
        if flag == "--model-dir" && model.is_none() {
            model = Some(PathBuf::from(path));
        } else if flag == "--tokenizer-dir" && tokenizer.is_none() {
            tokenizer = Some(PathBuf::from(path));
        } else {
            return Err("expected --model-dir PATH [--tokenizer-dir PATH]".into());
        }
    }
    let model = match model {
        Some(path) => path,
        None if tokenizer.is_some() => return Err("--tokenizer-dir needs --model-dir".into()),
        None => {
            tokenizer = std::env::var_os("LATTICE_TOKENIZER_DIR").map(PathBuf::from);
            match std::env::var_os("LATTICE_MODEL_DIR") {
                Some(path) => PathBuf::from(path),
                None => std::env::home_dir()
                    .ok_or("missing home directory")?
                    .join(".lattice/models/qwen3.5-0.8b"),
            }
        }
    };
    let dir = model.as_path();
    let model_dir_str = dir.display();
    let tokenizer_path = tokenizer.as_deref().unwrap_or(dir).join("tokenizer.json");

    let n = env_usize("BENCH_N", 128)?;
    let runs = env_usize("BENCH_RUNS", 5)?;
    let long_prompt_tokens = env_usize("BENCH_LONG_PROMPT_TOKENS", 1024)?;
    let expect_compact = match std::env::var("BENCH_EXPECT_COMPACT").as_deref() {
        Err(_) => None,
        Ok("1") => Some(true),
        Ok("0") => Some(false),
        Ok(other) => return Err(format!("BENCH_EXPECT_COMPACT={other:?} must be 1 or 0").into()),
    };
    let path_proof = matches!(
        std::env::var("LATTICE_METAL_PATH_PROOF").as_deref(),
        Ok("1") | Ok("true")
    );
    if expect_compact.is_some() && !path_proof {
        return Err(
            "BENCH_EXPECT_COMPACT needs LATTICE_METAL_PATH_PROOF=1, or the readback counters \
             it checks stay zero"
                .into(),
        );
    }

    let format = detect_format(dir);
    if stage_bf16 && !matches!(format, ModelFormat::Safetensors) {
        return Err("--stage-bf16 requires safetensors".into());
    }
    #[cfg(feature = "serving-support")]
    let mut staged_counts = None;
    eprintln!("[bench] loading {model_dir_str} ({format:?})");
    println!("INPUT model={dir:?} tokenizer={tokenizer_path:?}");
    let load_start = Instant::now();
    let mut metal = match format {
        ModelFormat::Q4 => {
            let cfg = Qwen35Config::from_model_dir(dir)?;
            MetalQwen35State::from_q4_dir(dir, &tokenizer_path, &cfg, 4096)
                .map_err(|e| format!("Metal Q4 init: {e}"))?
        }
        #[cfg(feature = "serving-support")]
        ModelFormat::Safetensors if stage_bf16 => {
            use lattice_model_qwen35::model::qwen35::CpuWeightStore;

            let mut checkpoint = Qwen35Model::stage_for_metal(dir, Some(CpuWeightStore::Bf16))?;
            let state = MetalQwen35State::from_staged_model(&mut checkpoint, 4096)
                .map_err(|e| format!("staged Metal init: {e}"))?;
            let report = checkpoint.weight_load_report();
            staged_counts = Some((
                report.held_as(CpuWeightStore::Bf16),
                report.held_as(CpuWeightStore::F32),
            ));
            state
        }
        ModelFormat::Safetensors => {
            let model = Qwen35Model::from_safetensors(dir)?;
            let cfg = model.config().clone();
            MetalQwen35State::new(model.weights(), &cfg, 4096)
                .map_err(|e| format!("Metal init: {e}"))?
        }
        _ => {
            return Err(format!("{model_dir_str} holds neither safetensors nor Q4 files").into());
        }
    };
    if std::env::var("BENCH_WARM_UP").is_ok_and(|value| value == "1") {
        metal.warm_up()?;
    }
    let tokenizer = BpeTokenizer::from_tokenizer_json(&tokenizer_path)?;
    println!(
        "LOAD load_ms={:.3}",
        load_start.elapsed().as_secs_f64() * 1000.0
    );
    #[cfg(feature = "serving-support")]
    if let Some((bf16, f32)) = staged_counts {
        println!("STAGED bf16_held={bf16} f32_held={f32}");
        if bf16 == 0 {
            return Err("--stage-bf16 kept no BF16 matrices".into());
        }
    }

    let base = "The quick brown fox jumps over the lazy dog. \
                Once upon a time in a land far away, there lived a wise old owl \
                who knew many secrets. Every morning the sun rose over the \
                mountains and cast long shadows across the quiet valley. ";
    if long_prompt_tokens > tokenizer.max_seq_len() {
        return Err("BENCH_LONG_PROMPT_TOKENS exceeds the tokenizer limit".into());
    }
    let mut long_prompt = String::new();
    while tokenizer.tokenize(&long_prompt).real_length < long_prompt_tokens {
        long_prompt.push_str(base);
    }
    let prompts = [("short", base.to_string()), ("long", long_prompt)];

    let mut greedy = GenerateConfig::default();
    greedy.max_new_tokens = n;
    greedy.temperature = 0.0;
    greedy.top_k = 1;
    greedy.top_p = 1.0;
    greedy.min_p = 0.0;
    greedy.repetition_penalty = 1.0;
    greedy.seed = Some(42);
    greedy.stop_token_ids = vec![];
    greedy.enable_thinking = false;
    greedy.enable_mtp = Some(false);
    greedy.grammar = None;
    greedy.stop_strings = vec![];
    greedy.reasoning_budget = None;
    greedy.logprobs = None;
    let mut sampled = greedy.clone();
    sampled.temperature = 0.8;
    sampled.top_k = 40;
    sampled.top_p = 1.0;
    sampled.seed = Some(0x5EED);
    let samplers = [("greedy", greedy), ("sampled", sampled)];

    for (sampler_name, gen_cfg) in &samplers {
        for (prompt_name, prompt) in &prompts {
            for run in 0..=runs {
                metal.reset_path_proof_counters();
                let start = Instant::now();
                let mut first = None;
                let output = metal.generate_streaming_with_cancel(
                    prompt,
                    &tokenizer,
                    gen_cfg,
                    |text, id| {
                        if first.is_none() && !text.is_empty() {
                            first = Some((start.elapsed().as_secs_f64() * 1000.0, id));
                        }
                        true
                    },
                    || false,
                )?;
                let total_ms = start.elapsed().as_secs_f64() * 1000.0;
                if run == 0 {
                    if let ("greedy", "short", Some((ms, _))) = (*sampler_name, *prompt_name, first)
                    {
                        println!("FIRST ttft_ms={ms:.3}");
                    }
                    continue;
                }
                let readback = metal.logit_readback_path_proof_snapshot();
                if let Some(want_compact) = expect_compact {
                    let compact =
                        readback.decode_compact_candidate > 0 && readback.decode_full_vocab == 0;
                    let dense =
                        readback.decode_full_vocab > 0 && readback.decode_compact_candidate == 0;
                    if (want_compact && !compact) || (!want_compact && !dense) {
                        return Err(format!(
                            "sampler={sampler_name} prompt={prompt_name}: decode readbacks \
                             {readback:?} contradict BENCH_EXPECT_COMPACT={}",
                            u8::from(want_compact)
                        )
                        .into());
                    }
                }
                let (ttft_ms, decode_ms) = match first {
                    Some((ms, _)) => (format!("{ms:.3}"), format!("{:.3}", total_ms - ms)),
                    None => ("none".into(), "none".into()),
                };
                let readback_field = if path_proof {
                    format!(
                        "decode_full_vocab:{},decode_compact_candidate:{}",
                        readback.decode_full_vocab, readback.decode_compact_candidate
                    )
                } else {
                    "off".to_string()
                };
                println!(
                    "RESULT profile=streaming sampler={sampler_name} prompt={prompt_name} \
                     prompt_tokens={} n_req={n} completion={} ttft_ms={ttft_ms} \
                     decode_ms={decode_ms} total_ms={total_ms:.3} readback={readback_field}",
                    output.prompt_tokens, output.generated_tokens,
                );
                let first_is_token1 = first.is_some_and(|(_, id)| {
                    output.token_ids.first() == Some(&id)
                        && tokenizer
                            .token_bytes_for_id(id)
                            .is_some_and(|b| !b.is_empty() && std::str::from_utf8(&b).is_ok())
                });
                let mut ids = Sha256::new();
                for id in &output.token_ids {
                    ids.update(id.to_le_bytes());
                }
                println!(
                    "STREAM run={run} sampler={sampler_name} prompt={prompt_name} format={format:?} \
                     first_is_token1={first_is_token1} ids={} token_ids_sha256={:x} text_sha256={:x}",
                    output.token_ids.len(),
                    ids.finalize(),
                    Sha256::digest(output.text.as_bytes()),
                );
            }
        }
    }
    Ok(())
}
