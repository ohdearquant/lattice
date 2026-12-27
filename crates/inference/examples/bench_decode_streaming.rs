//! Streaming-profile decode measurement consumer.
//!
//! Drives `MetalQwen35State::generate_streaming_with_cancel` end to end, the
//! entry the serving loops and `generate_streaming` share, and reports load,
//! first-token and decode time separately. It calls only public API, so the
//! same source builds and measures identically on both sides of a change to
//! the streaming decode loop.
//!
//! Arms, each with one untimed warmup and `BENCH_RUNS` measured repetitions:
//!   sampler=greedy   temperature 0, top_k 1
//!   sampler=sampled  temperature 0.8, top_k 40, top_p 1.0, fixed seed
//! each at prompt=short (one sentence) and prompt=long (padded to
//! `BENCH_LONG_PROMPT_TOKENS`). Both samplers are eligible for the compact
//! candidate readback, so `LATTICE_COMPACT_TOPK=1` versus unset selects the
//! compact or the dense arm of every run. The model's end-of-sequence id is
//! disabled, so every run decodes `BENCH_N` tokens whatever the prompt.
//!
//! Env:
//!   LATTICE_MODEL_DIR         model dir, Q4 or safetensors
//!                             (default ~/.lattice/models/qwen3.5-0.8b)
//!   LATTICE_TOKENIZER_DIR     tokenizer dir (default: LATTICE_MODEL_DIR)
//!   BENCH_N                   completion tokens requested per run (default 128)
//!   BENCH_RUNS                measured repetitions per arm (default 5)
//!   BENCH_LONG_PROMPT_TOKENS  long-prompt length in tokens (default 1024)
//!   BENCH_MAX_CACHE           KV cache capacity in tokens (default 4096); must
//!                             hold each whole-paragraph prompt plus BENCH_N.
//!                             A truncated prompt or early stop fails the run.
//!   BENCH_EXPECT_COMPACT      when set to 1 or 0, requires
//!                             LATTICE_METAL_PATH_PROOF=1 and refuses any run
//!                             whose decode readbacks contradict it
//!
//! Output, one line per measured run:
//!   RESULT profile=streaming sampler=<s> prompt=<p> prompt_tokens=<n> n_req=<n>
//!     completion=<n> ttft_ms=<f> decode_ms=<f> total_ms=<f> readback=<...>
//! plus one `LOAD load_ms=<f>` line. `ttft_ms` is the time to the first
//! `on_token` callback, which includes prefill; `decode_ms` is the remainder.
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

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
fn prompt_budget(target: usize, n: usize, max_cache: usize) -> Result<usize, String> {
    max_cache
        .checked_sub(n)
        .filter(|&b| target > 0 && n > 0 && target <= b)
        .ok_or_else(|| {
            format!(
                "need positive BENCH_LONG_PROMPT_TOKENS={target} and BENCH_N={n} \
             fitting BENCH_MAX_CACHE={max_cache}"
            )
        })
}

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
fn prepare_prompts(
    tokenizer: lattice_tokenizer::BpeTokenizer,
    base: &str,
    target: usize,
    n: usize,
    max_cache: usize,
) -> Result<(lattice_tokenizer::BpeTokenizer, String), String> {
    use lattice_tokenizer::Tokenizer;

    let budget = prompt_budget(target, n, max_cache)?;
    if base.is_empty() {
        return Err("empty prompt filler".into());
    }
    let tokenizer = if tokenizer.max_seq_len() == max_cache {
        tokenizer
    } else {
        tokenizer.with_max_seq_len(max_cache)
    };

    // Find the first whole paragraph count that fits the request without
    // tokenizing every growing prefix. BPE can merge across a boundary.
    let count = |s: &str| tokenizer.tokenize(s).pre_truncation_len;
    let mut long = base.to_owned();
    let mut previous = 0;
    let mut hi = 1usize;
    let mut lo = 0;
    loop {
        let len = count(&long);
        if len <= previous || (len < target && hi >= target) {
            return Err(format!("prompt padding stalled at {len} tokens"));
        }
        if len >= target {
            break;
        }
        previous = len;
        lo = hi;
        hi = hi.saturating_mul(2).min(target);
        long.extend_from_within(..(hi - lo) * base.len());
    }
    while hi - lo > 1 {
        let mid = lo.midpoint(hi);
        if count(&long[..mid * base.len()]) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    long.truncate(hi * base.len());
    for prompt in [base, &long] {
        let input = tokenizer.tokenize(prompt);
        let len = input.pre_truncation_len;
        if input.real_length != len || len > budget {
            return Err(format!(
                "padded prompt has {len} tokens (kept {}), with BENCH_N={n} and BENCH_MAX_CACHE={max_cache}",
                input.real_length
            ));
        }
    }
    Ok((tokenizer, long))
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use lattice_arch::generation::GenerateConfig;
    use lattice_arch::qwen35_config::Qwen35Config;
    use lattice_model_qwen35::forward::metal_qwen35::MetalQwen35State;
    use lattice_model_qwen35::model::qwen35::Qwen35Model;
    use lattice_tokenizer::{BpeTokenizer, Tokenizer};
    use lattice_weights::model_format::{ModelFormat, detect_format};
    use std::time::Instant;

    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();

    let home = std::env::var("HOME")?;
    let model_dir_str = std::env::var("LATTICE_MODEL_DIR")
        .unwrap_or_else(|_| format!("{home}/.lattice/models/qwen3.5-0.8b"));
    let dir = std::path::Path::new(&model_dir_str);
    let tokenizer_dir_str =
        std::env::var("LATTICE_TOKENIZER_DIR").unwrap_or_else(|_| model_dir_str.clone());
    let tokenizer_path = std::path::Path::new(&tokenizer_dir_str).join("tokenizer.json");

    let n = env_usize("BENCH_N", 128)?;
    let runs = env_usize("BENCH_RUNS", 5)?;
    let long_prompt_tokens = env_usize("BENCH_LONG_PROMPT_TOKENS", 1024)?;
    let max_cache = env_usize("BENCH_MAX_CACHE", 4096)?;
    prompt_budget(long_prompt_tokens, n, max_cache)?;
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
    eprintln!("[bench] loading {model_dir_str} ({format:?})");
    let load_start = Instant::now();
    let mut metal = match format {
        ModelFormat::Q4 => {
            let mut cfg = Qwen35Config::from_model_dir(dir)?;
            cfg.eos_token_id = u32::MAX;
            MetalQwen35State::from_q4_dir(dir, &tokenizer_path, &cfg, max_cache)
                .map_err(|e| format!("Metal Q4 init: {e}"))?
        }
        ModelFormat::Safetensors => {
            let model = Qwen35Model::from_safetensors(dir)?;
            let mut cfg = model.config().clone();
            cfg.eos_token_id = u32::MAX;
            MetalQwen35State::new(model.weights(), &cfg, max_cache)
                .map_err(|e| format!("Metal init: {e}"))?
        }
        _ => {
            return Err(format!("{model_dir_str} holds neither safetensors nor Q4 files").into());
        }
    };
    let tokenizer = BpeTokenizer::from_tokenizer_json(&tokenizer_path)?;
    println!(
        "LOAD load_ms={:.3}",
        load_start.elapsed().as_secs_f64() * 1000.0
    );

    let base = "The quick brown fox jumps over the lazy dog. \
                Once upon a time in a land far away, there lived a wise old owl \
                who knew many secrets. Every morning the sun rose over the \
                mountains and cast long shadows across the quiet valley. ";
    let (tokenizer, long_prompt) =
        prepare_prompts(tokenizer, base, long_prompt_tokens, n, max_cache)?;
    let prompts = [("short", base), ("long", long_prompt.as_str())];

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
        for (prompt_name, prompt) in prompts {
            let prompt_tokens = tokenizer.tokenize(prompt).real_length;
            for run in 0..=runs {
                metal.reset_path_proof_counters();
                let start = Instant::now();
                let mut first_token: Option<f64> = None;
                let output = metal.generate_streaming_with_cancel(
                    prompt,
                    &tokenizer,
                    gen_cfg,
                    |_, _| {
                        if first_token.is_none() {
                            first_token = Some(start.elapsed().as_secs_f64() * 1000.0);
                        }
                        true
                    },
                    || false,
                )?;
                let total_ms = start.elapsed().as_secs_f64() * 1000.0;
                if output.prompt_tokens != prompt_tokens || output.generated_tokens != n {
                    return Err(format!(
                        "sampler={sampler_name} prompt={prompt_name} run={run}: expected {prompt_tokens}+{n} tokens, got {}+{}",
                        output.prompt_tokens, output.generated_tokens
                    ).into());
                }
                let readback = metal.logit_readback_path_proof_snapshot();
                if let Some(want_compact) = expect_compact {
                    let steps = (n - 1) as u64;
                    let actual = (
                        readback.decode_full_vocab,
                        readback.decode_compact_candidate,
                    );
                    let expected = if want_compact { (0, steps) } else { (steps, 0) };
                    if steps == 0 || actual != expected {
                        return Err(format!(
                            "sampler={sampler_name} prompt={prompt_name}: decode readbacks \
                             {readback:?} contradict BENCH_EXPECT_COMPACT={}",
                            u8::from(want_compact)
                        )
                        .into());
                    }
                }
                if run == 0 {
                    continue;
                }
                let ttft_ms = first_token.unwrap_or(total_ms);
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
                     prompt_tokens={prompt_tokens} n_req={n} completion={} ttft_ms={ttft_ms:.3} \
                     decode_ms={:.3} total_ms={total_ms:.3} readback={readback_field}",
                    output.generated_tokens,
                    total_ms - ttft_ms,
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::prepare_prompts;
    use lattice_tokenizer::{BpeTokenizer, Tokenizer};

    fn tokenizer() -> BpeTokenizer {
        BpeTokenizer::from_vocab_and_merges([("a".into(), 0)].into(), vec![]).unwrap()
    }

    #[test]
    fn generation_sees_the_full_long_prompt() {
        let bpe = tokenizer();
        for target in [4097, 32768] {
            let (sized, text) =
                prepare_prompts(bpe.clone(), "a", target, 128, target + 256).unwrap();
            assert_eq!(sized.max_seq_len(), target + 256);
            let input = sized.tokenize(&text);
            assert_eq!(
                (input.pre_truncation_len, input.real_length),
                (target, target)
            );
        }
    }

    #[test]
    fn whole_paragraphs_must_leave_room_for_decode() {
        let bpe = tokenizer();
        let (_, text) = prepare_prompts(bpe.clone(), "aa", 5, 2, 8).unwrap();
        assert_eq!(text, "aaaaaa");
        assert!(prepare_prompts(bpe.clone(), "aa", 5, 2, 7).is_err());
        assert!(prepare_prompts(bpe.clone(), "aa", 5, 1, 5).is_err());
        assert!(prepare_prompts(bpe.clone(), "a", usize::MAX, 1, usize::MAX).is_err());
        assert!(prepare_prompts(bpe, "aaaa", 5, 1, 6).is_err());
    }

    #[test]
    fn stalled_padding_fails_even_with_spare_cache() {
        let bpe = BpeTokenizer::from_vocab_and_merges(
            [("a".into(), 0), ("aa".into(), 1)].into(),
            vec![("a".into(), "a".into())],
        )
        .unwrap();
        assert!(prepare_prompts(bpe, "a", 3, 1, 8).is_err());
    }
}
