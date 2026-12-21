//! Apples-to-apple decode benchmark (A/B slope method).
//!
//! Runs the REAL Metal e2e path (`MetalQwen35State::chat_completion`, identical
//! to `chat_metal`) at two token counts for a fixed prompt and prints total
//! wall time for each. The harness computes the prefill-canceling slope
//!   decode_tok_per_s = (N2 - N1) / (T(N2) - T(N1))
//! which is methodology-identical to how MLX and Ollama are measured, so the
//! comparison is fair (prefill, model load, and fixed per-call overhead cancel).
//!
//! Env:
//!   LATTICE_MODEL_DIR   model dir (default ~/.lattice/models/qwen3.5-0.8b)
//!   BENCH_N             generated tokens for this run (required)
//!   BENCH_RUNS          repetitions (default 5), median reported by harness
//!   BENCH_PROMPT_TOKENS minimum user-text length (default one paragraph)
//! The templated prompt plus BENCH_N must fit the 4,096-token cache.
//!
//! Output (one line per run, stderr-free for easy parsing):
//!   RESULT n_req=<N> completion=<actual> total_ms=<f>
//!
//! `[bench] prompt_tokens=` on stderr counts the user text before the chat template.
//! `[bench] engine_prompt_tokens=` on stderr, one line per run and printed after the
//! timer stops, is the engine's own count of the templated prompt.
#![allow(clippy::field_reassign_with_default)]

fn main() {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        eprintln!("Requires macOS + metal-gpu feature.");
        std::process::exit(1);
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        if let Err(e) = run() {
            eprintln!("bench_decode_ab failed: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
const CACHE_LEN: usize = 4096;

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
fn user_prompt(
    base: &str,
    target: usize,
    n: usize,
    tokenize: impl Fn(&str) -> lattice_tokenizer::TokenizedInput,
) -> Result<(String, usize), String> {
    let budget = CACHE_LEN
        .checked_sub(n)
        .filter(|&b| n > 0 && b > 0 && target <= b)
        .ok_or_else(|| {
            format!("BENCH_PROMPT_TOKENS={target} and BENCH_N={n} must fit {CACHE_LEN} tokens")
        })?;
    let mut prompt = String::new();
    let mut previous = 0;
    for _ in 0..target.max(1) {
        prompt.push_str(base);
        let input = tokenize(&prompt);
        let len = input.pre_truncation_len;
        if len <= previous {
            return Err(format!("prompt padding stalled at {len} tokens"));
        }
        if len > budget || len != input.real_length {
            return Err(format!(
                "padded user prompt has {len} tokens (kept {}), budget {budget}",
                input.real_length
            ));
        }
        if len >= target {
            return Ok((prompt, len));
        }
        previous = len;
    }
    Err(format!("could not build {target} prompt tokens"))
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use lattice_arch::generation::GenerateConfig;
    use lattice_arch::qwen35_config::Qwen35Config;
    use lattice_model_qwen35::forward::metal_qwen35::{ChatMessage, MetalQwen35State};
    use lattice_model_qwen35::model::qwen35::Qwen35Model;
    use lattice_tokenizer::{BpeTokenizer, Tokenizer};
    use lattice_weights::model_format::{ModelFormat, detect_format};

    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();

    let home = std::env::var("HOME")?;
    let model_dir_str = std::env::var("LATTICE_MODEL_DIR")
        .unwrap_or_else(|_| format!("{home}/.lattice/models/qwen3.5-0.8b"));
    let dir = std::path::Path::new(&model_dir_str);

    let n: usize = std::env::var("BENCH_N")
        .map_err(|_| "BENCH_N required")?
        .parse()?;
    let target = std::env::var("BENCH_PROMPT_TOKENS")
        .as_deref()
        .unwrap_or("0")
        .parse()
        .map_err(|_| "BENCH_PROMPT_TOKENS must be a non-negative integer")?;
    let runs: usize = std::env::var("BENCH_RUNS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);

    // Detect Q4 dir via the canonical detector — same dispatch as chat_metal.
    // Unknown falls through to the safetensors branch below, matching this
    // binary's pre-existing two-way (Q4 / not-Q4) dispatch, with one
    // corrected exception: the old inline heuristic here only checked
    // model.safetensors, never model.safetensors.index.json, so a directory
    // with an index file *and* stray .q4 files used to route to the Q4
    // loader; the canonical index-aware detector now routes it to
    // safetensors instead (the precedence this binary inherits going
    // forward).
    let is_q4 = matches!(detect_format(dir), ModelFormat::Q4);

    let tokenizer_dir_str =
        std::env::var("LATTICE_TOKENIZER_DIR").unwrap_or_else(|_| model_dir_str.clone());
    let tokenizer_dir = std::path::Path::new(&tokenizer_dir_str);

    eprintln!(
        "[bench] loading {model_dir_str} ({})",
        if is_q4 { "Q4" } else { "safetensors" }
    );

    let tokenizer_path = tokenizer_dir.join("tokenizer.json");
    let tokenizer = BpeTokenizer::from_tokenizer_json(&tokenizer_path)?;
    let base = "The quick brown fox jumps over the lazy dog. \
                Once upon a time in a land far away, there lived a wise old owl \
                who knew many secrets. Every morning the sun rose over the \
                mountains and cast long shadows across the quiet valley. ";
    let (prompt, prompt_tokens) = user_prompt(base, target, n, |s| tokenizer.tokenize(s))?;
    eprintln!("[bench] prompt_tokens={prompt_tokens}");
    let history = [ChatMessage::user(prompt)];

    let mut metal: MetalQwen35State;
    if is_q4 {
        let cfg =
            Qwen35Config::from_model_dir(dir).map_err(|e| format!("config.json load: {e}"))?;
        metal = MetalQwen35State::from_q4_dir(dir, &tokenizer_path, &cfg, CACHE_LEN)
            .map_err(|e| format!("Metal Q4 init: {e}"))?;
    } else {
        let model = Qwen35Model::from_safetensors(dir).expect("load model");
        let cfg = model.config().clone();
        metal = MetalQwen35State::new(model.weights(), &cfg, CACHE_LEN).expect("init metal");
    }

    // Greedy, deterministic, no thinking — closest to raw continuation that
    // MLX/Ollama generate. Decode cost per token is what we measure; the
    // slope cancels prompt-format / prefill differences vs the other engines.
    let mut gen_cfg = GenerateConfig::default();
    gen_cfg.max_new_tokens = n;
    gen_cfg.temperature = 0.0;
    gen_cfg.top_k = 1;
    gen_cfg.top_p = 1.0;
    gen_cfg.repetition_penalty = 1.0;
    gen_cfg.seed = Some(42);
    gen_cfg.stop_token_ids = vec![];
    gen_cfg.enable_thinking = false;
    gen_cfg.enable_mtp = None;
    gen_cfg.grammar = None;
    gen_cfg.stop_strings = vec![];
    gen_cfg.reasoning_budget = None;
    gen_cfg.logprobs = None;

    // The engine admits the complete template (including marker ids) before prefill.
    metal.reset_state();
    let warmup_len = metal
        .chat_completion(&history, &tokenizer, &gen_cfg)?
        .prompt_tokens;

    for _ in 0..runs {
        metal.reset_state();
        let t = std::time::Instant::now();
        let result = metal.chat_completion(&history, &tokenizer, &gen_cfg)?;
        let total_ms = t.elapsed().as_secs_f64() * 1000.0;
        if result.prompt_tokens != warmup_len {
            return Err("templated prompt length changed after warmup".into());
        }
        println!(
            "RESULT n_req={} completion={} total_ms={:.3}",
            n, result.completion_tokens, total_ms
        );
        eprintln!("[bench] engine_prompt_tokens={}", result.prompt_tokens);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CACHE_LEN, user_prompt};
    use lattice_tokenizer::{BpeTokenizer, Tokenizer};

    #[test]
    fn padding_keeps_whole_paragraphs_and_reserves_completion() {
        let bpe = BpeTokenizer::from_vocab_and_merges([("a".into(), 0)].into(), vec![]).unwrap();
        let build = |target, n| user_prompt("aa", target, n, |s| bpe.tokenize(s));
        assert_eq!(build(0, 1).unwrap(), ("aa".to_owned(), 2));
        assert_eq!(build(5, CACHE_LEN - 6).unwrap(), ("aaaaaa".to_owned(), 6));
        assert!(build(5, CACHE_LEN - 5).is_err());
        assert!(build(1, 0).is_err());
        for (target, n) in [(4097, 1), (32768, 1), (1, usize::MAX)] {
            assert!(
                user_prompt("a", target, n, |_| panic!(
                    "impossible budget reached tokenizer"
                ))
                .is_err()
            );
        }
        let clipped = bpe.with_max_seq_len(3);
        assert!(user_prompt("aa", 4, 1, |s| clipped.tokenize(s)).is_err());
        assert!(user_prompt("", 1, 1, |s| bpe.tokenize(s)).is_err());
    }
}
