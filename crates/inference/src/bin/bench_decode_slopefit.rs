//! ADR-064 Phase-0: decode slope/intercept fit harness.
//!
//! Sweeps a context grid, runs greedy decode at each point, and emits
//! per-(ctx, tokens, ms) lines that the post-processor fits with a
//! robust linear model (Theil-Sen + bootstrap CI).
//!
//! # Determinism
//!
//! `MetalQwen35State::generate()` (not `chat_completion`) is called with a raw
//! continuation prompt — no chat template — so the model is never in a completed
//! conversation state and won't emit `<|im_end|>` naturally.  We additionally
//! set `stop_token_ids: vec![]` and accept that `eos_token_id` (248044) remains
//! a stop condition built into `generate()`.  In practice, at all grid points
//! {64, 256, 512} the greedy continuation of a padded filler text reaches
//! `max_new_tokens` before EOS (verified in smoke run).  If EOS fires early at
//! a specific context, the actual token count is reported and the post-processor
//! uses it, so measurements remain comparable on a per-token basis.
//!
//! Forcing decode past EOS would require modifying the forward hot path, which
//! is forbidden by issue #168 hard constraints.  Honest-nil applies: CI will be
//! wider where EOS fires, and the fit notes the actual token counts.
//!
//! # Dispatch / command-buffer counters
//!
//! The engine does not expose dispatch or command-buffer counts through the
//! public `MetalQwen35State` API.  Those fields are emitted as `null` in the
//! final JSON per ADR-064 §Honest-nil policy.
//!
//! # Env vars
//!
//!   LATTICE_MODEL_DIR     model dir  (default ~/.lattice/models/qwen3.5-0.8b)
//!   LATTICE_TOKENIZER_DIR tokenizer  (default LATTICE_MODEL_DIR)
//!   BENCH_SLOPEFIT_CONTEXTS space-separated ctx values (default "64 256 512")
//!   BENCH_SLOPEFIT_WARMUP   warmup tokens per point    (default 32)
//!   BENCH_SLOPEFIT_MEASURE  measured tokens per point  (default 256)
//!   BENCH_SLOPEFIT_REPEATS  in-process repeats         (default 7)
//!   BENCH_SLOPEFIT_FULL     set to "1" to add `[1024,2048,4096,8192,16384]` to grid
//!
//!   Each knob also accepts its name without the `BENCH_` prefix, which is read
//!   only when the prefixed name is unset.
//!
//! # Output (stdout)
//!
//!   Two tagged lines per measured repeat: the full run, then the one-token run
//!   timed beside it in the same repeat (`order` says which of the two ran first):
//!     SLOPEFIT `ctx=<N> tokens=<actual> warmup_ms=0.0 measure_ms=<f> rep=<i>`
//!     SLOPEFIT_PREFILL1 `ctx=<N> tokens=<actual> measure_ms=<f> rep=<i> order=<before|after>`
//!
//!   Plus `SLOPEFIT_META` lines carrying data the post-processor needs for its
//!   ADR-064 TBV self-checks (KV-cache-cap corruption, token-count sanity):
//!     `SLOPEFIT_META kv_cache_len=<N> warmup=<N> measure=<N> repeats=<N>` (once)
//!     `SLOPEFIT_META ctx=<N> actual_prompt_tokens=<N>` (once per context)
//!
//!   The post-processor (`scripts/bench_decode_slopefit.py`) reads these lines
//!   and produces the final JSON.
#![allow(clippy::field_reassign_with_default)]

fn main() {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        eprintln!("bench_decode_slopefit requires macOS + --features metal-gpu.");
        std::process::exit(1);
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        if let Err(e) = run() {
            eprintln!("bench_decode_slopefit failed: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
struct PromptGrid {
    tokenizer: lattice_tokenizer::BpeTokenizer,
    cache_len: usize,
    longest: String,
    ends: Vec<usize>,
}

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
fn plan_prompts(
    tokenizer: lattice_tokenizer::BpeTokenizer,
    base: &str,
    grid: &[usize],
    horizon: usize,
) -> Result<PromptGrid, String> {
    use lattice_tokenizer::Tokenizer;

    let &max_ctx = grid.last().ok_or("empty context grid")?;
    let cache_for = |len: usize| {
        len.checked_add(horizon)
            .and_then(|n| n.checked_add(16))
            .ok_or("context plus decode horizon and margin overflow")
    };
    cache_for(max_ctx)?;
    if base.is_empty() || grid[0] == 0 || !grid.is_sorted() {
        return Err("expected nonempty filler and increasing positive contexts".into());
    }

    // The sorted grid reuses prefixes of one prompt. Probe uncapped lengths:
    // the generation tokenizer cannot be sized until the final paragraph is known.
    let count = |s: &str| tokenizer.tokenize(s).pre_truncation_len;
    let mut longest = base.to_owned();
    let mut len = count(&longest);
    let mut ends = Vec::with_capacity(grid.len());
    // A prefix below one target stays below every later one.
    let mut lo = 0usize;
    for &ctx in grid {
        while len < ctx {
            let previous = len;
            lo = longest.len() / base.len();
            if lo >= ctx {
                return Err(format!("cannot reach context {ctx} after {lo} paragraphs"));
            }
            longest.extend_from_within(..);
            len = count(&longest);
            if len <= previous {
                return Err(format!("prompt padding stalled at {len} tokens"));
            }
        }
        let mut hi = longest.len() / base.len();
        while hi - lo > 1 {
            let mid = lo.midpoint(hi);
            if count(&longest[..mid * base.len()]) < ctx {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        ends.push(hi * base.len());
    }
    longest.truncate(*ends.last().ok_or("empty context grid")?);
    let cache_len = cache_for(count(&longest))?;
    let tokenizer = if tokenizer.max_seq_len() < cache_len {
        tokenizer.with_max_seq_len(cache_len)
    } else {
        tokenizer
    };
    Ok(PromptGrid {
        tokenizer,
        cache_len,
        longest,
        ends,
    })
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use lattice_arch::generation::GenerateConfig;
    use lattice_arch::qwen35_config::Qwen35Config;
    use lattice_model_qwen35::forward::metal_qwen35::MetalQwen35State;
    use lattice_model_qwen35::model::qwen35::Qwen35Model;
    use lattice_tokenizer::{BpeTokenizer, Tokenizer};
    use lattice_weights::model_format::{ModelFormat, detect_format};

    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();

    let home = std::env::var("HOME")?;
    let model_dir_str = std::env::var("LATTICE_MODEL_DIR")
        .unwrap_or_else(|_| format!("{home}/.lattice/models/qwen3.5-0.8b"));
    let dir = std::path::Path::new(&model_dir_str);

    let knob = |name: &str| {
        std::env::var(format!("BENCH_{name}"))
            .or_else(|_| std::env::var(name))
            .ok()
    };
    let warmup_tokens: usize = knob("SLOPEFIT_WARMUP")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let measure_tokens: usize = knob("SLOPEFIT_MEASURE")
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let repeats: usize = knob("SLOPEFIT_REPEATS")
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);

    // Build the context grid.  Default is the smoke grid {64, 256, 512}.
    // BENCH_SLOPEFIT_FULL=1 appends the production tail {1024,2048,4096,8192,16384}.
    let mut grid: Vec<usize> = if let Some(v) = knob("SLOPEFIT_CONTEXTS") {
        v.split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect()
    } else {
        vec![64, 256, 512]
    };
    if knob("SLOPEFIT_FULL").as_deref() == Some("1") {
        for &c in &[1024usize, 2048, 4096, 8192, 16384] {
            if !grid.contains(&c) {
                grid.push(c);
            }
        }
    }
    grid.sort_unstable();
    grid.dedup();

    // Detect Q4 dir via the canonical detector (same dispatch as bench_decode_ab).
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
        "[slopefit] loading {model_dir_str} ({})",
        if is_q4 { "Q4" } else { "safetensors" }
    );

    let tokenizer = BpeTokenizer::from_tokenizer_json(&tokenizer_dir.join("tokenizer.json"))?;

    // Raw continuation prompt — no chat template — so the model sees a partial
    // sentence and produces a continuation rather than a completed conversation.
    // This avoids the early EOS that chat_completion triggers via im_end.
    // The base text is intentionally left incomplete (no closing punctuation)
    // so greedy continuation runs as a prose generation, not a Q&A exchange.
    let base = "The quick brown fox jumps over the lazy dog and then continues \
                running through the meadow past the old stone wall while the sun \
                sets slowly over the distant mountains painting the sky in shades \
                of orange and gold as the evening breeze stirs the tall grass and \
                the river flows gently southward toward the ancient city where ";

    // Warmup and measurement reset independently, so only the larger horizon is live.
    let horizon = warmup_tokens.max(measure_tokens);
    let PromptGrid {
        tokenizer,
        cache_len,
        longest,
        ends,
    } = plan_prompts(tokenizer, base, &grid, horizon)?;
    let deepest_prompt_tokens = tokenizer.tokenize(&longest).pre_truncation_len;

    // Load model — same dual ownership pattern as bench_decode_ab.
    let mut metal: MetalQwen35State;

    if is_q4 {
        let cfg =
            Qwen35Config::from_model_dir(dir).map_err(|e| format!("config.json load: {e}"))?;
        metal = MetalQwen35State::from_q4_dir(
            dir,
            &tokenizer_dir.join("tokenizer.json"),
            &cfg,
            cache_len,
        )
        .map_err(|e| format!("Metal Q4 init: {e}"))?;
    } else {
        let model = Qwen35Model::from_safetensors(dir).map_err(|e| format!("load model: {e}"))?;
        let cfg = model.config().clone();
        metal = MetalQwen35State::new(model.weights(), &cfg, cache_len)
            .map_err(|e| format!("init metal: {e}"))?;
    }

    // Greedy, stop_token_ids empty — EOS token (248044) still stops generation
    // via the hard-coded path in generate().  The prompt design above avoids
    // natural EOS in the first 256 tokens on the 0.8B model (verified empirically).
    let make_cfg = |n_tokens: usize| {
        let mut cfg = GenerateConfig::default();
        cfg.max_new_tokens = n_tokens;
        cfg.temperature = 0.0;
        cfg.top_k = 1;
        cfg.top_p = 1.0;
        cfg.repetition_penalty = 1.0;
        cfg.seed = Some(42);
        cfg.stop_token_ids = vec![];
        cfg.enable_thinking = false;
        cfg.enable_mtp = None;
        cfg.grammar = None;
        cfg.stop_strings = vec![];
        cfg.reasoning_budget = None;
        cfg.logprobs = None;
        cfg
    };

    eprintln!(
        "[slopefit] grid={grid:?} warmup={warmup_tokens} measure={measure_tokens} repeats={repeats}"
    );
    eprintln!(
        "[slopefit] kv_cache_len={cache_len} \
         (deepest_prompt={deepest_prompt_tokens} for max_ctx={} + decode_horizon {horizon})",
        grid.last().ok_or("empty context grid")?
    );

    // Emitted on stdout (not stderr) so the Python post-processor can read it
    // through the same pipe and run the KV-cache-cap TBV self-check.
    println!(
        "SLOPEFIT_META kv_cache_len={cache_len} warmup={warmup_tokens} measure={measure_tokens} repeats={repeats}"
    );

    for (&ctx, end) in grid.iter().zip(ends) {
        let prompt = longest[..end].to_owned();
        let lattice_tokenizer::TokenizedInput {
            real_length,
            pre_truncation_len: actual_prompt_tokens,
            ..
        } = tokenizer.tokenize(&prompt);
        if actual_prompt_tokens < ctx
            || real_length != actual_prompt_tokens
            || actual_prompt_tokens > deepest_prompt_tokens
        {
            return Err(format!(
                "ctx={ctx}: invalid prompt length {actual_prompt_tokens} (kept {real_length})"
            )
            .into());
        }

        eprintln!("[slopefit] ctx={ctx} actual_prompt_tokens={actual_prompt_tokens}");
        println!("SLOPEFIT_META ctx={ctx} actual_prompt_tokens={actual_prompt_tokens}");

        for rep in 0..repeats {
            // Warmup phase: unrecorded decode primes Metal pipeline caches.
            metal.reset_state();
            let _ = metal.generate(&prompt, &tokenizer, &make_cfg(warmup_tokens))?;

            // Measurement phase: fresh reset → identical KV state for every timed run.
            // The full run times prefill plus `tokens - 1` decode steps. A one-token run
            // in the same repeat times the prefill alone, so their difference is decode
            // time. It runs before the full run on even repeats and after it on odd
            // repeats, so drift within a repeat falls on both orders equally.
            let prefill_first = rep % 2 == 0;
            let mut prefill1 = (0.0_f64, 0_usize);
            let mut full = (0.0_f64, 0_usize);
            for is_prefill1 in [prefill_first, !prefill_first] {
                let n_tokens = if is_prefill1 { 1 } else { measure_tokens };
                metal.reset_state();
                let t = std::time::Instant::now();
                let result = metal.generate(&prompt, &tokenizer, &make_cfg(n_tokens))?;
                let timed = (t.elapsed().as_secs_f64() * 1000.0, result.generated_tokens);
                if result.prompt_tokens != actual_prompt_tokens {
                    return Err(format!(
                        "ctx={ctx}: expected {actual_prompt_tokens} prompt tokens, got {}",
                        result.prompt_tokens
                    )
                    .into());
                }
                if is_prefill1 {
                    prefill1 = timed;
                } else {
                    full = timed;
                }
            }
            let (prefill1_ms, prefill1_tokens) = prefill1;
            let (measure_ms, actual_tokens) = full;
            let order = if prefill_first { "before" } else { "after" };

            println!(
                "SLOPEFIT ctx={ctx} tokens={actual_tokens} warmup_ms=0.0 measure_ms={measure_ms:.3} rep={rep}"
            );
            println!(
                "SLOPEFIT_PREFILL1 ctx={ctx} tokens={prefill1_tokens} measure_ms={prefill1_ms:.3} rep={rep} order={order}"
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::plan_prompts;
    use lattice_tokenizer::{BpeTokenizer, Tokenizer};

    fn tokenizer() -> BpeTokenizer {
        BpeTokenizer::from_vocab_and_merges([("a".into(), 0)].into(), vec![]).unwrap()
    }

    #[test]
    fn grid_keeps_whole_paragraphs_beyond_the_default_limit() {
        let grid = [1, 2, 4_097, 8_192, 16_384, 32_768, 32_769];
        let plan = plan_prompts(tokenizer(), "aa", &grid, 256).unwrap();
        assert_eq!(plan.cache_len, 32_770 + 256 + 16);
        assert_eq!(plan.ends.len(), grid.len());
        assert_eq!(plan.tokenizer.max_seq_len(), plan.cache_len);
        for (ctx, end) in grid.into_iter().zip(plan.ends) {
            let input = plan.tokenizer.tokenize(&plan.longest[..end]);
            assert_eq!(input.real_length, ctx.next_multiple_of(2));
            assert_eq!(input.pre_truncation_len, input.real_length);
        }
    }

    #[test]
    fn invalid_grids_and_overflow_fail_before_generation() {
        assert!(plan_prompts(tokenizer(), "a", &[], 1).is_err());
        assert!(plan_prompts(tokenizer(), "a", &[0], 1).is_err());
        assert!(plan_prompts(tokenizer(), "a", &[usize::MAX], 1).is_err());
        let stalled = BpeTokenizer::from_vocab_and_merges(
            [("a".into(), 0), ("aa".into(), 1)].into(),
            vec![("a".into(), "a".into())],
        )
        .unwrap();
        assert!(plan_prompts(stalled, "a", &[3], 1).is_err());
        assert!(plan_prompts(tokenizer(), "aa", &[5], usize::MAX - 21).is_err());
    }
}
