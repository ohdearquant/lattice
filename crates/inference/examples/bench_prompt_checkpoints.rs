//! Acceptance run for owned prompt checkpoints (ADR-118).
//!
//! One Metal Qwen3.5 session answers questions over one long document, first
//! with every request prefilled in full and then from a stored checkpoint of
//! the document, and reports the ADR's acceptance items:
//!
//!   1. same tokens: each restored request generates exactly the tokens of its
//!      full-prefill reference, `BENCH_N` of them (EOS is disabled);
//!   2. time to first token: the median with a restore over the median with
//!      full prefill, against the 10% bound;
//!   3. restore cost: the copy of rows and state, timed and sized apart from
//!      the suffix prefill;
//!   4. memory: charged bytes after each store, the budget never exceeded, and
//!      peak resident memory beside them;
//!   5. interleaving: an unrelated request over a second document, then a
//!      question over the first restores and matches;
//!   6. near miss: a checkpoint differing from the document in its last token
//!      is not used, and the request matches full prefill;
//!   7. whole-request match: a request equal to a stored prefix uses a shorter
//!      checkpoint and matches full prefill.
//!
//! It also reports how far the per-step log-probabilities move when the
//! checkpoint ends three tokens before the document's end, off the prefill
//! chunk grid.
//!
//! The run fails on token mismatches, short generations, unexpected restores
//! or misses, budget overruns and incomplete or non-finite logprob comparisons.
//! Check 2 is reported separately from the failure count, so the
//! `BENCH_DISABLE_RESTORE=1` control (nothing is stored) runs to the end and
//! shows check 2 failing.
//!
//! Env:
//!   LATTICE_MODEL_DIR       model dir, Q4 or safetensors
//!                           (default ~/.lattice/models/qwen3.5-0.8b)
//!   LATTICE_TOKENIZER_DIR   tokenizer dir (default: LATTICE_MODEL_DIR)
//!   BENCH_DOC_TOKENS        minimum document length in tokens (default 8192)
//!   BENCH_DOC_B_TOKENS      minimum second-document length (default 1024)
//!   BENCH_QUESTIONS         questions over the document (default 16)
//!   BENCH_N                 tokens generated per request (default 64)
//!   BENCH_BUDGET_MIB        checkpoint budget in MiB (default 1024)
//!   BENCH_KV_F16            1 = f16 KV cache, 0 = f32 (default 0)
//!   BENCH_DISABLE_RESTORE   1 = store no checkpoint (the check-2 control)
//!
//! Output: `DOCUMENT`, one `STORE` line per checkpoint stored, one `REQUEST`
//! line per request, one `CHECK` line per acceptance item and a `SUMMARY`
//! distinguishing the timed full-prefill, restore and disabled-control runs.
//!
//! Takes the machine-wide GPU lock itself, so it cannot run under
//! `scripts/bench-command.sh` without `--gpu-handoff`; hold the bench window and
//! let this binary acquire the GPU lock, as for the other self-locking targets.
#![allow(clippy::field_reassign_with_default)]

fn main() {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        eprintln!("bench_prompt_checkpoints requires macOS + the metal-gpu feature.");
        std::process::exit(1);
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        if let Err(e) = run() {
            eprintln!("bench_prompt_checkpoints failed: {e}");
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
fn env_flag(name: &str) -> Result<bool, String> {
    match std::env::var(name).as_deref() {
        Err(_) | Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        Ok(other) => Err(format!("{name}={other:?} must be 1 or 0")),
    }
}

/// Peak resident set size of this process so far, in bytes.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn peak_rss_bytes() -> u64 {
    // SAFETY: `rusage` is plain data, so the all-zero value is valid, and
    // getrusage writes only into the struct it is handed.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a live, exclusively borrowed `rusage`.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
        return 0;
    }
    // macOS reports ru_maxrss in bytes.
    u64::try_from(usage.ru_maxrss).unwrap_or(0)
}

/// The ids of `text`, refusing any tokenization the tokenizer truncated.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn whole_ids(tokenizer: &lattice_tokenizer::BpeTokenizer, text: &str) -> Result<Vec<u32>, String> {
    use lattice_tokenizer::Tokenizer;
    let input = tokenizer.tokenize(text);
    if input.pre_truncation_len != input.real_length {
        return Err(format!(
            "tokenizer truncated {} tokens to {}",
            input.pre_truncation_len, input.real_length
        ));
    }
    Ok(input.input_ids[..input.real_length].to_vec())
}

/// Appends `line(k)` for k = 0, 1, ... until the text is at least `target`
/// tokens long, and returns the text with its ids.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn grow_to(
    tokenizer: &lattice_tokenizer::BpeTokenizer,
    target: usize,
    line: impl Fn(usize) -> String,
) -> Result<(String, Vec<u32>), String> {
    let mut text = String::new();
    let mut previous = 0;
    let mut k = 0;
    loop {
        text.push_str(&line(k));
        let ids = whole_ids(tokenizer, &text)?;
        if ids.len() >= target {
            return Ok((text, ids));
        }
        if ids.len() <= previous {
            return Err(format!("document stopped growing at {} tokens", ids.len()));
        }
        previous = ids.len();
        k += 1;
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn median(values: &[f64]) -> Option<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    match sorted.len() {
        0 => None,
        len if len % 2 == 1 => Some(sorted[mid]),
        _ => Some((sorted[mid - 1] + sorted[mid]) / 2.0),
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
enum Action {
    Budget(usize),
    Clear,
    Store(&'static str, Vec<u32>),
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
struct Step {
    label: String,
    check: u8,
    prompt: String,
    before: Vec<Action>,
    logprobs: bool,
    reference: Option<String>,
    expect_restore: Option<usize>,
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
impl Step {
    fn new(label: impl Into<String>, check: u8, prompt: &str) -> Self {
        Self {
            label: label.into(),
            check,
            prompt: prompt.to_string(),
            before: Vec::new(),
            logprobs: false,
            reference: None,
            expect_restore: None,
        }
    }

    fn before(mut self, action: Action) -> Self {
        self.before.push(action);
        self
    }

    fn reference(mut self, label: impl Into<String>) -> Self {
        self.reference = Some(label.into());
        self
    }

    fn expect_restore(mut self, len: Option<usize>) -> Self {
        self.expect_restore = len;
        self
    }

    fn logprobs(mut self) -> Self {
        self.logprobs = true;
        self
    }
}

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
fn request_tokenizer(
    probe: &lattice_tokenizer::BpeTokenizer,
    longest: usize,
    n: usize,
) -> Result<lattice_tokenizer::BpeTokenizer, &'static str> {
    let max_cache = longest
        .checked_add(n)
        .and_then(|len| len.checked_add(16))
        .and_then(|len| len.checked_next_multiple_of(256))
        .ok_or("prompt and generation exceed the cache size range")?;
    // Tokenization pads to this limit on every timed request.
    Ok(probe.with_max_seq_len(max_cache))
}

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
const TOP_LOGPROBS: usize = 5;

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
fn compare_logprobs(
    got: &[lattice_arch::generation::TokenLogprob],
    want: &[lattice_arch::generation::TokenLogprob],
    n: usize,
) -> Result<(f32, usize), &'static str> {
    if n == 0 || got.len() != n || want.len() != n {
        return Err("incomplete per-token logprobs");
    }
    let mut max_delta = 0.0_f32;
    let mut compared = 0;
    let mut record = |a: f32, b: f32| {
        let delta = (a - b).abs();
        if !delta.is_finite() {
            return Err("non-finite logprob difference");
        }
        max_delta = max_delta.max(delta);
        compared += 1;
        Ok(())
    };
    for (a, b) in got.iter().zip(want) {
        if a.token_id != b.token_id || a.top.len() != TOP_LOGPROBS || b.top.len() != TOP_LOGPROBS {
            return Err("different generated tokens or incomplete top logprobs");
        }
        record(a.logprob, b.logprob)?;
        for (i, alt) in a.top.iter().enumerate() {
            if a.top[..i].iter().any(|t| t.token_id == alt.token_id) {
                return Err("duplicate top logprob token");
            }
            let other = b
                .top
                .iter()
                .find(|t| t.token_id == alt.token_id)
                .ok_or("different top logprob tokens")?;
            record(alt.logprob, other.logprob)?;
        }
    }
    Ok((max_delta, compared))
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use lattice_arch::generation::{GenerateConfig, TokenLogprob};
    use lattice_arch::qwen35_config::Qwen35Config;
    use lattice_model_qwen35::forward::metal_qwen35::MetalQwen35State;
    use lattice_model_qwen35::model::qwen35::Qwen35Model;
    use lattice_tokenizer::BpeTokenizer;
    use lattice_weights::model_format::{ModelFormat, detect_format};
    use std::collections::HashMap;
    use std::time::Instant;

    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();

    let doc_tokens = env_usize("BENCH_DOC_TOKENS", 8192)?;
    let doc_b_tokens = env_usize("BENCH_DOC_B_TOKENS", 1024)?;
    let questions = env_usize("BENCH_QUESTIONS", 16)?;
    let n = env_usize("BENCH_N", 64)?;
    let budget = env_usize("BENCH_BUDGET_MIB", 1024)?
        .checked_mul(1 << 20)
        .ok_or("BENCH_BUDGET_MIB overflows usize")?;
    let kv_f16 = env_flag("BENCH_KV_F16")?;
    let disable_restore = env_flag("BENCH_DISABLE_RESTORE")?;
    if questions < 2 || n == 0 || doc_tokens < 8 {
        return Err(
            "BENCH_QUESTIONS >= 2, BENCH_N >= 1 and BENCH_DOC_TOKENS >= 8 are required".into(),
        );
    }
    if kv_f16 {
        // SAFETY: no other thread of this process exists yet; the session reads
        // the variable once, at construction below.
        unsafe { std::env::set_var("LATTICE_KV_F16", "1") };
    } else if std::env::var_os("LATTICE_KV_F16").is_some() {
        return Err("LATTICE_KV_F16 is set; select the KV type with BENCH_KV_F16 instead".into());
    }

    let home = std::env::var("HOME")?;
    let model_dir_str = std::env::var("LATTICE_MODEL_DIR")
        .unwrap_or_else(|_| format!("{home}/.lattice/models/qwen3.5-0.8b"));
    let dir = std::path::Path::new(&model_dir_str);
    let tokenizer_dir_str =
        std::env::var("LATTICE_TOKENIZER_DIR").unwrap_or_else(|_| model_dir_str.clone());
    let tokenizer_path = std::path::Path::new(&tokenizer_dir_str).join("tokenizer.json");
    let probe = BpeTokenizer::from_tokenizer_json(&tokenizer_path)?.with_max_seq_len(1 << 22);

    let (document, doc_ids) = grow_to(&probe, doc_tokens, |k| {
        format!(
            "Entry {k}. In year {} the ledger of the river towns records that the north gate \
             was rebuilt, the mill changed hands and the harvest came to {} bushels.\n",
            1200 + k,
            900 + 37 * k
        )
    })?;
    let (document_b, doc_b_ids) = grow_to(&probe, doc_b_tokens, |k| {
        format!(
            "Note {k}: on the east slope the orchard keeper counted {} apple trees and \
             {} pear trees, and wrote that the frost came late.\n",
            40 + 3 * k,
            12 + k
        )
    })?;
    let doc_len = doc_ids.len();
    let question = |i: usize| {
        format!(
            "{document}Question {i}: Using only the ledger above, say in two or three plain \
             sentences what happened in year {} at the north gate, at the mill and at the \
             harvest, and name any town or person that the entry for that year mentions. \
             Answer:",
            1203 + 7 * i
        )
    };

    let doc_b_len = doc_b_ids.len();
    drop(doc_b_ids);
    let mut longest = doc_b_len;
    let mut question_tokens = Vec::with_capacity(questions);
    for i in 0..questions {
        let ids = whole_ids(&probe, &question(i))?;
        if ids.len() <= doc_len || !ids.starts_with(&doc_ids) {
            return Err(format!(
                "question {i}: its ids do not extend the document's ids, so no checkpoint of \
                 the document can serve it"
            )
            .into());
        }
        question_tokens.push(ids.len() - doc_len);
        longest = longest.max(ids.len());
    }
    let tokenizer = request_tokenizer(&probe, longest, n)?;
    drop(probe);
    let max_cache = tokenizer.max_seq_len();
    println!(
        "DOCUMENT doc_tokens={doc_len} doc_b_tokens={doc_b_len} question_tokens_min={} \
         question_tokens_max={} max_cache={max_cache} kv_f16={} disable_restore={} \
         budget_bytes={budget} n={n}",
        question_tokens.iter().min().copied().unwrap_or(0),
        question_tokens.iter().max().copied().unwrap_or(0),
        u8::from(kv_f16),
        u8::from(disable_restore),
    );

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
    println!(
        "LOAD load_ms={:.3} peak_rss_bytes={}",
        load_start.elapsed().as_secs_f64() * 1000.0,
        peak_rss_bytes()
    );

    let stored_len = |len: usize| (!disable_restore).then_some(len);
    let half = doc_len / 2;
    let off_grid = doc_len - 3;
    let mut near_miss = doc_ids.clone();
    let last = doc_len - 1;
    near_miss[last] = if near_miss[last] == 0 {
        1
    } else {
        near_miss[last] - 1
    };
    let store_budget = if disable_restore { 0 } else { budget };

    let mut steps = vec![Step::new("warmup", 0, &question(0)).before(Action::Budget(0))];
    for i in 0..questions {
        steps.push(Step::new(format!("full_q{i}"), 2, &question(i)));
    }
    steps.push(Step::new("full_document", 7, &document));
    steps.push(Step::new("full_q0_logprobs", 0, &question(0)).logprobs());
    for i in 0..questions {
        let mut step = Step::new(format!("restore_q{i}"), 1, &question(i))
            .reference(format!("full_q{i}"))
            .expect_restore(stored_len(doc_len));
        if i == 0 {
            step = step
                .before(Action::Budget(store_budget))
                .before(Action::Store("document", doc_ids.clone()));
        }
        steps.push(step);
    }
    steps.push(Step::new("interleave_document_b", 5, &document_b));
    steps.push(
        Step::new("interleave_q1", 5, &question(1))
            .reference("full_q1")
            .expect_restore(stored_len(doc_len)),
    );
    steps.push(
        Step::new("whole_request", 7, &document)
            .before(Action::Store("half", doc_ids[..half].to_vec()))
            .reference("full_document")
            .expect_restore(stored_len(half)),
    );
    steps.push(
        Step::new("near_miss", 6, &question(0))
            .before(Action::Clear)
            .before(Action::Store("near_miss", near_miss))
            .reference("full_q0"),
    );
    steps.push(
        Step::new("off_grid_q0", 1, &question(0))
            .before(Action::Clear)
            .before(Action::Store("off_grid", doc_ids[..off_grid].to_vec()))
            .logprobs()
            .reference("full_q0_logprobs")
            .expect_restore(stored_len(off_grid)),
    );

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

    let mut outputs: HashMap<String, (Vec<u32>, Vec<TokenLogprob>)> = HashMap::new();
    let mut failures: Vec<(u8, String)> = Vec::new();
    let mut full_ttft = Vec::new();
    let mut restore_ttft = Vec::new();
    let mut restore_ms = Vec::new();
    let mut restore_bytes = 0usize;
    let mut max_charged = 0usize;
    let mut logprob_delta = Err("missing off-grid logprob comparison");

    for step in &steps {
        for action in &step.before {
            match action {
                Action::Budget(bytes) => metal.set_prompt_checkpoint_budget(*bytes),
                Action::Clear => metal.clear_prompt_checkpoints(),
                Action::Store(name, ids) => {
                    let charged_before = metal.prompt_checkpoint_stats().charged_bytes;
                    let start = Instant::now();
                    let stored = metal.store_prompt_checkpoint(ids)?;
                    let store_ms = start.elapsed().as_secs_f64() * 1000.0;
                    let stats = metal.prompt_checkpoint_stats();
                    max_charged = max_charged.max(stats.charged_bytes);
                    println!(
                        "STORE name={name} len={} stored={stored} store_ms={store_ms:.3} \
                         checkpoints={} charged_bytes={} charged_delta={} budget_bytes={} \
                         peak_rss_bytes={}",
                        ids.len(),
                        stats.checkpoints,
                        stats.charged_bytes,
                        stats.charged_bytes.saturating_sub(charged_before),
                        stats.budget_bytes,
                        peak_rss_bytes()
                    );
                    if stored == disable_restore {
                        failures.push((4, format!("store {name}: stored={stored}")));
                    }
                }
            }
        }

        let mut cfg = greedy.clone();
        if step.logprobs {
            cfg.logprobs = Some(TOP_LOGPROBS);
        }
        let restores_before = metal.prompt_checkpoint_stats().restores;
        let start = Instant::now();
        let mut first_token: Option<f64> = None;
        let output = metal.generate_streaming_with_cancel(
            &step.prompt,
            &tokenizer,
            &cfg,
            |_, _| {
                if first_token.is_none() {
                    first_token = Some(start.elapsed().as_secs_f64() * 1000.0);
                }
                true
            },
            || false,
        )?;
        let total_ms = start.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = first_token.unwrap_or(total_ms);
        let stats = metal.prompt_checkpoint_stats();
        let restore = if stats.restores > restores_before {
            metal.last_prompt_checkpoint_restore()
        } else {
            None
        };
        max_charged = max_charged.max(stats.charged_bytes);
        if stats.charged_bytes > stats.budget_bytes {
            failures.push((
                4,
                format!(
                    "{}: charged {} > budget {}",
                    step.label, stats.charged_bytes, stats.budget_bytes
                ),
            ));
        }

        let restored_len = restore.map(|r| r.len);
        if step.check != 0 && step.label != "warmup" && restored_len != step.expect_restore {
            failures.push((
                step.check,
                format!(
                    "{}: restored {restored_len:?}, expected {:?}",
                    step.label, step.expect_restore
                ),
            ));
        }
        if output.generated_tokens != n {
            failures.push((
                1,
                format!(
                    "{}: generated {} of {n} tokens",
                    step.label, output.generated_tokens
                ),
            ));
        }
        let matched = match &step.reference {
            None => None,
            Some(reference) => match outputs.get(reference) {
                Some((tokens, _)) => Some(*tokens == output.token_ids),
                None => {
                    failures.push((
                        step.check,
                        format!("{}: no output for {reference}", step.label),
                    ));
                    Some(false)
                }
            },
        };
        if matched == Some(false) {
            let check = if step.check == 0 { 1 } else { step.check };
            failures.push((
                check,
                format!(
                    "{}: tokens differ from {}",
                    step.label,
                    step.reference.as_deref().unwrap_or("")
                ),
            ));
        }
        if step.logprobs
            && let Some(reference) = &step.reference
            && let Some((_, want)) = outputs.get(reference)
        {
            logprob_delta = compare_logprobs(&output.token_logprobs, want, n);
        }

        if step.label.starts_with("full_q") && !step.logprobs {
            full_ttft.push(ttft_ms);
        }
        if step.label.starts_with("restore_q") {
            restore_ttft.push(ttft_ms);
            if let Some(r) = restore {
                restore_ms.push(r.elapsed.as_secs_f64() * 1000.0);
                restore_bytes = r.bytes;
            }
        }
        println!(
            "REQUEST label={} prompt_tokens={} restored_len={} restore_bytes={} \
             restore_ms={:.3} ttft_ms={ttft_ms:.3} total_ms={total_ms:.3} generated={} \
             match={} restores={} misses={} charged_bytes={}",
            step.label,
            output.prompt_tokens,
            restored_len.unwrap_or(0),
            restore.map_or(0, |r| r.bytes),
            restore.map_or(0.0, |r| r.elapsed.as_secs_f64() * 1000.0),
            output.generated_tokens,
            match matched {
                None => "-",
                Some(true) => "yes",
                Some(false) => "NO",
            },
            stats.restores,
            stats.misses,
            stats.charged_bytes,
        );
        outputs.insert(
            step.label.clone(),
            (output.token_ids, output.token_logprobs),
        );
    }

    if let Err(reason) = logprob_delta {
        failures.push((1, format!("off_grid_q0: {reason}")));
    }
    let failed = |check: u8| failures.iter().filter(|(c, _)| *c == check).count();
    let verdict = |check: u8| if failed(check) == 0 { "pass" } else { "FAIL" };
    let full_median = median(&full_ttft).unwrap_or(f64::NAN);
    let restore_median = median(&restore_ttft).unwrap_or(f64::NAN);
    let ratio = restore_median / full_median;
    let ttft = if ratio <= 0.10 { "pass" } else { "FAIL" };
    let comparison = if disable_restore {
        "restore_disabled"
    } else {
        "restore"
    };
    println!(
        "CHECK 1 same_tokens={} compared={} kv_f16={}",
        verdict(1),
        questions,
        u8::from(kv_f16)
    );
    println!(
        "CHECK 2 ttft={ttft} full_median_ms={full_median:.3} restore_median_ms={restore_median:.3} \
         ratio={ratio:.4} bound=0.10"
    );
    println!(
        "CHECK 3 restore_median_ms={:.3} restore_bytes={restore_bytes} restores={}",
        median(&restore_ms).unwrap_or(0.0),
        restore_ms.len()
    );
    println!(
        "CHECK 4 memory={} max_charged_bytes={max_charged} budget_bytes={store_budget} \
         peak_rss_bytes={}",
        verdict(4),
        peak_rss_bytes()
    );
    println!("CHECK 5 interleave={}", verdict(5));
    println!("CHECK 6 near_miss={}", verdict(6));
    println!("CHECK 7 whole_request={}", verdict(7));
    match logprob_delta {
        Ok((delta, compared)) => println!(
            "OFFGRID boundary={off_grid} max_abs_logprob_delta={delta:.6} compared={compared}"
        ),
        Err(_) => println!("OFFGRID boundary={off_grid} not_compared"),
    }
    let stats = metal.prompt_checkpoint_stats();
    println!(
        "SUMMARY failures={} restores={} misses={} checkpoints={} charged_bytes={} \
         full_requests={} comparison={comparison} comparison_requests={} comparison_restores={} \
         ttft={ttft} kv_f16={}",
        failures.len(),
        stats.restores,
        stats.misses,
        stats.checkpoints,
        stats.charged_bytes,
        full_ttft.len(),
        restore_ttft.len(),
        restore_ms.len(),
        u8::from(kv_f16),
    );
    if failures.is_empty() {
        return Ok(());
    }
    for (check, failure) in &failures {
        eprintln!("FAILURE check={check} {failure}");
    }
    Err(format!("{} acceptance failures", failures.len()).into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lattice_arch::generation::{TokenLogprob, TopLogprob};
    use lattice_tokenizer::{BpeTokenizer, Tokenizer};

    #[test]
    fn timed_tokenizer_pads_to_the_checked_cache_size() {
        let probe = BpeTokenizer::from_vocab_and_merges([("a".into(), 0)].into(), vec![])
            .unwrap()
            .with_max_seq_len(1 << 16);
        let timed = request_tokenizer(&probe, 8192, 64).unwrap();
        assert_eq!(probe.max_seq_len(), 1 << 16);
        assert_eq!(timed.max_seq_len(), 8448);
        assert_eq!(timed.tokenize("a").input_ids.len(), 8448);
        assert_eq!(
            request_tokenizer(&probe, 239, 1).unwrap().max_seq_len(),
            256
        );
        for longest in [usize::MAX, usize::MAX - 1, usize::MAX - 17] {
            assert!(request_tokenizer(&probe, longest, 1).is_err());
        }
    }

    #[test]
    fn off_grid_requires_finite_scores_for_the_same_tokens() {
        let want = [TokenLogprob {
            token_id: 0,
            logprob: -1.0,
            top: (0..5)
                .map(|token_id| TopLogprob {
                    token_id,
                    logprob: -1.0 - token_id as f32,
                })
                .collect(),
        }];
        let mut got = want.clone();
        got[0].top[1].logprob -= 0.25;
        got[0].top.reverse();
        assert_eq!(compare_logprobs(&got, &want, 1), Ok((0.25, 6)));
        assert!(compare_logprobs(&[], &[], 0).is_err());
        assert!(compare_logprobs(&got, &[], 1).is_err());
        assert!(compare_logprobs(&got, &want, 2).is_err());
        let reject = |edit: fn(&mut TokenLogprob)| {
            let mut bad = want.clone();
            edit(&mut bad[0]);
            assert!(compare_logprobs(&bad, &want, 1).is_err());
            assert!(compare_logprobs(&want, &bad, 1).is_err());
        };
        reject(|t| t.token_id = 1);
        reject(|t| t.logprob = f32::NAN);
        reject(|t| t.top.clear());
        reject(|t| t.top[1].token_id = 0);
        reject(|t| t.top[1].token_id = 5);
        reject(|t| t.top[1].logprob = f32::NAN);
        reject(|t| t.top[1].logprob = f32::NEG_INFINITY);
    }
}
