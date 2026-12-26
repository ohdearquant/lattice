//! Cross-turn KV prefix cache benchmark (#462).
//!
//! Compares `chat_metal`'s pre-#462 behavior (`reset_state()` + a full
//! re-prefill of the entire ChatML-formatted conversation on every turn)
//! against the cache-aware path shipped in #462
//! (`chat_completion_streaming_with_prefix_cache`, which reuses the previous
//! turn's shared KV/GDN state and prefills only the new suffix), at a couple
//! of conversation depths.
//!
//! Besides those two, the cache path is timed on three more request shapes,
//! each asserting the `CrossTurnCacheStats` mode it is named for and a
//! nonempty output: `cache_aware_fresh` (nothing retained, so `FullRefill`),
//! `cache_aware_invalidated` (a warm entry the new history diverges from, so
//! `FullRefill` again) and `cache_aware_cancelled` (the incremental turn
//! cancelled after its first delta).
//!
//! `cross_turn_long_reply` times the turn after a long reply. One warm turn
//! asks for a long answer and is cut at exactly N tokens; the timed turn asks a
//! follow-up and decodes one token, so it is the prefill plus one step. Two arms
//! differ only in how the reply comes back as history: `template_replay` renders
//! it as the published template does, which drops the reply's empty reasoning
//! block, so the turn replays the whole reply from the latest turn start;
//! `keep_empty_append` keeps the block, so the turn appends to the cached reply.
//! Their difference is the cost of re-prefilling an N-token reply. The prompt,
//! reused and prefilled token counts of each arm are printed after the group.
//!
//! `cross_turn_fixed_reply` measures the slope of that cost. The previous reply
//! is a fixed assistant message in the history, exactly N tokens long, so the
//! length is exact and nothing is generated before the timed turn. A setup turn
//! asks the long-answer question and decodes one token, which leaves a
//! checkpoint at its turn start. The timed turn carries the fixed reply and a
//! follow-up, and replays from that checkpoint as the published template
//! requires. Arms: a 1-token reply (the base) and 256 and 1024 tokens. After the
//! group, one `PER_TOKEN` line per long arm gives the median time of its timed
//! calls, the base's, and their difference divided by the extra prefilled
//! tokens. Only the calls of the rounds Criterion keeps as samples count, its
//! last ten rounds or its last two under `--quick`, so warm-up calls are left
//! out; `calls` and `base_calls` on the line give how many were counted. The
//! run refuses when a reply adds other than its own tokens to the prefill.
//!
//! `cross_turn_cold_reasoning_frame` times a cold request up to its first token
//! when the rendered prompt goes on after the assistant opener, here with the
//! empty reasoning block. The chat calls above end their prompt at the opener.
//!
//! `prefill_rows` measures a cold prefill through the last-token logits at
//! tile boundaries and longer lengths. Reset and finite-logit checks are outside
//! the clock. The 1024-ID control keeps the production 512-row chunk boundary.
//!
//! The default uses safetensors in `~/.lattice/models/qwen3.5-0.8b` (Q8).
//! Set only `LATTICE_MODEL_DIR` for another safetensors directory. Set both
//! `LATTICE_MODEL_DIR` and `LATTICE_TOKENIZER_DIR` for Q4. A missing or
//! unloadable fixture fails the run.
//!
//! Run `cargo bench -p lattice-inference --features metal-gpu,f16 --bench cross_turn_prefix_cache_bench -- prefill_rows`.
#![allow(clippy::field_reassign_with_default)]

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use criterion::{BatchSize, BenchmarkId};
use criterion::{Criterion, criterion_group, criterion_main};
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use std::time::Duration;

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use lattice_inference::GenerateConfig;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use lattice_inference::forward::metal_qwen35::{ChatMessage, MetalQwen35State};
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use lattice_inference::kv_cache::{CrossTurnSlotId, PrefixReuseMode};
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use lattice_inference::tokenizer::bpe::BpeTokenizer;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use lattice_model_qwen35::forward::metal_qwen35::ChatHistoryReasoning;

/// Nine short, realistic user turns. Long enough to cover both depths
/// benchmarked below (2 and 8 prior turns), with one extra turn left over as
/// the "next" (timed) turn at the deepest configuration.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
const USER_TURNS: &[&str] = &[
    "What is the capital of France?",
    "Can you tell me a bit about its history?",
    "What are some famous landmarks there?",
    "How is the weather typically in spring?",
    "What local foods should I try?",
    "Is it easy to get around without a car?",
    "What is the best time of year to visit?",
    "Can you summarize everything we've discussed?",
    "One more question, any day trip suggestions?",
];

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
const SYSTEM_PROMPT: &str = "You are a helpful, concise travel assistant.";

/// Shares only a short opening with `SYSTEM_PROMPT`, so a history that starts
/// with it diverges from a warm entry built on `SYSTEM_PROMPT` before any turn
/// boundary the entry retains a checkpoint at.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
const DIVERGENT_SYSTEM_PROMPT: &str = "You are a terse assistant.";

/// Asks for an answer longer than any reply budget below, so the warm turn of
/// `cross_turn_long_reply` is cut by its budget rather than ending on its own.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
const LONG_REPLY_REQUEST: &str =
    "Write a long, detailed essay on the history of Paris, from its founding to today.";

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
const LONG_REPLY_FOLLOW_UP: &str = "Summarize that in one sentence.";

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn load_state_and_tokenizer() -> Result<(MetalQwen35State, BpeTokenizer, usize), String> {
    use lattice_inference::model::{qwen35::Qwen35Model, qwen35_config::Qwen35Config};
    use std::path::PathBuf;

    let model_dir = std::env::var_os("LATTICE_MODEL_DIR").map(PathBuf::from);
    let (state, tokenizer_path, format, vocab) =
        if let Some(dir) = std::env::var_os("LATTICE_TOKENIZER_DIR") {
            let q4 = model_dir.ok_or("Q4 requires LATTICE_MODEL_DIR")?;
            let path = PathBuf::from(dir).join("tokenizer.json");
            let cfg = Qwen35Config::from_model_dir(&q4).map_err(|e| e.to_string())?;
            (
                MetalQwen35State::from_q4_dir(&q4, &path, &cfg, 4096)?,
                path,
                "Q4",
                cfg.vocab_size,
            )
        } else {
            let dir = model_dir
                .or_else(|| {
                    std::env::var_os("HOME")
                        .map(|home| PathBuf::from(home).join(".lattice/models/qwen3.5-0.8b"))
                })
                .ok_or("no model directory or HOME")?;
            let model = Qwen35Model::from_safetensors(&dir)
                .map_err(|error| format!("loading the safetensors weights failed: {error}"))?;
            let state = MetalQwen35State::new(model.weights(), model.config(), 4096)
                .map_err(|error| format!("building the Metal state failed: {error}"))?;
            (
                state,
                dir.join("tokenizer.json"),
                "Q8",
                model.config().vocab_size,
            )
        };
    let tokenizer = BpeTokenizer::from_tokenizer_json(&tokenizer_path)
        .map_err(|error| format!("loading tokenizer.json failed: {error}"))?;
    eprintln!(
        "PREFILL_MODEL format={format} vocab={vocab} mtp={}",
        state.has_mtp()
    );
    Ok((state, tokenizer, vocab))
}

/// Replays `prior_turns` real exchanges through the prefix-cache path from an
/// empty cache, so the slot ends up holding the conversation so far, and
/// returns that history with the next user turn appended, together with the
/// latest turn start: the token length of the last replayed prompt, which
/// ends at its assistant opener.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn warm_cache_through_prior_turns(
    state: &mut MetalQwen35State,
    tokenizer: &BpeTokenizer,
    gen_cfg: &GenerateConfig,
    slot_id: CrossTurnSlotId,
    prior_turns: usize,
) -> (Vec<ChatMessage>, usize) {
    state.reset_state();
    state.clear_cross_turn_prefix_cache();
    let mut history = vec![ChatMessage::system(SYSTEM_PROMPT)];
    let mut latest_turn_start = 0;
    for user_text in &USER_TURNS[..prior_turns] {
        history.push(ChatMessage::user(*user_text));
        let out = state
            .chat_completion_streaming_with_prefix_cache(
                slot_id,
                &history,
                tokenizer,
                gen_cfg,
                |_delta, _id| true,
            )
            .expect("cache warm-up turn must succeed");
        latest_turn_start = out.cache.prompt_tokens;
        history.push(out.output.message);
    }
    history.push(ChatMessage::user(USER_TURNS[prior_turns]));
    (history, latest_turn_start)
}

/// An arm that did not take the path it is named for, or produced nothing,
/// measured something else: refuse instead of timing it.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn require_arm(
    arm: &str,
    mode: PrefixReuseMode,
    expected_mode: PrefixReuseMode,
    completion_tokens: usize,
) {
    assert_eq!(
        mode, expected_mode,
        "{arm} arm must plan {expected_mode:?}, got {mode:?}"
    );
    assert!(
        completion_tokens > 0,
        "{arm} arm produced no completion tokens"
    );
}

/// The incremental arms reuse everything up to the latest turn start: an
/// exact append when the previous reply renders unchanged, or a replay from
/// exactly that turn start when the template rewrites the reply (an earlier
/// assistant turn renders without its reasoning block). A replay from any
/// earlier boundary refills turns the cache already held, so it is refused.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn require_incremental_arm(
    arm: &str,
    mode: PrefixReuseMode,
    latest_turn_start: usize,
    completion_tokens: usize,
) {
    let expected_replay = PrefixReuseMode::ReplayFromCheckpoint {
        checkpoint_len: latest_turn_start,
    };
    assert!(
        mode == PrefixReuseMode::ExactAppend || mode == expected_replay,
        "{arm} arm must plan ExactAppend or {expected_replay:?}, got {mode:?}"
    );
    assert!(
        completion_tokens > 0,
        "{arm} arm produced no completion tokens"
    );
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn bench_gen_cfg(max_new_tokens: usize) -> GenerateConfig {
    let mut cfg = GenerateConfig::default();
    cfg.max_new_tokens = max_new_tokens;
    cfg.temperature = 0.0;
    cfg.top_k = 1;
    cfg.top_p = 1.0;
    cfg.repetition_penalty = 1.0;
    cfg.seed = Some(7);
    cfg.stop_token_ids = vec![];
    cfg.enable_thinking = false;
    cfg.enable_mtp = Some(false);
    cfg.grammar = None;
    cfg.stop_strings = vec![];
    cfg.reasoning_budget = None;
    cfg.logprobs = None;
    cfg
}

/// Benchmarks one conversation depth: `prior_turns` completed user/assistant
/// exchanges already in history, then one more ("next") user turn.
///
/// * `full_reprefill` times `chat_metal`'s pre-#462 behavior: reset the whole
///   session and re-run `chat_completion_streaming` over the entire
///   `prior_turns + 1` history from scratch, every call.
/// * `cache_aware_incremental` times the #462 path: `setup` (excluded from
///   timing) rebuilds the cache by replaying `prior_turns` through
///   `chat_completion_streaming_with_prefix_cache`, then the timed `routine`
///   is just the one incremental final-turn call. It reuses everything up to
///   the latest turn start and prefills only what follows: `ExactAppend` when
///   the previous reply renders unchanged, or `ReplayFromCheckpoint` at that
///   turn start when the template drops the reply's reasoning block. The plan
///   each depth took is printed after the group.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn bench_depth(
    c: &mut Criterion,
    state: &mut MetalQwen35State,
    tokenizer: &BpeTokenizer,
    prior_turns: usize,
    label: &str,
) {
    let gen_cfg = bench_gen_cfg(32);
    let slot_id = CrossTurnSlotId::DEFAULT;
    let next_user = USER_TURNS[prior_turns];

    // Build the fixed `prior_turns`-deep history once with real, greedy-decoded
    // assistant replies (not placeholder text), so `full_reprefill`'s workload
    // has realistic token counts. The cache-aware path is just as valid a way
    // to harvest this since it always produces token-identical output to the
    // plain path (see the `cross_turn_cache_*` correctness tests).
    state.reset_state();
    state.clear_cross_turn_prefix_cache();
    let mut old_path_history = vec![ChatMessage::system(SYSTEM_PROMPT)];
    for user_text in &USER_TURNS[..prior_turns] {
        old_path_history.push(ChatMessage::user(*user_text));
        let out = state
            .chat_completion_streaming_with_prefix_cache(
                slot_id,
                &old_path_history,
                tokenizer,
                &gen_cfg,
                |_delta, _id| true,
            )
            .expect("harvest turn must succeed");
        old_path_history.push(out.output.message);
    }
    old_path_history.push(ChatMessage::user(next_user));

    let mut group = c.benchmark_group("cross_turn_prefix_cache");
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(8));
    group.sample_size(10);

    // `full_reprefill`'s closure and `cache_aware_incremental`'s two closures
    // (setup + routine) each need their own turn at mutably borrowing `state`;
    // Criterion invokes them strictly sequentially (never concurrently), so a
    // RefCell lets every closure below take an independent `&mut` in turn
    // instead of fighting over one long-lived borrow.
    let state_cell = std::cell::RefCell::new(state);

    // Old path (pre-#462): reset + full re-prefill of the whole conversation
    // (including the new turn) from scratch, every single call.
    group.bench_function(BenchmarkId::new("full_reprefill", label), |b| {
        b.iter(|| {
            let mut state = state_cell.borrow_mut();
            state.reset_state();
            let _ = state.chat_completion_streaming(
                &old_path_history,
                tokenizer,
                &gen_cfg,
                |_delta, _id| true,
            );
        });
    });

    // New path (#462): `setup` rebuilds the cache up to `prior_turns` (real
    // model calls, excluded from timing — "the conversation so far"), then
    // the timed `routine` is only the incremental next-turn call.
    // The plan each incremental arm took, printed after the group so the
    // output records whether the depth was an exact append or a replay.
    let incremental_plan = std::cell::Cell::new(None::<PrefixReuseMode>);
    let cancelled_plan = std::cell::Cell::new(None::<PrefixReuseMode>);

    group.bench_function(BenchmarkId::new("cache_aware_incremental", label), |b| {
        b.iter_batched(
            || {
                let mut state = state_cell.borrow_mut();
                warm_cache_through_prior_turns(
                    &mut state,
                    tokenizer,
                    &gen_cfg,
                    slot_id,
                    prior_turns,
                )
            },
            |(history, latest_turn_start)| {
                let mut state = state_cell.borrow_mut();
                let out = state
                    .chat_completion_streaming_with_prefix_cache(
                        slot_id,
                        &history,
                        tokenizer,
                        &gen_cfg,
                        |_delta, _id| true,
                    )
                    .expect("incremental turn must succeed");
                require_incremental_arm(
                    "cache_aware_incremental",
                    out.cache.mode,
                    latest_turn_start,
                    out.output.completion_tokens,
                );
                incremental_plan.set(Some(out.cache.mode));
                out
            },
            BatchSize::SmallInput,
        );
    });

    // Fresh: the same history `full_reprefill` times, sent through the prefix
    // cache with nothing retained, so the entry cannot help and the whole
    // history is prefilled.
    group.bench_function(BenchmarkId::new("cache_aware_fresh", label), |b| {
        b.iter_batched(
            || {
                let mut state = state_cell.borrow_mut();
                state.reset_state();
                state.clear_cross_turn_prefix_cache();
            },
            |()| {
                let mut state = state_cell.borrow_mut();
                let out = state
                    .chat_completion_streaming_with_prefix_cache(
                        slot_id,
                        &old_path_history,
                        tokenizer,
                        &gen_cfg,
                        |_delta, _id| true,
                    )
                    .expect("fresh cache-path turn must succeed");
                require_arm(
                    "cache_aware_fresh",
                    out.cache.mode,
                    PrefixReuseMode::FullRefill,
                    out.output.completion_tokens,
                );
                out
            },
            BatchSize::SmallInput,
        );
    });

    // Invalidated: a warm entry exists, but the history sent opens with a
    // different system prompt, so it mismatches the entry near its start and
    // the whole history is prefilled after the entry is discarded.
    group.bench_function(BenchmarkId::new("cache_aware_invalidated", label), |b| {
        b.iter_batched(
            || {
                let mut state = state_cell.borrow_mut();
                let (mut history, _) = warm_cache_through_prior_turns(
                    &mut state,
                    tokenizer,
                    &gen_cfg,
                    slot_id,
                    prior_turns,
                );
                history[0] = ChatMessage::system(DIVERGENT_SYSTEM_PROMPT);
                history
            },
            |history| {
                let mut state = state_cell.borrow_mut();
                let out = state
                    .chat_completion_streaming_with_prefix_cache(
                        slot_id,
                        &history,
                        tokenizer,
                        &gen_cfg,
                        |_delta, _id| true,
                    )
                    .expect("invalidated turn must succeed");
                require_arm(
                    "cache_aware_invalidated",
                    out.cache.mode,
                    PrefixReuseMode::FullRefill,
                    out.output.completion_tokens,
                );
                out
            },
            BatchSize::SmallInput,
        );
    });

    // Cancelled: the incremental turn of `cache_aware_incremental`, cancelled
    // as soon as the first delta has been delivered.
    group.bench_function(BenchmarkId::new("cache_aware_cancelled", label), |b| {
        b.iter_batched(
            || {
                let mut state = state_cell.borrow_mut();
                warm_cache_through_prior_turns(
                    &mut state,
                    tokenizer,
                    &gen_cfg,
                    slot_id,
                    prior_turns,
                )
            },
            |(history, latest_turn_start)| {
                let mut state = state_cell.borrow_mut();
                let first_delta_delivered = std::cell::Cell::new(false);
                let out = state
                    .chat_completion_streaming_with_prefix_cache_and_cancel(
                        slot_id,
                        &history,
                        tokenizer,
                        &gen_cfg,
                        |_delta, _id| {
                            first_delta_delivered.set(true);
                            true
                        },
                        || first_delta_delivered.get(),
                    )
                    .expect("cancelled turn must succeed");
                require_incremental_arm(
                    "cache_aware_cancelled",
                    out.cache.mode,
                    latest_turn_start,
                    out.output.completion_tokens,
                );
                assert!(
                    !out.output.stopped && out.output.completion_tokens < gen_cfg.max_new_tokens,
                    "cache_aware_cancelled arm must be cut short by the cancel, not run to its end"
                );
                cancelled_plan.set(Some(out.cache.mode));
                out
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
    for (arm, plan) in [
        ("cache_aware_incremental", incremental_plan.get()),
        ("cache_aware_cancelled", cancelled_plan.get()),
    ] {
        if let Some(plan) = plan {
            println!("PLAN cross_turn_prefix_cache/{arm}/{label} {plan:?}");
        }
    }
}

/// Warms the slot with one long-answer turn under `history_reasoning` and
/// returns the follow-up history and that turn's start. The comparison rests on
/// the reply being exactly `reply_tokens` long and opening with the empty
/// reasoning block the two arms render differently, so anything else refuses.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn warm_long_reply(
    state: &mut MetalQwen35State,
    tokenizer: &BpeTokenizer,
    warm_cfg: &GenerateConfig,
    slot_id: CrossTurnSlotId,
    history_reasoning: ChatHistoryReasoning,
    arm: &str,
) -> (Vec<ChatMessage>, usize) {
    state.reset_state();
    state.clear_cross_turn_prefix_cache();
    state.set_chat_history_reasoning(history_reasoning);
    let mut history = vec![
        ChatMessage::system(SYSTEM_PROMPT),
        ChatMessage::user(LONG_REPLY_REQUEST),
    ];
    let out = state
        .chat_completion_streaming_with_prefix_cache(
            slot_id,
            &history,
            tokenizer,
            warm_cfg,
            |_delta, _id| true,
        )
        .expect("long-reply warm-up turn must succeed");
    assert_eq!(
        out.output.completion_tokens, warm_cfg.max_new_tokens,
        "{arm} arm: the warm reply must run its whole budget, or two reply lengths time the \
         same reply"
    );
    assert!(
        out.output
            .message
            .content
            .starts_with("<think>\n\n</think>"),
        "{arm} arm: the warm reply must open with an empty reasoning block, the part the two \
         arms render differently; got {:?}",
        out.output.message.content
    );
    let latest_turn_start = out.cache.prompt_tokens;
    history.push(out.output.message);
    history.push(ChatMessage::user(LONG_REPLY_FOLLOW_UP));
    (history, latest_turn_start)
}

/// Times the turn after a `reply_tokens`-long reply, replayed under the
/// published rendering and appended to under `KeepEmpty`.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn bench_long_reply(
    c: &mut Criterion,
    state: &mut MetalQwen35State,
    tokenizer: &BpeTokenizer,
    reply_tokens: usize,
) {
    let warm_cfg = bench_gen_cfg(reply_tokens);
    let timed_cfg = bench_gen_cfg(1);
    let slot_id = CrossTurnSlotId::DEFAULT;
    let label = format!("{reply_tokens}_reply_tokens");

    let mut group = c.benchmark_group("cross_turn_long_reply");
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(8));
    group.sample_size(10);

    let state_cell = std::cell::RefCell::new(state);
    let mut recorded = Vec::new();
    for (arm, history_reasoning) in [
        ("template_replay", ChatHistoryReasoning::Template),
        ("keep_empty_append", ChatHistoryReasoning::KeepEmpty),
    ] {
        let tokens = std::cell::Cell::new(None::<(PrefixReuseMode, usize, usize, usize)>);
        group.bench_function(BenchmarkId::new(arm, &label), |b| {
            b.iter_batched(
                || {
                    let mut state = state_cell.borrow_mut();
                    warm_long_reply(
                        &mut state,
                        tokenizer,
                        &warm_cfg,
                        slot_id,
                        history_reasoning,
                        arm,
                    )
                },
                |(history, latest_turn_start)| {
                    let mut state = state_cell.borrow_mut();
                    let out = state
                        .chat_completion_streaming_with_prefix_cache(
                            slot_id,
                            &history,
                            tokenizer,
                            &timed_cfg,
                            |_delta, _id| true,
                        )
                        .expect("turn after the long reply must succeed");
                    let expected_mode = match history_reasoning {
                        ChatHistoryReasoning::Template => PrefixReuseMode::ReplayFromCheckpoint {
                            checkpoint_len: latest_turn_start,
                        },
                        ChatHistoryReasoning::KeepEmpty | ChatHistoryReasoning::RestoreEmpty => {
                            PrefixReuseMode::ExactAppend
                        }
                    };
                    require_arm(
                        arm,
                        out.cache.mode,
                        expected_mode,
                        out.output.completion_tokens,
                    );
                    tokens.set(Some((
                        out.cache.mode,
                        out.cache.prompt_tokens,
                        out.cache.reused_tokens,
                        out.cache.prefetched_tokens,
                    )));
                    out
                },
                BatchSize::SmallInput,
            );
        });
        recorded.push((arm, tokens.get()));
    }
    group.finish();
    state_cell
        .into_inner()
        .set_chat_history_reasoning(ChatHistoryReasoning::Template);

    for (arm, tokens) in recorded {
        if let Some((mode, prompt, reused, prefilled)) = tokens {
            println!(
                "TOKENS cross_turn_long_reply/{arm}/{label} {mode:?} prompt={prompt} \
                 reused={reused} prefilled={prefilled}"
            );
        }
    }
}

/// The previous-reply lengths `cross_turn_fixed_reply` times beside its
/// 1-token base.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
const FIXED_REPLY_TOKENS: [usize; 2] = [256, 1024];

/// A reply of `tokens` tokens: one word repeated, one token per word. The
/// time to prefill a token does not depend on which token it is, so the reply
/// need not read as an answer; the prefill count checks its length.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn fixed_reply(tokens: usize) -> String {
    let mut reply = String::from("word");
    for _ in 1..tokens {
        reply.push_str(" word");
    }
    reply
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn median_ms(times: &[Duration]) -> Option<f64> {
    let mut ms: Vec<f64> = times.iter().map(|t| t.as_secs_f64() * 1e3).collect();
    ms.sort_by(f64::total_cmp);
    ms.get(ms.len() / 2).copied()
}

/// Leaves the slot holding one long-answer turn that decoded a single token,
/// with a checkpoint at its turn start, and returns that turn start: the
/// turn's prompt length, where its reply begins.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn warm_fixed_reply(
    state: &mut MetalQwen35State,
    tokenizer: &BpeTokenizer,
    gen_cfg: &GenerateConfig,
    slot_id: CrossTurnSlotId,
) -> usize {
    state.reset_state();
    state.clear_cross_turn_prefix_cache();
    state.set_chat_history_reasoning(ChatHistoryReasoning::Template);
    let history = vec![
        ChatMessage::system(SYSTEM_PROMPT),
        ChatMessage::user(LONG_REPLY_REQUEST),
    ];
    let out = state
        .chat_completion_streaming_with_prefix_cache(
            slot_id,
            &history,
            tokenizer,
            gen_cfg,
            |_delta, _id| true,
        )
        .expect("fixed-reply setup turn must succeed");
    out.cache.prompt_tokens
}

/// Samples per arm of `cross_turn_fixed_reply`. After its warm-up rounds,
/// Criterion runs one round of timed calls per sample, so the last this many
/// rounds are the measured ones.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
const FIXED_REPLY_SAMPLES: usize = 10;

/// Times the turn after a fixed reply of each length, replayed from the
/// previous turn start, and prints the time per reply token.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn bench_fixed_reply(c: &mut Criterion, state: &mut MetalQwen35State, tokenizer: &BpeTokenizer) {
    let gen_cfg = bench_gen_cfg(1);
    let slot_id = CrossTurnSlotId::DEFAULT;

    let mut group = c.benchmark_group("cross_turn_fixed_reply");
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(8));
    group.sample_size(FIXED_REPLY_SAMPLES);
    // `--quick` runs no warm-up and keeps only its last two rounds as samples.
    let kept_rounds = if std::env::args().any(|arg| arg == "--quick") {
        2
    } else {
        FIXED_REPLY_SAMPLES
    };

    let state_cell = std::cell::RefCell::new(state);
    let mut recorded = Vec::new();
    for reply_tokens in std::iter::once(1).chain(FIXED_REPLY_TOKENS) {
        let label = format!("{reply_tokens}_reply_tokens");
        let history = vec![
            ChatMessage::system(SYSTEM_PROMPT),
            ChatMessage::user(LONG_REPLY_REQUEST),
            ChatMessage::assistant(fixed_reply(reply_tokens)),
            ChatMessage::user(LONG_REPLY_FOLLOW_UP),
        ];
        let prefilled = std::cell::Cell::new(None::<usize>);
        let rounds = std::cell::RefCell::new(Vec::<Vec<Duration>>::new());
        group.bench_function(BenchmarkId::new("template_replay", &label), |b| {
            rounds.borrow_mut().push(Vec::new());
            b.iter_batched(
                || {
                    let mut state = state_cell.borrow_mut();
                    warm_fixed_reply(&mut state, tokenizer, &gen_cfg, slot_id)
                },
                |latest_turn_start| {
                    let mut state = state_cell.borrow_mut();
                    let started = std::time::Instant::now();
                    let out = state
                        .chat_completion_streaming_with_prefix_cache(
                            slot_id,
                            &history,
                            tokenizer,
                            &gen_cfg,
                            |_delta, _id| true,
                        )
                        .expect("turn after the fixed reply must succeed");
                    let elapsed = started.elapsed();
                    if let Some(round) = rounds.borrow_mut().last_mut() {
                        round.push(elapsed);
                    }
                    require_arm(
                        "template_replay",
                        out.cache.mode,
                        PrefixReuseMode::ReplayFromCheckpoint {
                            checkpoint_len: latest_turn_start,
                        },
                        out.output.completion_tokens,
                    );
                    prefilled.set(Some(out.cache.prefetched_tokens));
                    out
                },
                // One setup before each timed call. A batch runs every setup
                // before its first call, so each later call in it would start
                // from the previous timed turn's cache, not the setup's checkpoint.
                BatchSize::PerIteration,
            );
        });
        let rounds = rounds.into_inner();
        let measured = rounds[rounds.len().saturating_sub(kept_rounds)..].concat();
        recorded.push((
            reply_tokens,
            prefilled.get(),
            measured.len(),
            median_ms(&measured),
        ));
    }
    group.finish();

    // A filtered run times only some arms; print what both sides of a line hold.
    let Some(&(base_tokens, Some(base_prefilled), base_calls, Some(base_ms))) = recorded.first()
    else {
        return;
    };
    for &(reply_tokens, prefilled, calls, ms) in &recorded[1..] {
        let (Some(prefilled), Some(ms)) = (prefilled, ms) else {
            continue;
        };
        let extra = reply_tokens - base_tokens;
        assert_eq!(
            prefilled,
            base_prefilled + extra,
            "cross_turn_fixed_reply: a {reply_tokens}-token reply must prefill exactly \
             {extra} tokens more than the {base_tokens}-token base"
        );
        println!(
            "PER_TOKEN cross_turn_fixed_reply/{reply_tokens}_reply_tokens prefilled={prefilled} \
             base_prefilled={base_prefilled} calls={calls} base_calls={base_calls} \
             median_ms={ms:.3} base_median_ms={base_ms:.3} ms_per_reply_token={:.4}",
            (ms - base_ms) / extra as f64
        );
    }
}

/// A first request as a chat client renders it with reasoning off: the empty
/// reasoning block follows the assistant opener, so the prompt runs on past the
/// turn checkpoint and is prefilled in two segments.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn closed_reasoning_prompt() -> String {
    format!(
        "<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n\
         <|im_start|>user\n{}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n\n",
        USER_TURNS[0]
    )
}

/// Times a cold request whose prompt continues after the assistant opener, up
/// to its first token.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn bench_cold_reasoning_frame(
    c: &mut Criterion,
    state: &mut MetalQwen35State,
    tokenizer: &BpeTokenizer,
) {
    let gen_cfg = bench_gen_cfg(1);
    let slot_id = CrossTurnSlotId::DEFAULT;
    let prompt = closed_reasoning_prompt();
    let prompt_tokens = std::cell::Cell::new(None::<usize>);

    let mut group = c.benchmark_group("cross_turn_cold_reasoning_frame");
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(8));
    group.sample_size(20);
    let state_cell = std::cell::RefCell::new(state);
    group.bench_function("first_token", |b| {
        b.iter_batched(
            || {
                let mut state = state_cell.borrow_mut();
                state.reset_state();
                state.clear_cross_turn_prefix_cache();
            },
            |()| {
                let out = state_cell
                    .borrow_mut()
                    .generate_streaming_with_prefix_cache(
                        slot_id,
                        &prompt,
                        tokenizer,
                        &gen_cfg,
                        |_delta, _id| true,
                    )
                    .expect("cold request must succeed");
                require_arm(
                    "first_token",
                    out.cache.mode,
                    PrefixReuseMode::FullRefill,
                    out.output.generated_tokens,
                );
                prompt_tokens.set(Some(out.cache.prompt_tokens));
                out
            },
            BatchSize::PerIteration,
        );
    });
    group.finish();

    if let Some(prompt) = prompt_tokens.get() {
        println!("TOKENS cross_turn_cold_reasoning_frame/first_token prompt={prompt}");
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn bench_prefill_rows(c: &mut Criterion, state: &mut MetalQwen35State, vocab: usize) {
    let mut group = c.benchmark_group("prefill_rows");
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(8));
    group.sample_size(20);
    let ids: Vec<u32> = (1000..2024).collect();
    for rows in [33, 40, 41, 48, 49, 63, 64, 65, 82, 128, 1024] {
        group.throughput(criterion::Throughput::Elements(rows as u64));
        group.bench_function(BenchmarkId::new("forward_prefill", rows), |b| {
            b.iter_custom(|iters| {
                let mut elapsed = Duration::ZERO;
                for _ in 0..iters {
                    state.reset_state();
                    let start = std::time::Instant::now();
                    let logits = state
                        .try_forward_prefill(&ids[..rows])
                        .expect("prefill_rows");
                    elapsed += start.elapsed();
                    assert_eq!(logits.len(), vocab);
                    assert!(logits.iter().all(|x| x.is_finite()));
                }
                elapsed
            });
        });
    }
    group.finish();
}

fn bench_cross_turn_prefix_cache(c: &mut Criterion) {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        eprintln!("SKIP: cross_turn_prefix_cache bench requires macOS + metal-gpu feature");
        let _ = c;
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        let (mut state, tokenizer, vocab) =
            load_state_and_tokenizer().expect("cross-turn model and tokenizer");

        bench_depth(c, &mut state, &tokenizer, 2, "2_prior_turns");
        bench_depth(c, &mut state, &tokenizer, 8, "8_prior_turns");
        bench_long_reply(c, &mut state, &tokenizer, 64);
        bench_long_reply(c, &mut state, &tokenizer, 256);
        bench_fixed_reply(c, &mut state, &tokenizer);
        bench_cold_reasoning_frame(c, &mut state, &tokenizer);
        bench_prefill_rows(c, &mut state, vocab);
    }
}

fn bench_locked_cross_turn_prefix_cache(c: &mut Criterion) {
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();

    bench_cross_turn_prefix_cache(c);
}

criterion_group!(benches, bench_locked_cross_turn_prefix_cache);
criterion_main!(benches);
