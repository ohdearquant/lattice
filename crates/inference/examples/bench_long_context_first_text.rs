//! Time to first visible text on a loaded Qwen3.5 0.8B Q4 model.
//!
//! Set LATTICE_MODEL_DIR to the Q4 directory and LATTICE_TOKENIZER_DIR to the
//! tokenizer directory. Run once per layout with BENCH_KV_F16=0 or 1.
//! Use cargo run --release -p lattice-inference --features metal-gpu,f16,serving-support
//! --example bench_long_context_first_text. The model and tokenizer stay loaded.
//!
//! The clock starts before ChatML rendering and encoding. The service's ID
//! entry point reports the first decoded delta, then the first nonblank text.
//! Neither includes HTTP, worker queues or time to load the model. Accept a run
//! only after CHECK passes for every arm and the final SUMMARY is present.
//!
//! To rotate three independent histories in one model, also enable
//! bench-internals and set BENCH_HISTORIES=3. Each history has its own KV
//! buffers and recurrent state. The queued series uses simultaneous arrival
//! times with FIFO execution through completion. Require all THREE_CHECK
//! lines and THREE_DONE. Memory figures cover history payload only.
//!
//! With bench-internals, use BENCH_PREFILL_PROOF=split or capture in separate
//! single-history runs before and after timing. It checks the observed path,
//! never selects it. Match the seven PROOF records and PROOF_DONE to the
//! timed run with the same binary, model, KV precision and settings.

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("bench_long_context_first_text requires macOS with Metal");
    std::process::exit(1);
}

#[cfg(target_os = "macos")]
fn main() {
    metal::run();
}

#[cfg(target_os = "macos")]
mod metal {
    use lattice_inference::forward::metal_qwen35::MetalQwen35State;
    use lattice_inference::kv_cache::{CrossTurnSlotId, PrefixReuseMode};
    use lattice_inference::model::qwen35_config::Qwen35Config;
    use lattice_inference::serving_support::{
        ChatHistoryReasoning, ChatPromptEncoder, ChatTemplateMarker, ChatTemplatePiece,
        format_chat_template_parts_pieces_with_history,
        metal_generate_streaming_with_prefix_cache_ids_traced,
    };
    use lattice_inference::{BpeTokenizer, GenerateConfig, GenerateOutput};
    use std::cell::Cell;
    use std::env;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    const WINDOW: usize = 16_384;
    const HISTORY: usize = 10_000;
    const REPLY: usize = 10;
    const EMPTY_BLOCK: usize = 4;
    const TRIALS: usize = 20;

    fn configure_kv() -> bool {
        use std::os::unix::process::CommandExt;
        use std::process::Command;

        let f16 = match env::var_os("BENCH_KV_F16").as_deref() {
            None => false,
            Some(value) if value == "0" => false,
            Some(value) if value == "1" => true,
            _ => panic!("BENCH_KV_F16 must be 0 or 1"),
        };
        let args: Vec<_> = env::args().skip(1).collect();
        let setting = env::var_os("LATTICE_KV_F16");
        if f16 && args == ["--configured-f16"] {
            assert_eq!(setting.as_deref(), Some(std::ffi::OsStr::new("1")));
            return true;
        }
        assert!(args.is_empty(), "unexpected arguments");
        assert!(
            setting.is_none(),
            "unset LATTICE_KV_F16 and select BENCH_KV_F16"
        );
        if f16 {
            // Re-exec before acquiring the lock so no live process environment is mutated.
            let error = Command::new(env::current_exe().expect("example path"))
                .arg("--configured-f16")
                .env("LATTICE_KV_F16", "1")
                .exec();
            panic!("starting with FP16 KV failed: {error}");
        }
        false
    }

    fn check_layout(state: &mut MetalQwen35State, f16: bool) -> &'static str {
        // The checkpoint charges actual Metal buffer lengths. Differencing
        // cancels the fixed recurrent state. Each row also owns one u32 ID.
        state.set_prompt_checkpoint_budget(64 << 20);
        let [short, long] = [16, 32].map(|n| {
            state.clear_prompt_checkpoints();
            assert!(
                state
                    .store_prompt_checkpoint(&[42; 32][..n])
                    .expect("probe")
            );
            state.prompt_checkpoint_stats().charged_bytes
        });
        // This store is only the probe above. The turns below resume from the
        // cross-turn cache, which keeps its own checkpoints under its own limit.
        state.set_prompt_checkpoint_budget(0);
        state.reset_state();
        assert_eq!(state.prompt_checkpoint_stats().charged_bytes, 0);
        // Keys and values, 512 wide, in each of the six full-attention layers.
        let bytes = 6 * 2 * 512 * if f16 { 2 } else { 4 };
        assert_eq!(
            long.checked_sub(short),
            Some(16 * (bytes + size_of::<u32>())),
            "unexpected KV geometry or layout"
        );
        let layout = if f16 { "fp16" } else { "fp32" };
        println!(
            "LAYOUT kv={layout} bytes_per_token={bytes} short={short} long={long} window={WINDOW}"
        );
        layout
    }

    #[derive(Clone, Copy)]
    enum Histories {
        Single,
        #[cfg(feature = "bench-internals")]
        Proof(&'static str),
        #[cfg(feature = "bench-internals")]
        Three,
    }

    pub(super) fn run() {
        assert!(
            !matches!(
                env::var("LATTICE_METAL_PATH_PROOF").as_deref(),
                Ok("1" | "true")
            ),
            "unset LATTICE_METAL_PATH_PROOF"
        );
        let histories = match env::var_os("BENCH_HISTORIES").as_deref() {
            None => Histories::Single,
            Some(value) if value == "1" => Histories::Single,
            #[cfg(feature = "bench-internals")]
            Some(value) if value == "3" => Histories::Three,
            _ => panic!("BENCH_HISTORIES must be 1 or, with bench-internals, 3"),
        };
        let histories = match env::var_os("BENCH_PREFILL_PROOF").as_deref() {
            None => histories,
            #[cfg(feature = "bench-internals")]
            Some(arm) if matches!(histories, Histories::Single) => match arm.to_str() {
                Some("split") => Histories::Proof("split"),
                Some("capture") => Histories::Proof("capture"),
                _ => panic!("BENCH_PREFILL_PROOF must be split or capture"),
            },
            _ => panic!("BENCH_PREFILL_PROOF requires bench-internals and a single history"),
        };
        let f16 = configure_kv();
        let dir = PathBuf::from(env::var_os("LATTICE_MODEL_DIR").expect("Q4 model directory"));
        let path =
            PathBuf::from(env::var_os("LATTICE_TOKENIZER_DIR").expect("tokenizer directory"))
                .join("tokenizer.json");
        let tokenizer = BpeTokenizer::from_tokenizer_json(&path)
            .expect("tokenizer")
            .with_max_seq_len(WINDOW);
        let config = Qwen35Config::from_model_dir(&dir).expect("model config");
        assert_eq!((config.hidden_size, config.num_hidden_layers), (1024, 24));
        assert_eq!(config.num_full_attention_layers(), 6);
        assert_eq!(config.num_key_value_heads * config.head_dim, 512);
        let _gpu_lock = lattice_inference::measurement::gpu_test_lock();
        let state = MetalQwen35State::from_q4_dir(&dir, &path, &config, WINDOW).expect("Q4 state");
        assert_eq!(state.max_context(), WINDOW);
        measure_turns(state, &tokenizer, f16, histories);
    }

    #[derive(Clone)]
    struct Prompt {
        turns: Vec<(&'static str, String)>,
        history: ChatHistoryReasoning,
    }

    impl Prompt {
        fn encode(&self, tokenizer: &BpeTokenizer) -> Vec<u32> {
            let mut pieces = format_chat_template_parts_pieces_with_history(
                self.turns.iter().map(|(role, text)| (*role, text.as_str())),
                self.history,
            );
            // Match the serving frame with reasoning disabled. Piece encoding
            // keeps role markers distinct from user text and never truncates.
            pieces.extend([
                ChatTemplatePiece::Marker(ChatTemplateMarker::ThinkOpen),
                ChatTemplatePiece::Text("\n\n".into()),
                ChatTemplatePiece::Marker(ChatTemplateMarker::ThinkClose),
                ChatTemplatePiece::Text("\n\n".into()),
            ]);
            ChatPromptEncoder::new(tokenizer)
                .encode(&pieces)
                .expect("ChatML")
        }

        fn user(mut self, tokenizer: &BpeTokenizer, target: usize, question: &str) -> Self {
            self.turns.push(("user", question.to_owned()));
            let room = target
                .checked_sub(self.encode(tokenizer).len())
                .expect("turn too long");
            let encoder = ChatPromptEncoder::new(tokenizer);
            let mut log = String::new();
            let mut available = room;
            for index in 0..room {
                let line = format!(
                    "Build {index:04} passed all tests on Linux and macOS. The release artifact is ready.\n"
                );
                let len = encoder.text_ids(&line).len();
                if len > available {
                    break;
                }
                log.push_str(&line);
                available -= len;
            }
            let input = &mut self.turns.last_mut().expect("user turn").1;
            if available >= 2 {
                log.push_str("Status");
                log.push_str(&" ok".repeat(available - 2));
                log.push('\n');
            }
            *input = format!(
                "{log}{question}{}",
                if available == 1 { " Please" } else { "" }
            );
            assert_eq!(self.encode(tokenizer).len(), target, "rendered token count");
            self
        }
    }

    struct Timing {
        reused: usize,
        encode: Duration,
        start_prefill: Duration,
        end_prefill: Duration,
        first_delta: Duration,
        first_text: Duration,
    }

    struct Probe<'a, S> {
        state: S,
        tokenizer: &'a BpeTokenizer,
        layout: &'static str,
        config: GenerateConfig,
    }

    enum Visit<'a> {
        Single(&'a mut MetalQwen35State),
        #[cfg(feature = "bench-internals")]
        Three(lattice_inference::forward::metal_qwen35::bench_support::HistoryVisit<'a>),
    }

    fn timed(
        visit: Visit<'_>,
        slot: CrossTurnSlotId,
        prompt: &Prompt,
        mode: PrefixReuseMode,
        tokenizer: &BpeTokenizer,
        config: &GenerateConfig,
        start: Instant,
    ) -> (GenerateOutput, Timing) {
        // Qwen uses the driver's two cancellation polls bracketing
        // prefill. Reject a changed schedule before reporting timings.
        let polls = Cell::new(0);
        let mut bounds = [Duration::ZERO; 2];
        let mut delta = None;
        let mut visible = None;
        let ids = prompt.encode(tokenizer);
        let len = ids.len();
        let encode = start.elapsed();
        let emit = |text: &str, id: u32| {
            if visible.is_none() && !text.is_empty() {
                let time = start.elapsed();
                delta.get_or_insert((time, id, polls.get()));
                if !text.trim().is_empty() {
                    visible = Some(time);
                }
            }
            true
        };
        let cancelled = || {
            if let Some(time) = bounds.get_mut(polls.get()) {
                *time = start.elapsed();
            }
            polls.set(polls.get() + 1);
            false
        };
        let result = match visit {
            Visit::Single(state) => metal_generate_streaming_with_prefix_cache_ids_traced(
                state, slot, ids, tokenizer, config, emit, cancelled,
            )
            .map(|(result, _)| result),
            #[cfg(feature = "bench-internals")]
            Visit::Three(visit) => visit.generate(slot, ids, tokenizer, config, emit, cancelled),
        }
        .expect("generation");
        let output = result.output;
        let cache = result.cache;
        let (first_delta, id, before_delta) = delta.expect("no decoded delta");
        assert_eq!(before_delta, 2, "first delta must come from the first ID");
        assert_eq!(output.token_ids.first(), Some(&id));
        assert_eq!(output.generated_tokens, output.token_ids.len());
        assert_eq!(cache.slot_id, slot);
        assert_eq!(cache.mode, mode, "slot {slot:?}, {len} IDs");
        let reused = match mode {
            PrefixReuseMode::FullRefill => 0,
            PrefixReuseMode::ExactAppend => HISTORY,
            PrefixReuseMode::ReplayFromCheckpoint { checkpoint_len } => checkpoint_len,
            _ => panic!("unknown reuse mode"),
        };
        assert_eq!(cache.prompt_tokens, len);
        assert_eq!(output.prompt_tokens, len);
        assert_eq!(cache.reused_tokens, reused);
        assert_eq!(cache.prefetched_tokens, len - reused);
        let timing = Timing {
            reused,
            encode,
            start_prefill: bounds[0],
            end_prefill: bounds[1],
            first_delta,
            first_text: visible.expect("no visible text"),
        };
        (output, timing)
    }

    impl Probe<'_, &mut MetalQwen35State> {
        fn trial(
            &mut self,
            histories: Histories,
            prompt: &Prompt,
            mode: PrefixReuseMode,
            label: &str,
            sample: usize,
            #[cfg(feature = "bench-internals")] matrix_for_60: bool,
        ) -> GenerateOutput {
            match histories {
                Histories::Single => self.turn(prompt, mode, label, sample),
                #[cfg(feature = "bench-internals")]
                Histories::Three => unreachable!(),
                #[cfg(feature = "bench-internals")]
                Histories::Proof(arm) => {
                    assert_eq!(sample, 0);
                    self.state.reset_path_proof_counters();
                    let output = self.turn(prompt, mode, label, 0);
                    let proof = self.state.path_proof_snapshot();
                    let followup = mode != replay(HISTORY);
                    let kv = if followup && arm == "split" { 12 } else { 6 };
                    let attention = if followup && matrix_for_60 && arm == "capture" {
                        11
                    } else {
                        kv
                    };
                    assert_eq!(proof.kv_f16, self.layout == "fp16");
                    assert_eq!(proof.prefill_kv_batch, kv, "{label} KV");
                    assert_eq!(proof.prefill_attn_batched, attention, "{label} attention");
                    println!(
                        "PROOF case={label} arm={arm} kv={} prompt={} kv_batch={} attn={} ids={:?}",
                        self.layout,
                        output.prompt_tokens,
                        proof.prefill_kv_batch,
                        proof.prefill_attn_batched,
                        output.token_ids
                    );
                    output
                }
            }
        }

        fn turn(
            &mut self,
            prompt: &Prompt,
            mode: PrefixReuseMode,
            label: &str,
            sample: usize,
        ) -> GenerateOutput {
            if mode == PrefixReuseMode::FullRefill {
                self.state.clear_cross_turn_prefix_cache();
                self.state.reset_state();
            }
            let (output, timing) = timed(
                Visit::Single(self.state),
                CrossTurnSlotId::DEFAULT,
                prompt,
                mode,
                self.tokenizer,
                &self.config,
                Instant::now(),
            );
            if sample != 0 {
                timing.report(self.layout, label, sample, &output);
            }
            output
        }
    }

    impl Timing {
        fn report(&self, kv: &str, case: &str, n: usize, output: &GenerateOutput) {
            let ms = |time: Duration| time.as_secs_f64() * 1e3;
            let prompt = output.prompt_tokens;
            let reused = self.reused;
            println!(
                "FIRST_TEXT case={case} kv={kv} n={n} prompt={prompt} reused={reused} prefilled={} \
                encode_ms={:.6} restore_ms={:.6} prefill_ms={:.6} first_step_ms={:.6} \
                delta_ms={:.6} ttft_ms={:.6} ids={:?}",
                prompt - reused,
                ms(self.encode),
                ms(self.start_prefill - self.encode),
                ms(self.end_prefill - self.start_prefill),
                ms(self.first_text - self.end_prefill),
                ms(self.first_delta),
                ms(self.first_text),
                output.token_ids
            );
        }
    }

    fn same(expected: &GenerateOutput, output: &GenerateOutput, label: &str) {
        assert_eq!(output.prompt_tokens, expected.prompt_tokens, "{label}");
        assert_eq!(output.token_ids, expected.token_ids, "{label}");
        assert_eq!(output.text, expected.text, "{label}");
        assert_eq!(output.stopped, expected.stopped, "{label}");
        assert_eq!(output.stop_reason, expected.stop_reason, "{label}");
    }

    fn replay(prompt: usize) -> PrefixReuseMode {
        PrefixReuseMode::ReplayFromCheckpoint {
            checkpoint_len: prompt - EMPTY_BLOCK,
        }
    }

    fn measure_turns(
        mut state: MetalQwen35State,
        tokenizer: &BpeTokenizer,
        f16: bool,
        histories: Histories,
    ) {
        use PrefixReuseMode::{ExactAppend, FullRefill};

        let mut config = GenerateConfig::default();
        config.max_new_tokens = REPLY;
        config.temperature = 0.0;
        config.top_k = 1;
        config.top_p = 1.0;
        config.repetition_penalty = 1.0;
        config.seed = Some(7);
        config.enable_thinking = false;
        config.enable_mtp = Some(false);
        let (first, cold_trials, trials, matrix_for_60) = match histories {
            Histories::Single => (1, 3, TRIALS, false),
            #[cfg(feature = "bench-internals")]
            Histories::Three => return three::measure(state, tokenizer, f16, config),
            #[cfg(feature = "bench-internals")]
            Histories::Proof(_) => {
                let matrix =
                    lattice_inference::forward::metal_qwen35::bench_support::enable_path_proof(
                        &mut state,
                    );
                (0, 1, 0, matrix)
            }
        };
        let layout = check_layout(&mut state, f16);
        let mut probe = Probe {
            state: &mut state,
            tokenizer,
            layout,
            config,
        };
        let base = Prompt {
            turns: vec![(
                "system",
                "Follow the final instruction after the build log.".into(),
            )],
            history: ChatHistoryReasoning::Template,
        };
        let question = "List the numbers 1 through 200 separated by commas. Start with 1. Output just the list.";
        let repeat = base.clone().user(tokenizer, HISTORY, question);
        let cold = probe.turn(&repeat, FullRefill, "cold", first);
        for n in 2..=cold_trials {
            same(&cold, &probe.turn(&repeat, FullRefill, "cold", n), "cold");
        }
        for n in 0..=trials {
            same(
                &cold,
                &probe.trial(
                    histories,
                    &repeat,
                    replay(HISTORY),
                    "repeat",
                    n,
                    #[cfg(feature = "bench-internals")]
                    matrix_for_60,
                ),
                "repeat",
            );
        }
        if trials > 0 {
            println!("CHECK case=repeat kv={layout} matched={trials}");
        }

        let seed = base.user(tokenizer, HISTORY - REPLY, question);
        let prior = probe.turn(&seed, FullRefill, "history", first);
        assert_eq!(prior.token_ids.len(), REPLY);
        let mut represented = seed.encode(tokenizer);
        represented.extend_from_slice(&prior.token_ids);
        assert_eq!(represented.len(), HISTORY);
        let mut next = seed.clone();
        next.turns.push(("assistant", prior.text.clone()));
        next.history = ChatHistoryReasoning::RestoreEmpty;

        let mut checks = Vec::new();
        for addition in [16, 64, 256] {
            let append = next
                .clone()
                .user(tokenizer, HISTORY + addition, "Continue.");
            let ids = append.encode(tokenizer);
            assert!(
                ids.starts_with(&represented),
                "history failed to round-trip"
            );
            let mut template = append.clone();
            template.history = ChatHistoryReasoning::Template;
            let mut dropped = ids;
            dropped.drain(HISTORY - REPLY - EMPTY_BLOCK..HISTORY - REPLY);
            assert!(
                template.encode(tokenizer) == dropped,
                "template must drop only the empty block"
            );
            for (name, prompt, mode) in [
                ("append", append, ExactAppend),
                ("template", template, replay(HISTORY - REPLY)),
            ] {
                let label = format!("{name}_{addition}");
                // Recreate the same history from the retained opener before each
                // turn. Keep the reset out of the clock and verify every reply.
                let mut trial = |n| {
                    let restored = probe.turn(&seed, replay(HISTORY - REPLY), "restore_history", 0);
                    same(&prior, &restored, "history");
                    probe.trial(
                        histories,
                        &prompt,
                        mode,
                        &label,
                        n,
                        #[cfg(feature = "bench-internals")]
                        matrix_for_60,
                    )
                };
                let warm = trial(0);
                for n in 1..=trials {
                    same(&warm, &trial(n), &label);
                }
                checks.push((label, prompt, warm));
            }
        }

        if trials == 0 {
            println!(
                "PROOF_DONE kv={layout} history={HISTORY} matrix_for_60={matrix_for_60} cases={}",
                1 + checks.len()
            );
            return;
        }

        // Full refills replace the only live history. Defer them until all
        // timed turns are done so the history is cold-built just once.
        for (label, prompt, warm) in checks {
            let reference = probe.turn(&prompt, FullRefill, &format!("ref_{label}"), 1);
            same(&reference, &warm, &label);
            println!("CHECK case={label} kv={layout} matched={TRIALS}");
        }
        println!("SUMMARY kv={layout} history={HISTORY} cases=7 samples_per_case={TRIALS}");
    }

    #[cfg(feature = "bench-internals")]
    mod three {
        use super::*;
        use lattice_inference::forward::metal_qwen35::bench_support::ThreeHistories;

        const EXTRA: usize = 64;
        const CLIENTS: usize = 3;
        const BUDGET: u64 = 1536 << 20;

        fn slot(index: usize) -> CrossTurnSlotId {
            CrossTurnSlotId::new(101 + index as u64)
        }

        struct Sample {
            output: GenerateOutput,
            timing: Timing,
            queue: Duration,
            active: Duration,
        }

        impl Sample {
            fn report(&self, kv: &str, case: &str, n: usize, lane: usize) {
                let ms = |d: Duration| d.as_secs_f64() * 1e3;
                let t = &self.timing;
                println!(
                    "THREE_TEXT kv={kv} case={case} n={n} lane={lane} prompt={} reused={HISTORY} prefilled={EXTRA} \
            queue_ms={:.6} switch_ms={:.6} encode_ms={:.6} restore_ms={:.6} prefill_ms={:.6} \
            first_step_ms={:.6} delta_ms={:.6} ttft_ms={:.6} ids={:?}",
                    self.output.prompt_tokens,
                    ms(self.queue),
                    ms(self.active - self.queue),
                    ms(t.encode - self.active),
                    ms(t.start_prefill - t.encode),
                    ms(t.end_prefill - t.start_prefill),
                    ms(t.first_text - t.end_prefill),
                    ms(t.first_delta),
                    ms(t.first_text),
                    self.output.token_ids
                );
            }
        }

        impl Probe<'_, ThreeHistories> {
            fn turn(
                &mut self,
                lane: usize,
                prompt: &Prompt,
                mode: PrefixReuseMode,
                queued: Option<Instant>,
            ) -> Sample {
                let start = Instant::now();
                let arrived = queued.unwrap_or(start);
                let mut visit = self.state.visit(lane).expect("history");
                let active = arrived.elapsed();
                if mode == PrefixReuseMode::FullRefill {
                    visit.clear();
                }
                let (output, timing) = timed(
                    Visit::Three(visit),
                    slot(lane),
                    prompt,
                    mode,
                    self.tokenizer,
                    &self.config,
                    arrived,
                );
                Sample {
                    output,
                    timing,
                    queue: start.duration_since(arrived),
                    active,
                }
            }
        }

        struct Conversation {
            seed: Prompt,
            reply: GenerateOutput,
            follow_up: Prompt,
        }

        fn conversation(probe: &mut Probe<'_, ThreeHistories>, lane: usize) -> Conversation {
            let prompt = Prompt {
                turns: vec![(
                    "system",
                    format!(
                        "You work on project {}. Follow the final instruction after the build log.",
                        lane + 1
                    ),
                )],
                history: ChatHistoryReasoning::Template,
            };
            let question = format!(
                "List the numbers {} through 200 separated by commas. Start with {}. Output just the list.",
                lane + 1,
                lane + 1
            );
            let seed = prompt.user(probe.tokenizer, HISTORY - REPLY, &question);
            let reply = probe
                .turn(lane, &seed, PrefixReuseMode::FullRefill, None)
                .output;
            assert_eq!(reply.token_ids.len(), REPLY);
            let mut ids = seed.encode(probe.tokenizer);
            ids.extend_from_slice(&reply.token_ids);
            let mut next = seed.clone();
            next.turns.push(("assistant", reply.text.clone()));
            next.history = ChatHistoryReasoning::RestoreEmpty;
            let follow_up = next.user(probe.tokenizer, HISTORY + EXTRA, "Continue.");
            let prompt_ids = follow_up.encode(probe.tokenizer);
            assert_eq!(ids.len(), HISTORY);
            assert!(
                prompt_ids.starts_with(&ids),
                "history failed to round-trip for lane {lane}"
            );
            let visit = probe.state.visit(lane).expect("seed");
            let bytes = visit
                .retained(slot(lane), HISTORY, &[HISTORY - REPLY - EMPTY_BLOCK])
                .expect("seed checkpoint");
            let plan = |index, prompt: &[u32]| visit.plan(slot(index), probe.tokenizer, prompt);
            assert_eq!(plan(lane, &prompt_ids), PrefixReuseMode::ExactAppend);
            assert_eq!(
                plan((lane + 1) % CLIENTS, &prompt_ids),
                PrefixReuseMode::FullRefill
            );
            let mut altered = prompt_ids;
            altered[0] ^= 1;
            assert_eq!(plan(lane, &altered), PrefixReuseMode::FullRefill);
            println!(
                "THREE_SEED lane={lane} prompt={} snapshot_and_id_bytes={bytes} ids={:?}",
                reply.prompt_tokens, reply.token_ids
            );
            Conversation {
                seed,
                reply,
                follow_up,
            }
        }

        pub(super) fn measure(
            state: MetalQwen35State,
            tokenizer: &BpeTokenizer,
            f16: bool,
            config: GenerateConfig,
        ) {
            let layout = if f16 { "fp16" } else { "fp32" };
            let kv = WINDOW as u64 * if f16 { 12_288 } else { 24_576 };
            let gdn = 20_201_472;
            let hidden = 1024 * size_of::<f32>() as u64;
            let ids = (2 * WINDOW * size_of::<u32>()) as u64;
            // A terminal snapshot and three retained boundaries per client, plus
            // room for one in-flight turn to acquire two more snapshots before save.
            let upper = CLIENTS as u64 * (kv + 5 * gdn + hidden + ids) + 2 * gdn;
            assert!(upper <= BUDGET);
            let mut probe = Probe {
                state: ThreeHistories::new(state, kv, gdn).expect("history layout"),
                tokenizer,
                layout,
                config,
            };
            let lanes = [0, 1, 2];
            assert!(probe.state.visit(CLIENTS).is_none());
            for lane in lanes {
                assert_eq!(probe.state.visit(lane).expect("lane").layout(), (kv, gdn));
            }
            println!(
                "THREE_LAYOUT kv={layout} clients={CLIENTS} window={WINDOW} kv_each={kv} recurrent_each={gdn} upper={upper} budget={BUDGET}"
            );
            let conversations = lanes.map(|lane| conversation(&mut probe, lane));
            for lane in lanes {
                let other = (lane + 1) % CLIENTS;
                let foreign = conversations[other].follow_up.encode(tokenizer);
                assert_eq!(
                    probe
                        .state
                        .visit(lane)
                        .expect("lane")
                        .plan(slot(lane), tokenizer, &foreign),
                    PrefixReuseMode::FullRefill
                );
            }
            let mut baseline: [Option<GenerateOutput>; CLIENTS] = std::array::from_fn(|_| None);
            for case in ["rotating", "queued"] {
                for n in 0..=TRIALS {
                    for lane in lanes {
                        let chat = &conversations[lane];
                        let restored = probe.turn(lane, &chat.seed, replay(HISTORY - REPLY), None);
                        same(&chat.reply, &restored.output, "history");
                    }
                    // Only FIFO trials share an arrival time. Do no logging or
                    // reference runs between arrivals in a trial.
                    let arrival = (case == "queued").then(Instant::now);
                    let samples = lanes.map(|lane| {
                        probe.turn(
                            lane,
                            &conversations[lane].follow_up,
                            PrefixReuseMode::ExactAppend,
                            arrival,
                        )
                    });
                    let mut resident = 0;
                    for (lane, sample) in samples.into_iter().enumerate() {
                        assert_eq!(sample.output.prompt_tokens, HISTORY + EXTRA);
                        if let Some(original) = &baseline[lane] {
                            same(original, &sample.output, case);
                        } else {
                            baseline[lane] = Some(sample.output.clone());
                        }
                        if n > 0 {
                            sample.report(layout, case, n, lane);
                        }
                        let len = HISTORY + EXTRA + sample.output.generated_tokens;
                        let expected = [
                            HISTORY - REPLY - EMPTY_BLOCK,
                            HISTORY,
                            HISTORY + EXTRA - EMPTY_BLOCK,
                        ];
                        let bytes = probe
                            .state
                            .visit(lane)
                            .expect("lane")
                            .retained(slot(lane), len, &expected)
                            .expect("turn checkpoints");
                        resident += kv + gdn + hidden + bytes;
                    }
                    assert!(resident <= upper);
                    if n == 0 {
                        println!("THREE_RESIDENT kv={layout} case={case} retained={resident}");
                    }
                }
            }

            for lane in lanes {
                let reference = probe.turn(
                    lane,
                    &conversations[lane].follow_up,
                    PrefixReuseMode::FullRefill,
                    None,
                );
                same(
                    &reference.output,
                    baseline[lane].as_ref().unwrap(),
                    "refill",
                );
                println!(
                    "THREE_CHECK kv={layout} lane={lane} matched={} ids={:?}",
                    TRIALS * 2,
                    reference.output.token_ids
                );
            }
            println!(
                "THREE_DONE kv={layout} rotating={} queued={}",
                TRIALS * CLIENTS,
                TRIALS * CLIENTS
            );
        }
    }
}
