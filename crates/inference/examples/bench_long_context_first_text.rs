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

    pub(super) fn run() {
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
        let mut state =
            MetalQwen35State::from_q4_dir(&dir, &path, &config, WINDOW).expect("Q4 state");
        assert_eq!(state.max_context(), WINDOW);
        measure_turns(&mut state, &tokenizer, f16);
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
        encode: Duration,
        start_prefill: Duration,
        end_prefill: Duration,
        first_delta: Duration,
        first_text: Duration,
    }

    struct Probe<'a> {
        state: &'a mut MetalQwen35State,
        tokenizer: &'a BpeTokenizer,
        layout: &'static str,
        config: GenerateConfig,
    }

    impl Probe<'_> {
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

            // Qwen uses the driver's two cancellation polls bracketing
            // prefill. Reject a changed schedule before reporting timings.
            let polls = Cell::new(0);
            let mut bounds = [Duration::ZERO; 2];
            let mut delta = None;
            let mut visible = None;
            let start = Instant::now();
            let ids = prompt.encode(self.tokenizer);
            let len = ids.len();
            let encode = start.elapsed();
            let (result, _) = metal_generate_streaming_with_prefix_cache_ids_traced(
                self.state,
                CrossTurnSlotId::DEFAULT,
                ids,
                self.tokenizer,
                &self.config,
                |text, id| {
                    if visible.is_none() && !text.is_empty() {
                        let time = start.elapsed();
                        delta.get_or_insert((time, id, polls.get()));
                        if !text.trim().is_empty() {
                            visible = Some(time);
                        }
                    }
                    true
                },
                || {
                    if let Some(time) = bounds.get_mut(polls.get()) {
                        *time = start.elapsed();
                    }
                    polls.set(polls.get() + 1);
                    false
                },
            )
            .expect("generation");
            let output = result.output;
            let cache = result.cache;
            let (first_delta, id, before_delta) = delta.expect("no decoded delta");
            assert_eq!(before_delta, 2, "first delta must come from the first ID");
            assert_eq!(output.token_ids.first(), Some(&id));
            assert_eq!(output.generated_tokens, output.token_ids.len());
            assert_eq!(cache.slot_id, CrossTurnSlotId::DEFAULT);
            assert_eq!(cache.mode, mode, "{label} sample {sample}");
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
                encode,
                start_prefill: bounds[0],
                end_prefill: bounds[1],
                first_delta,
                first_text: visible.expect("no visible text"),
            };
            if sample != 0 {
                timing.report(self.layout, label, sample, reused, &output);
            }
            output
        }
    }

    impl Timing {
        fn report(&self, kv: &str, case: &str, n: usize, reused: usize, output: &GenerateOutput) {
            let ms = |time: Duration| time.as_secs_f64() * 1e3;
            let prompt = output.prompt_tokens;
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

    fn measure_turns(state: &mut MetalQwen35State, tokenizer: &BpeTokenizer, f16: bool) {
        use PrefixReuseMode::{ExactAppend, FullRefill};

        let layout = check_layout(state, f16);
        let mut config = GenerateConfig::default();
        config.max_new_tokens = REPLY;
        config.temperature = 0.0;
        config.top_k = 1;
        config.top_p = 1.0;
        config.repetition_penalty = 1.0;
        config.seed = Some(7);
        config.enable_thinking = false;
        config.enable_mtp = Some(false);
        let mut probe = Probe {
            state,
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
        let cold = probe.turn(&repeat, FullRefill, "cold", 1);
        for n in 2..=3 {
            same(&cold, &probe.turn(&repeat, FullRefill, "cold", n), "cold");
        }
        for n in 0..=TRIALS {
            same(
                &cold,
                &probe.turn(&repeat, replay(HISTORY), "repeat", n),
                "repeat",
            );
        }
        println!("CHECK case=repeat kv={layout} matched={TRIALS}");

        let seed = base.user(tokenizer, HISTORY - REPLY, question);
        let prior = probe.turn(&seed, FullRefill, "history", 1);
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
                    probe.turn(&prompt, mode, &label, n)
                };
                let warm = trial(0);
                for n in 1..=TRIALS {
                    same(&warm, &trial(n), &label);
                }
                checks.push((label, prompt, warm));
            }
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
}
