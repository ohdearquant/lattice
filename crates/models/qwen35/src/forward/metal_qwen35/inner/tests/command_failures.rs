use super::prefix_cache_disposition::metal_device_present;
use super::prefix_cache_route::patterned_model;
use super::speculative_route::{Head, mtp_state};
use super::*;
use crate::forward::metal_command::fault::Injection;
use crate::speculative::MtpTargetVerifier as _;
use lattice_compute::kv_cache::{CrossTurnSlotId, PrefixReuseMode};

const SLOT: CrossTurnSlotId = CrossTurnSlotId::DEFAULT;
const PROMPT: &[u32] = &[1, 3, 5, 7];

#[derive(PartialEq)]
struct Replay {
    text: String,
    ids: Vec<u32>,
    stop: Option<StopReason>,
    saved: Vec<u32>,
    kv: Vec<Vec<u8>>,
    gdn: Vec<Vec<u8>>,
    hidden: Vec<u32>,
}

fn replay(state: &mut MetalQwen35State) -> Replay {
    let prompt = if state.engine.has_moe_layer {
        &PROMPT[..1]
    } else {
        PROMPT
    };
    let mut delivered = Vec::new();
    let (turn, _) = state
        .generate_streaming_with_prefix_cache_ids_with_trace(
            SLOT,
            prompt.to_vec(),
            &single_char_vocab_tokenizer(),
            &cross_turn_test_gen_cfg(7, 3),
            |_, id| {
                delivered.push(id);
                true
            },
            || false,
        )
        .unwrap();
    assert_eq!(turn.cache.mode, PrefixReuseMode::FullRefill);
    assert_eq!(turn.cache.reused_tokens, 0);
    assert_eq!(turn.cache.prefetched_tokens, prompt.len());
    assert_eq!(delivered, turn.output.token_ids);
    assert_eq!(delivered.len(), 3);
    let cache = &state.session.kv_cache;
    let entry = state.cross_turn_prefix_cache.get(SLOT).unwrap();
    assert_eq!(cache.seq_len, prompt.len() + delivered.len());
    assert_eq!(cache.seq_len, entry.generic.represented_len);
    let row = cache.kv_dim * if state.use_kv_f16 { 2 } else { 4 };
    Replay {
        text: turn.output.text,
        ids: delivered,
        stop: turn.output.stop_reason,
        saved: entry.generic.token_ids.clone(),
        kv: cache
            .k_bufs
            .iter()
            .chain(&cache.v_bufs)
            .map(|b| snapshot_initialized_bytes(b, row * cache.seq_len))
            .collect(),
        gdn: snapshot_gdn_bytes(state),
        hidden: f32_bits(&state.session.last_pre_final_hidden),
    }
}

fn fresh(mtp: bool) -> (MetalQwen35State, Replay) {
    let (cfg, weights) = patterned_model();
    let make = || {
        let mut state = if mtp {
            mtp_state(&weights, &cfg, Head::Scrambled, 64)
        } else {
            MetalQwen35State::new(&weights, &cfg, 64).unwrap()
        };
        // Exercise intermediate and terminal commands with a short synthetic prompt.
        state.session.max_prefill = 2;
        if mtp {
            state.use_kv_f16 =
                matches!(std::env::var("LATTICE_KV_F16").as_deref(), Ok("1" | "true"));
        }
        state
    };
    (make(), replay(&mut make()))
}

fn recovered(state: &mut MetalQwen35State, clean: &Replay, site: &str) {
    let session = &state.session;
    assert!(!session.commands.failed());
    assert_eq!(session.position(), 0);
    assert_eq!(session.kv_cache.seq_len, 0);
    assert!(session.last_hidden_cursor.is_none());
    assert!(!session.final_hidden_captured.load(Ordering::Relaxed));
    assert!(!session.mtp_active && session.mtp_prefill_hidden.is_empty());
    assert!(session.mtp.as_ref().is_none_or(|m| m.cache.seq_len == 0));
    assert!(
        session
            .gdn_checkpoints
            .as_ref()
            .is_none_or(|p| p.active_base_seq_len.is_none()
                && p.valid_slots == 0
                && p.batch_repair_token.is_none()
                && p.mtp_base_seq_len.is_none())
    );
    assert!(state.cross_turn_prefix_cache.entry.is_none());
    assert!(state.scoring_prefix_ids().is_none());
    assert!(
        snapshot_gdn_bytes(state)
            .iter()
            .flatten()
            .all(|&byte| byte == 0)
    );
    assert!(replay(state) == *clean, "dirty replay after {site}");
    state.reset_state();
}

fn reject<T>(
    state: &mut MetalQwen35State,
    clean: &Replay,
    site: &'static str,
    nth: usize,
    op: impl FnOnce(&mut MetalQwen35State) -> CommandResult<T>,
) {
    let fault = Injection::at(site, nth);
    let Err(error) = op(state) else {
        panic!("a failed command escaped as success");
    };
    fault.check(0);
    assert!(error.to_string().contains(site), "{site}: {error}");
    recovered(state, clean, site);
}

#[test]
fn failed_prefix_cache_streams_never_save_the_faulting_boundary() {
    let _gpu = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    let (mut state, clean) = fresh(false);
    let cfg = cross_turn_test_gen_cfg(7, 3);
    for (site, nth, good) in [
        ("prefill.intermediate", 1, 0),
        ("prefill.output", 1, 0),
        // The first two ids are fed back for decoding. The third is the silent append.
        ("decode.output", 1, 1),
        ("decode.output", 2, 2),
        ("decode.output", 3, 3),
    ] {
        let mut delivered = Vec::new();
        reject(&mut state, &clean, site, nth, |s| {
            s.generate_streaming_with_prefix_cache_ids_with_trace(
                SLOT,
                PROMPT.to_vec(),
                &single_char_vocab_tokenizer(),
                &cfg,
                |_, id| {
                    delivered.push(id);
                    true
                },
                Injection::fired,
            )
        });
        assert_eq!(delivered, clean.ids[..good], "{site} #{nth}");
    }

    // Admission refusal retains the previous good entry. A failed exact append
    // mutates the shared live rows, so they must be discarded before the retry.
    let warm = replay(&mut state);
    assert!(state.try_forward_step(u32::MAX, warm.saved.len()).is_err());
    assert_eq!(
        state
            .cross_turn_prefix_cache
            .get(SLOT)
            .unwrap()
            .generic
            .token_ids,
        warm.saved
    );
    let mut extended = warm.saved;
    extended.extend([2, 4, 6, 8]);
    reject(&mut state, &clean, "prefill.intermediate", 1, |s| {
        s.generate_streaming_with_prefix_cache_ids_with_trace(
            SLOT,
            extended,
            &single_char_vocab_tokenizer(),
            &cfg,
            |_, _| panic!("failed append emitted"),
            || false,
        )
    });
}

#[test]
fn failures_cannot_install_a_prompt_or_scoring_checkpoint() {
    let _gpu = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    let (mut state, clean) = fresh(false);
    let tokenizer = single_char_vocab_tokenizer();
    state.set_prompt_checkpoint_budget(usize::MAX);
    assert!(state.store_prompt_checkpoint(&[0, 1]).unwrap());
    let kept = state.prompt_checkpoint_stats();
    for site in ["prefill.intermediate", "prefill.output"] {
        reject(&mut state, &clean, site, 1, |s| {
            s.store_prompt_checkpoint(PROMPT)
        });
        assert_eq!(state.prompt_checkpoint_stats(), kept);
        reject(&mut state, &clean, site, 1, |s| {
            s.prefill_scoring_prefix_with_cancel(PROMPT, &mut Injection::fired)
        });
        reject(&mut state, &clean, site, 1, |s| {
            s.score_option_letters_with_cancel(PROMPT, &[3, 8, 14, 30], &mut Injection::fired)
        });
        assert!(
            state
                .prefill_scoring_prefix_with_cancel(&[0, 1], &mut || false)
                .unwrap()
        );
        reject(&mut state, &clean, site, 1, |s| {
            s.score_option_letters_after_scoring_prefix_with_cancel(
                &[0, 1, 1, 3, 5, 7],
                &[3, 8, 14, 30],
                &mut Injection::fired,
            )
        });
        assert_eq!(state.prompt_checkpoint_stats(), kept);
    }
    let cfg = cross_turn_test_gen_cfg(7, 3);
    state
        .generate_streaming("abcdef", &tokenizer, &cfg, |_, _| true)
        .unwrap();
    assert_eq!(state.last_prompt_checkpoint_restore().unwrap().len, 2);
    assert_eq!(state.prompt_checkpoint_stats().restores, 1);
}

#[test]
fn profile_and_hidden_readbacks_stop_at_the_failed_buffer() {
    let _gpu = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    let (mut state, clean) = fresh(false);
    let last = 4 * state.engine.config.num_active_layers() + 1;
    for nth in [1, 2, 3, 4, last] {
        reject(&mut state, &clean, "decode.profile", nth, |s| {
            s.try_forward_step(1, 0)
        });
    }
    reject(&mut state, &clean, "decode.output", 1, |s| {
        s.forward_step_with_hidden(1, 0)
    });
    reject(&mut state, &clean, "prefill.output", 2, |s| {
        s.forward_prefill_all_logits(PROMPT)
    });
    reject(&mut state, &clean, "prefill.output", 1, |s| {
        s.forward_prefill_with_hidden(PROMPT)
    });
    reject(&mut state, &clean, "prefill.output", 1, |s| {
        s.embed_tokens(&PROMPT[..2], crate::model::qwen35::HiddenPooling::LastToken)
    });
    assert!(!state.session.capture_final_hidden);
    let mask = state.engine.config.layer_mask.clone();
    reject(&mut state, &clean, "decode.output", 2, |s| {
        s.score_layer_importance(&[PROMPT.to_vec()], 1)
    });
    assert_eq!(state.engine.config.layer_mask, mask);
}

#[test]
fn mtp_failures_return_errors_before_any_output_is_committed() {
    let _gpu = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    let (mut state, clean) = fresh(true);
    let tokenizer = single_char_vocab_tokenizer();
    let mut cfg = cross_turn_test_gen_cfg(7, 4);
    cfg.enable_mtp = Some(true);
    for (site, nth) in [
        ("prefill.mtp", 1),
        ("prefill.mtp", 2),
        ("prefill.output", 1),
        ("mtp.append", 2),
        ("mtp.body", 1),
        ("mtp.logits", 1),
    ] {
        reject(&mut state, &clean, site, nth, |s| {
            s.generate("abcd", &tokenizer, &cfg)
        });
    }
    reject(&mut state, &clean, "prefill.mtp", 2, |s| {
        s.score_option_letters_with_cancel(PROMPT, &[3, 8, 14, 30], &mut Injection::fired)
    });
    let logits = vec![0.0; state.engine.config.vocab_size];
    reject(&mut state, &clean, "verify.batch", 1, |s| {
        s.generate_greedy_mtp_batch_gemm_legacy(&logits, 0, &tokenizer, &cfg)
    });
}

#[test]
fn verifier_failure_never_commits_a_draft_or_permits_rollback() {
    let _gpu = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    let (mut state, clean) = fresh(true);
    for nth in [1, 2, 3] {
        reject(&mut state, &clean, "verify.save", nth, |s| {
            s.verify_tokens(&[1, 2], 0)
        });
    }
    reject(&mut state, &clean, "decode.output", 2, |s| {
        s.verify_tokens_with_hidden(&[1, 2], 0)
    });
    state.verify_tokens(&[1, 2], 0).unwrap();
    reject(&mut state, &clean, "verify.restore", 1, |s| {
        s.rollback_cache_to(1)
    });
    assert!(state.rollback_cache_to(1).is_err());
    for (site, nth) in [
        ("verify.save", 2),
        ("decode.output", 3),
        ("verify.restore", 1),
    ] {
        reject(
            &mut state,
            &clean,
            site,
            nth,
            super::mtp_verify::generic_round_under_fault,
        );
    }
    for (site, nth) in [
        ("verify.save", 1),
        ("draft.output", 1),
        ("verify.restore", 1),
        ("verify.save", 2),
    ] {
        reject(&mut state, &clean, site, nth, |s| {
            s.speculative_round(&mut SpeculativeMetrics::self_spec(), 1, 3, &|_| false)
        });
    }
}

#[test]
fn successful_later_command_cannot_mask_an_earlier_failure() {
    let _gpu = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    let (mut state, clean) = fresh(false);
    let fault = Injection::at("first", 1);
    let error = state
        .checked_commands(|s| {
            let submit = |site| {
                let cmd = s.engine.queue.new_command_buffer();
                cmd.new_blit_command_encoder().end_encoding();
                s.session.commands.submit(cmd, site)
            };
            let first = submit("first").unwrap_err();
            let second = submit("second");
            assert_eq!(first.to_string(), second.as_ref().unwrap_err().to_string());
            second
        })
        .unwrap_err();
    assert!(error.to_string().contains("first"));
    fault.check(1);
    recovered(&mut state, &clean, "first");
}

#[cfg(feature = "bench-internals")]
#[test]
fn prefill_instrumentation_stops_on_each_failed_split() {
    let _gpu = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    let (mut state, clean) = fresh(false);
    state.set_gdn_chunked(false);
    for site in ["isolate.input", "isolate.recurrence", "isolate.output"] {
        reject(&mut state, &clean, site, 1, |s| {
            s.forward_prefill_chunk_gdn_isolated(&PROMPT[..2], 0, &[])
        });
    }
    reject(&mut state, &clean, "prefill.group", 2, |s| {
        s.traced_prefill_for_test(&PROMPT[..2])
    });
}

#[test]
fn host_routing_never_reads_a_failed_norm() {
    let _gpu = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    let (mut cfg, mut weights) = patterned_model();
    let (moe, mut experts) = tiny_moe_prefill_fixture();
    cfg.num_experts = moe.num_experts;
    cfg.num_experts_per_tok = moe.num_experts_per_tok;
    cfg.moe_intermediate_size = moe.moe_intermediate_size;
    cfg.shared_expert_intermediate_size = moe.shared_expert_intermediate_size;
    weights.layers[0].1.ffn = experts.layers.remove(0).1.ffn;
    let make = || {
        let mut s = MetalQwen35State::new(&weights, &cfg, 64).unwrap();
        let MetalFfnWeights::Moe(moe) = &mut s.engine.layer_weights[0].1.ffn else {
            panic!("expected a routed GDN layer");
        };
        moe.device_route = None;
        s
    };
    let clean = replay(&mut make());
    let mut state = make();
    reject(&mut state, &clean, "decode.norm", 1, |s| {
        s.try_forward_step(1, 0)
    });
    reject(&mut state, &clean, "draft.norm", 1, |s| {
        s.forward_step_gdn_only(1, 0)
    });
}

#[test]
fn compatibility_wrappers_reset_before_panicking() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let _gpu = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    let (mut state, clean) = fresh(false);
    for site in ["decode.output", "prefill.output"] {
        let fault = Injection::at(site, 1);
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                if site == "decode.output" {
                    state.forward_step(1, 0)
                } else {
                    state.forward_prefill(PROMPT)
                }
            }))
            .is_err()
        );
        fault.check(0);
        recovered(&mut state, &clean, site);
    }
    #[cfg(feature = "bench-internals")]
    {
        let mut fixture = bench_support::LmHeadBenchFixture::new(state);
        fixture.prepare_hidden_for_bench(1, 0);
        let fault = Injection::at("bench.head", 1);
        assert!(
            catch_unwind(AssertUnwindSafe(
                || fixture.run_once(bench_support::LmHeadBenchRoute::Full)
            ))
            .is_err()
        );
        fault.check(0);
        recovered(&mut fixture.state, &clean, "bench.head");
    }
}

#[cfg(feature = "bench-internals")]
#[test]
fn standalone_sweep_returns_no_measurement_on_failure() {
    let _gpu = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    let (cfg, _) = tiny_hybrid_fixture();
    for site in ["bench.check", "bench.sweep"] {
        let fault = Injection::at(site, 1);
        let result = bench_support::decode_attention_partition_sweep(&cfg, 256, false, &[128], 1);
        fault.check(0);
        let Err(error) = result else {
            panic!("failed sweep returned timings");
        };
        assert!(error.contains(site), "{error}");
    }
}

#[test]
fn standalone_gemm_refuses_output_and_recovers() {
    let _gpu = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    // No-copy input and output each need a page-aligned region.
    fn page(values: &mut [f32]) -> &mut [f32] {
        let start = values.as_ptr().align_offset(16384);
        &mut values[start..start + 4096]
    }
    let mut a = vec![1.0; 8192];
    let mut b = vec![1.0; 8192];
    let mut c = vec![0.0; 8192];
    let mut gemm = || {
        crate::forward::metal_gemm::metal_matmul_bt(
            page(&mut a),
            page(&mut b),
            page(&mut c),
            64,
            64,
            64,
        )
    };
    let fault = Injection::at("gemm", 1);
    assert!(!gemm());
    fault.check(0);
    assert!(gemm());
    assert!(page(&mut c).iter().all(|&x| x == 64.0));
}
