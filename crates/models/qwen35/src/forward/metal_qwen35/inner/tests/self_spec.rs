//! GDN-first self-speculative decoding.

use super::*;
// -----------------------------------------------------------------------
// GDN-first self-speculative decoding tests
// -----------------------------------------------------------------------

#[test]
fn self_spec_round_respects_room_and_returns_next_at_committed_boundary() {
    let _gpu = gpu_test_lock();
    Device::system_default().expect("Metal device required for self-spec room regression");
    with_self_spec_env(|| {
        let (cfg, mut weights) = tiny_hybrid_fixture();
        let hidden = cfg.hidden_size;
        let intermediate = cfg.intermediate_size;
        weights.embed_tokens.as_f32_mut().unwrap().fill(0.0);
        for token in 0..5 {
            weights.embed_tokens.as_f32_mut().unwrap()[token * hidden + token] = 1.0;
        }
        let crate::model::qwen35::FeedForwardWeights::Dense(ffn) = &mut weights.layers[0].1.ffn
        else {
            panic!("fixture requires a dense FFN");
        };
        for token in 0..5 {
            ffn.gate_proj.as_f32_mut().unwrap()[token * hidden + token] = 1.0;
            ffn.up_proj.as_f32_mut().unwrap()[token * hidden + token] = 1.0;
            ffn.down_proj.as_f32_mut().unwrap()[token * intermediate + token] = -0.01;
            ffn.down_proj.as_f32_mut().unwrap()[((token + 1) % 5) * intermediate + token] = 0.01;
        }

        for room in [1, 2] {
            let mut state = MetalQwen35State::new(&weights, &cfg, 16)
                .expect("self-spec fixture must construct");
            let mut reference = MetalQwen35State::new(&weights, &cfg, 16)
                .expect("reference fixture must construct");
            assert!(state.session.gdn_checkpoint_tokens.is_some());
            let pos = state.session.kv_cache.seq_len;
            let mut reference_tokens = Vec::new();
            let mut reference_next = Vec::new();
            let mut token = 0;
            for position in 0..=SELF_SPEC_MAX_DRAFT {
                reference_tokens.push(token);
                let logits = reference
                    .try_forward_step(token, position)
                    .expect("reference forward");
                token = crate::sampling::argmax_f32_first_wins(&logits);
                reference_next.push(token);
            }
            assert_eq!(reference_tokens, [0, 1, 2, 3, 4]);
            assert_ne!(
                reference_next[room - 1],
                reference_next[SELF_SPEC_MAX_DRAFT]
            );

            let mut metrics = SpeculativeMetrics::self_spec();
            let round = state.speculative_round(&mut metrics, 0, room, &|_| false);
            let SpeculativeMetrics::SelfSpec(metrics) = metrics else {
                panic!("self-spec route required");
            };
            assert_eq!(metrics.verify_calls, 1, "real verification must run");
            assert_eq!(metrics.draft_forwards, SELF_SPEC_MAX_DRAFT);
            assert_eq!(metrics.fallback_tokens, 0);
            assert_eq!(metrics.accepted_extra_tokens, room - 1);
            assert_eq!(round.committed, reference_tokens[..room]);
            assert_eq!(state.session.kv_cache.seq_len, pos + round.committed.len());
            assert_eq!(round.next, Some(reference_next[room - 1]));
            assert!(!round.cache_full);
            eprintln!("[SELF_SPEC_ROOM_VERIFIED] room={room}");
        }
    });
}

#[test]
fn self_spec_accepted_stop_restores_committed_kv_and_gdn_state() {
    use crate::speculative::MtpTargetVerifier as _;

    let _gpu = gpu_test_lock();
    Device::system_default().expect("Metal device required for accepted-stop witness");
    with_self_spec_env(|| {
        let (cfg, mut weights) = tiny_hybrid_fixture();
        let hidden = cfg.hidden_size;
        let intermediate = cfg.intermediate_size;
        weights.embed_tokens.as_f32_mut().unwrap().fill(0.0);
        for token in 0..5 {
            weights.embed_tokens.as_f32_mut().unwrap()[token * hidden + token] = 1.0;
        }
        let crate::model::qwen35::FeedForwardWeights::Dense(ffn) = &mut weights.layers[0].1.ffn
        else {
            panic!("fixture requires a dense FFN");
        };
        for token in 0..5 {
            ffn.gate_proj.as_f32_mut().unwrap()[token * hidden + token] = 1.0;
            ffn.up_proj.as_f32_mut().unwrap()[token * hidden + token] = 1.0;
            ffn.down_proj.as_f32_mut().unwrap()[token * intermediate + token] = -0.01;
            ffn.down_proj.as_f32_mut().unwrap()[((token + 1) % 5) * intermediate + token] = 0.01;
        }
        let crate::model::qwen35::AttentionWeights::Full(full) = &mut weights.layers[3].0 else {
            panic!("fixture requires a full attention layer");
        };
        full.k_proj.as_f32_mut().unwrap()[0] = 1.0;
        full.v_proj.as_f32_mut().unwrap()[0] = 1.0;

        let mut state =
            MetalQwen35State::new(&weights, &cfg, 16).expect("self-spec fixture must construct");
        let mut reference =
            MetalQwen35State::new(&weights, &cfg, 16).expect("reference fixture must construct");
        assert!(state.session.gdn_checkpoint_tokens.is_some());
        state.try_forward_step(4, 0).expect("state prefill");
        reference.try_forward_step(4, 0).expect("reference prefill");
        let pos = state.session.kv_cache.seq_len;
        assert_eq!(pos, reference.session.kv_cache.seq_len);

        let mut seed = state.snapshot_gdn_states();
        assert!(!seed.is_empty());
        for (s, conv) in &mut seed {
            s.fill(0.5);
            for (i, value) in conv.iter_mut().enumerate() {
                *value = ((i % 7) + 1) as f32 * 0.125;
            }
        }
        state.restore_gdn_states(&seed);
        reference.restore_gdn_states(&seed);
        assert_eq!(state.snapshot_gdn_states(), seed);
        assert_eq!(reference.snapshot_gdn_states(), seed);

        let predict = |logits: &[f32]| crate::sampling::argmax_f32_first_wins(logits);
        let after_pending = reference
            .try_forward_step(0, pos)
            .expect("reference pending");
        assert_eq!(predict(&after_pending), 1);
        let after_accepted = reference
            .try_forward_step(1, pos + 1)
            .expect("reference accepted draft");
        assert_eq!(predict(&after_accepted), 2);
        let committed_gdn = reference.snapshot_gdn_states();
        let committed_kv = snapshot_kv_bytes(&reference);
        reference
            .try_forward_step(2, pos + 2)
            .expect("reference stop token");
        let overrun_gdn = reference.snapshot_gdn_states();
        assert_ne!(
            committed_gdn[0].0, overrun_gdn[0].0,
            "S must distinguish boundaries"
        );
        assert_ne!(
            committed_gdn[0].1, overrun_gdn[0].1,
            "conv must distinguish boundaries"
        );

        let mut metrics = SpeculativeMetrics::self_spec();
        let round = state.speculative_round(&mut metrics, 0, 3, &|id| id == 2);
        let SpeculativeMetrics::SelfSpec(metrics) = metrics else {
            panic!("self-spec route required");
        };
        assert_eq!(metrics.verify_calls, 1, "real verification must run");
        assert_eq!(metrics.draft_forwards, 2);
        assert_eq!(metrics.fallback_tokens, 0);
        assert_eq!(metrics.accepted_extra_tokens, 1);
        assert_eq!(metrics.rounds, 0, "accepted stop is not a continuing round");
        assert_eq!(round.committed, [0, 1]);
        assert_eq!(round.next, Some(2));
        assert!(!round.cache_full);
        let actual_gdn = state.snapshot_gdn_states();
        eprintln!(
            "[SELF_SPEC_STOP_WITNESS] verified accepted draft then EOS; S_prefix={} conv_prefix={} S_overrun={} conv_overrun={}",
            actual_gdn[0].0 == committed_gdn[0].0,
            actual_gdn[0].1 == committed_gdn[0].1,
            actual_gdn[0].0 == overrun_gdn[0].0,
            actual_gdn[0].1 == overrun_gdn[0].1,
        );

        assert_eq!(state.session.kv_cache.seq_len, pos + round.committed.len());
        let actual_kv = snapshot_kv_bytes(&state);
        assert_eq!(actual_kv.len(), committed_kv.len());
        assert!(!actual_kv.is_empty());
        for (actual, expected) in actual_kv.iter().zip(&committed_kv) {
            assert_eq!(actual.len(), expected.len());
            assert_eq!(actual.len() % state.session.kv_cache.max_cache_len, 0);
            let row_bytes = actual.len() / state.session.kv_cache.max_cache_len;
            let used_bytes = row_bytes * (pos + round.committed.len());
            assert_eq!(&actual[..used_bytes], &expected[..used_bytes]);
            assert!(expected[..used_bytes].iter().any(|&byte| byte != 0));
        }
        assert_eq!(actual_gdn, committed_gdn);
        eprintln!("[SELF_SPEC_STOP_STATE_FIXED] committed boundary restored");
    });
}

const OPTION_PROMPT: [u32; 5] = [4, 9, 13, 20, 11];
const OPTION_LETTERS: [u32; 4] = [3, 8, 14, 30];
const OPTION_CACHE_LEN: usize = 16;

/// A state on `option_scoring_fixture`, or `None` when this host has no Metal device.
/// Callers hold `gpu_test_lock()` before calling.
fn option_scoring_state(context: &str) -> Option<MetalQwen35State> {
    let enforce = std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_some();
    let Some(_) = Device::system_default() else {
        eprintln!("[METAL_TEST_SKIP] context={context} reason=no_metal_device");
        assert!(
            !enforce,
            "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device present ({context})"
        );
        return None;
    };
    let (cfg, weights) = option_scoring_fixture();
    Some(
        MetalQwen35State::new(&weights, &cfg, OPTION_CACHE_LEN)
            .expect("option scoring fixture constructs"),
    )
}

/// Leave the state mid-session: one KV row written and a non-initial GDN state.
fn dirty_option_scoring_state(state: &mut MetalQwen35State) {
    use crate::speculative::MtpTargetVerifier as _;

    state.reset_state();
    state
        .try_forward_step(2, 0)
        .expect("step at the live cursor");
    let mut seeded = state.snapshot_gdn_states();
    seeded[0].0[0] = 1.0;
    seeded[0].1[0] = -1.0;
    state.restore_gdn_states(&seeded);
    assert_eq!(state.session.kv_cache.seq_len, 1);
    assert!(!state.gdn_state_is_initial());
}

#[test]
fn score_option_letters_logits_equal_try_forward_prefill_at_the_letters_bitwise() {
    let _gpu = gpu_test_lock();
    let Some(mut state) = option_scoring_state(
        "score_option_letters_logits_equal_try_forward_prefill_at_the_letters_bitwise",
    ) else {
        return;
    };

    state.reset_state();
    let full = state
        .try_forward_prefill(&OPTION_PROMPT)
        .expect("reference prefill");
    let expected = f32_bits(
        &OPTION_LETTERS
            .iter()
            .map(|&id| full[id as usize])
            .collect::<Vec<_>>(),
    );

    // The reference prefill left the session advanced, so the scorer has to reset it.
    let scores = state
        .score_option_letters(&OPTION_PROMPT, &OPTION_LETTERS)
        .expect("scores");
    assert_eq!(f32_bits(&scores.logits), expected);
    assert_eq!(
        scores,
        lattice_compute::option_scoring::option_scores_from_logits(&full, &OPTION_LETTERS)
            .expect("pure scoring of the reference row"),
        "probs and label_mass derive from the same row"
    );

    // The fixture can tell the letters apart and can tell the last position from the first.
    let mut sorted = expected.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        OPTION_LETTERS.len(),
        "letter logits must not tie"
    );
    state.reset_state();
    let first = state
        .try_forward_prefill(&OPTION_PROMPT[..1])
        .expect("one-token prefill");
    let at_first = f32_bits(
        &OPTION_LETTERS
            .iter()
            .map(|&id| first[id as usize])
            .collect::<Vec<_>>(),
    );
    assert_ne!(at_first, expected, "first-position read must differ");
}

#[test]
fn score_option_letters_logits_depend_on_earlier_prompt_tokens() {
    let _gpu = gpu_test_lock();
    let Some(mut state) =
        option_scoring_state("score_option_letters_logits_depend_on_earlier_prompt_tokens")
    else {
        return;
    };

    let mut other_prompt = OPTION_PROMPT;
    other_prompt[2] = 14;
    assert_eq!(other_prompt.last(), OPTION_PROMPT.last());
    let base = state
        .score_option_letters(&OPTION_PROMPT, &OPTION_LETTERS)
        .expect("scores");
    let changed = state
        .score_option_letters(&other_prompt, &OPTION_LETTERS)
        .expect("scores with a different earlier token");
    assert_ne!(
        f32_bits(&base.logits),
        f32_bits(&changed.logits),
        "letter logits must see the earlier prompt tokens"
    );
}

#[test]
fn score_option_letters_repeat_calls_are_bit_identical_from_any_session_state() {
    let _gpu = gpu_test_lock();
    let Some(mut state) = option_scoring_state(
        "score_option_letters_repeat_calls_are_bit_identical_from_any_session_state",
    ) else {
        return;
    };

    let fresh = state
        .score_option_letters(&OPTION_PROMPT, &OPTION_LETTERS)
        .expect("scores on a fresh session");
    let repeat = state
        .score_option_letters(&OPTION_PROMPT, &OPTION_LETTERS)
        .expect("scores on the session the first call left advanced");
    assert_eq!(f32_bits(&repeat.logits), f32_bits(&fresh.logits));
    assert_eq!(f32_bits(&repeat.probs), f32_bits(&fresh.probs));
    assert_eq!(repeat.label_mass.to_bits(), fresh.label_mass.to_bits());

    dirty_option_scoring_state(&mut state);
    let after_dirty = state
        .score_option_letters(&OPTION_PROMPT, &OPTION_LETTERS)
        .expect("scores on a mid-session state");
    assert_eq!(f32_bits(&after_dirty.logits), f32_bits(&fresh.logits));
    assert_eq!(f32_bits(&after_dirty.probs), f32_bits(&fresh.probs));
    assert_eq!(after_dirty.label_mass.to_bits(), fresh.label_mass.to_bits());

    let sum: f32 = fresh.probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6, "probs sum to {sum}");
    assert!((0.0..=1.0).contains(&fresh.label_mass));
}

#[test]
fn score_option_letters_refuses_before_resetting_or_dispatching() {
    let _gpu = gpu_test_lock();
    let Some(mut state) =
        option_scoring_state("score_option_letters_refuses_before_resetting_or_dispatching")
    else {
        return;
    };
    dirty_option_scoring_state(&mut state);
    let seq_len_before = state.session.kv_cache.seq_len;
    let kv_before = snapshot_kv_bytes(&state);
    let gdn_before = snapshot_gdn_bytes(&state);
    let vocab = state.engine.config.vocab_size as u32;
    let too_long = vec![1_u32; OPTION_CACHE_LEN + 1];
    let oov_prompt = [1_u32, vocab];

    let cases: [(&str, &[u32], &[u32]); 7] = [
        ("empty prompt", &[], &OPTION_LETTERS),
        ("no letters", &OPTION_PROMPT, &[]),
        ("letter id at vocab", &OPTION_PROMPT, &[3, vocab]),
        ("duplicate letter ids", &OPTION_PROMPT, &[3, 8, 3]),
        ("prompt token at vocab", &oov_prompt, &OPTION_LETTERS),
        ("prompt beyond capacity", &too_long, &OPTION_LETTERS),
        ("letter id far out of range", &OPTION_PROMPT, &[u32::MAX]),
    ];
    for (name, prompt, letters) in cases {
        match state.score_option_letters(prompt, letters) {
            Err(lattice_inference_core::InferenceError::InvalidInput(_)) => {}
            other => panic!("{name}: expected InvalidInput, got {other:?}"),
        }
        assert_eq!(state.session.kv_cache.seq_len, seq_len_before, "{name}");
        assert_eq!(snapshot_kv_bytes(&state), kv_before, "{name}");
        assert_eq!(snapshot_gdn_bytes(&state), gdn_before, "{name}");
    }

    // The capacity boundary itself is admitted.
    let at_capacity = vec![1_u32; OPTION_CACHE_LEN];
    state
        .score_option_letters(&at_capacity, &OPTION_LETTERS)
        .expect("a prompt of exactly the session capacity is valid");
}

/// A prefill chunk length that splits `OPTION_PROMPT` into chunks of `[2, 2, 1]`.
const OPTION_CHUNK: usize = 2;

#[test]
fn score_option_letters_with_cancel_asks_before_each_prefill_chunk_and_stops_there() {
    let _gpu = gpu_test_lock();
    let Some(mut state) = option_scoring_state(
        "score_option_letters_with_cancel_asks_before_each_prefill_chunk_and_stops_there",
    ) else {
        return;
    };
    let whole_prompt_chunk = state.session.max_prefill;
    assert!(whole_prompt_chunk >= OPTION_PROMPT.len());
    state.session.max_prefill = OPTION_CHUNK;
    let chunks = OPTION_PROMPT.len().div_ceil(OPTION_CHUNK);
    assert_eq!(chunks, 3);

    let plain = state
        .score_option_letters(&OPTION_PROMPT, &OPTION_LETTERS)
        .expect("scores");
    let mut calls = 0_usize;
    let unstopped = state
        .score_option_letters_with_cancel(&OPTION_PROMPT, &OPTION_LETTERS, &mut || {
            calls += 1;
            false
        })
        .expect("scores")
        .expect("a check that never fires does not stop the prefill");
    assert_eq!(calls, chunks, "asked once before each chunk");
    assert_eq!(f32_bits(&unstopped.logits), f32_bits(&plain.logits));
    assert_eq!(f32_bits(&unstopped.probs), f32_bits(&plain.probs));

    for stop_at in 1..=chunks {
        dirty_option_scoring_state(&mut state);
        let mut calls = 0_usize;
        let stopped = state
            .score_option_letters_with_cancel(&OPTION_PROMPT, &OPTION_LETTERS, &mut || {
                calls += 1;
                calls == stop_at
            })
            .expect("a cancelled call is not an error");
        assert!(stopped.is_none(), "stop_at={stop_at}");
        assert_eq!(
            calls, stop_at,
            "no chunk is dispatched after the check fires"
        );
        assert_eq!(
            state.session.kv_cache.seq_len, 0,
            "a cancelled call leaves a fresh session (stop_at={stop_at})"
        );
        assert!(state.gdn_state_is_initial(), "stop_at={stop_at}");
    }
    let after_cancel = state
        .score_option_letters(&OPTION_PROMPT, &OPTION_LETTERS)
        .expect("scores after a cancelled call");
    assert_eq!(f32_bits(&after_cancel.logits), f32_bits(&plain.logits));

    // A prompt that fits one chunk is asked once, before that chunk.
    state.session.max_prefill = whole_prompt_chunk;
    let mut calls = 0_usize;
    let stopped = state
        .score_option_letters_with_cancel(&OPTION_PROMPT, &OPTION_LETTERS, &mut || {
            calls += 1;
            true
        })
        .expect("a cancelled call is not an error");
    assert!(stopped.is_none());
    assert_eq!(calls, 1);
    assert_eq!(state.session.kv_cache.seq_len, 0);
}

/// `OPTION_PROMPT` with its third token changed: it shares the first two tokens with
/// `OPTION_PROMPT` and differs after them.
const OTHER_OPTION_PROMPT: [u32; 5] = [4, 9, 14, 20, 11];

#[test]
fn scoring_after_a_kept_prefix_equals_scoring_the_whole_prompt_bitwise() {
    let _gpu = gpu_test_lock();
    let Some(mut state) =
        option_scoring_state("scoring_after_a_kept_prefix_equals_scoring_the_whole_prompt_bitwise")
    else {
        return;
    };
    // With chunks of 2 the whole prompt is prefilled as [0,1] [2,3] [4], and the prefix
    // [0,1] followed by its suffix as [2,3] [4]: the same dispatches at the same positions.
    state.session.max_prefill = OPTION_CHUNK;
    let prefix = &OPTION_PROMPT[..2];
    assert_eq!(&OTHER_OPTION_PROMPT[..2], prefix);
    assert_ne!(OTHER_OPTION_PROMPT, OPTION_PROMPT);

    let whole = state
        .score_option_letters(&OPTION_PROMPT, &OPTION_LETTERS)
        .expect("scores");
    let other_whole = state
        .score_option_letters(&OTHER_OPTION_PROMPT, &OPTION_LETTERS)
        .expect("scores");
    assert_ne!(f32_bits(&whole.logits), f32_bits(&other_whole.logits));

    dirty_option_scoring_state(&mut state);
    assert!(
        state
            .prefill_scoring_prefix_with_cancel(prefix, &mut || false)
            .expect("prefix")
    );
    assert_eq!(state.scoring_prefix_ids(), Some(prefix));
    // Each row restores the prefix's end, so a row scored after another gives the
    // same scores as when it is scored first.
    for (prompt, expected) in [
        (&OPTION_PROMPT, &whole),
        (&OTHER_OPTION_PROMPT, &other_whole),
        (&OPTION_PROMPT, &whole),
    ] {
        let scores = state
            .score_option_letters_after_scoring_prefix_with_cancel(
                prompt,
                &OPTION_LETTERS,
                &mut || false,
            )
            .expect("scores")
            .expect("not cancelled");
        assert_eq!(f32_bits(&scores.logits), f32_bits(&expected.logits));
        assert_eq!(f32_bits(&scores.probs), f32_bits(&expected.probs));
        assert_eq!(scores.label_mass.to_bits(), expected.label_mass.to_bits());
        assert_eq!(
            state.scoring_prefix_ids(),
            Some(prefix),
            "the prefix stays kept"
        );
    }

    // The fixture's linear-attention layers do not reach the logits (their output
    // projections are zero), so the scores above cannot show the recurrent state being
    // restored. Its bytes can: the prefix leaves that state all zeros, and a row scored
    // after the live state was disturbed must start from, and keep, the prefix's state.
    {
        use crate::speculative::MtpTargetVerifier as _;
        assert!(state.gdn_state_is_initial());
        let mut seeded = state.snapshot_gdn_states();
        seeded[0].0[0] = 1.0;
        state.restore_gdn_states(&seeded);
        assert!(!state.gdn_state_is_initial());
    }
    assert_eq!(state.scoring_prefix_ids(), Some(prefix));
    state
        .score_option_letters_after_scoring_prefix_with_cancel(
            &OTHER_OPTION_PROMPT,
            &OPTION_LETTERS,
            &mut || false,
        )
        .expect("scores")
        .expect("not cancelled");
    assert!(
        state.gdn_state_is_initial(),
        "the row started from the prefix's recurrent state"
    );
}

#[test]
fn a_one_token_suffix_after_the_prefix_writes_at_the_prefix_end_every_time() {
    let _gpu = gpu_test_lock();
    let Some(mut state) = option_scoring_state(
        "a_one_token_suffix_after_the_prefix_writes_at_the_prefix_end_every_time",
    ) else {
        return;
    };
    state.session.max_prefill = OPTION_CHUNK;
    let prefix = &OPTION_PROMPT[..OPTION_PROMPT.len() - 1];
    assert!(
        state
            .prefill_scoring_prefix_with_cancel(prefix, &mut || false)
            .expect("prefix")
    );
    // A one-token suffix is stepped through the decode path, whose KV row and
    // attention length come from the live cursor, so each row must move the cursor
    // back to the prefix's end before it steps.
    let mut first: Option<Vec<u32>> = None;
    for round in 0..3 {
        let scores = state
            .score_option_letters_after_scoring_prefix_with_cancel(
                &OPTION_PROMPT,
                &OPTION_LETTERS,
                &mut || false,
            )
            .expect("scores")
            .expect("not cancelled");
        assert_eq!(
            state.session.kv_cache.seq_len,
            OPTION_PROMPT.len(),
            "round {round}"
        );
        let bits = f32_bits(&scores.logits);
        match &first {
            None => first = Some(bits),
            Some(expected) => assert_eq!(&bits, expected, "round {round}"),
        }
        assert_eq!(state.scoring_prefix_ids(), Some(prefix));
    }
}

#[test]
fn a_cancelled_row_after_the_prefix_keeps_the_prefix_and_the_next_row_scores_in_full() {
    let _gpu = gpu_test_lock();
    let Some(mut state) = option_scoring_state(
        "a_cancelled_row_after_the_prefix_keeps_the_prefix_and_the_next_row_scores_in_full",
    ) else {
        return;
    };
    state.session.max_prefill = OPTION_CHUNK;
    let whole = state
        .score_option_letters(&OPTION_PROMPT, &OPTION_LETTERS)
        .expect("scores");
    assert!(
        state
            .prefill_scoring_prefix_with_cancel(&OPTION_PROMPT[..2], &mut || false)
            .expect("prefix")
    );
    // The suffix [2,3] [4] is asked about once before each chunk.
    for stop_at in 1..=2 {
        let mut calls = 0_usize;
        let stopped = state
            .score_option_letters_after_scoring_prefix_with_cancel(
                &OPTION_PROMPT,
                &OPTION_LETTERS,
                &mut || {
                    calls += 1;
                    calls == stop_at
                },
            )
            .expect("a cancelled call is not an error");
        assert!(stopped.is_none(), "stop_at={stop_at}");
        assert_eq!(
            calls, stop_at,
            "no chunk is dispatched after the check fires"
        );
        assert_eq!(state.scoring_prefix_ids(), Some(&OPTION_PROMPT[..2]));
    }
    let mut calls = 0_usize;
    let scores = state
        .score_option_letters_after_scoring_prefix_with_cancel(
            &OPTION_PROMPT,
            &OPTION_LETTERS,
            &mut || {
                calls += 1;
                false
            },
        )
        .expect("scores")
        .expect("not cancelled");
    assert_eq!(calls, 2, "asked once before each suffix chunk");
    assert_eq!(f32_bits(&scores.logits), f32_bits(&whole.logits));
}

#[test]
fn a_cancelled_prefix_prefill_keeps_nothing_and_leaves_a_fresh_session() {
    let _gpu = gpu_test_lock();
    let Some(mut state) =
        option_scoring_state("a_cancelled_prefix_prefill_keeps_nothing_and_leaves_a_fresh_session")
    else {
        return;
    };
    state.session.max_prefill = OPTION_CHUNK;
    dirty_option_scoring_state(&mut state);
    let mut calls = 0_usize;
    let kept = state
        .prefill_scoring_prefix_with_cancel(&OPTION_PROMPT[..4], &mut || {
            calls += 1;
            calls == 2
        })
        .expect("a cancelled prefill is not an error");
    assert!(!kept);
    assert_eq!(calls, 2);
    assert_eq!(state.scoring_prefix_ids(), None);
    assert_eq!(state.session.kv_cache.seq_len, 0);
    assert!(state.gdn_state_is_initial());
}

#[test]
fn the_kept_prefix_is_dropped_by_any_other_call_that_changes_the_state() {
    let _gpu = gpu_test_lock();
    let Some(mut state) =
        option_scoring_state("the_kept_prefix_is_dropped_by_any_other_call_that_changes_the_state")
    else {
        return;
    };
    let prefix = &OPTION_PROMPT[..2];
    let keep = |state: &mut MetalQwen35State| {
        assert!(
            state
                .prefill_scoring_prefix_with_cancel(prefix, &mut || false)
                .expect("prefix")
        );
        assert_eq!(state.scoring_prefix_ids(), Some(prefix));
    };
    let dropped = |state: &mut MetalQwen35State, by: &str| {
        assert_eq!(state.scoring_prefix_ids(), None, "{by}");
        match state.score_option_letters_after_scoring_prefix_with_cancel(
            &OPTION_PROMPT,
            &OPTION_LETTERS,
            &mut || false,
        ) {
            Err(lattice_inference_core::InferenceError::InvalidInput(_)) => {}
            other => panic!("{by}: expected InvalidInput, got {other:?}"),
        }
    };

    keep(&mut state);
    state.reset_state();
    dropped(&mut state, "reset_state");

    keep(&mut state);
    state
        .score_option_letters(&OPTION_PROMPT, &OPTION_LETTERS)
        .expect("scores");
    dropped(&mut state, "score_option_letters");

    keep(&mut state);
    state
        .try_forward_step(OPTION_PROMPT[2], prefix.len())
        .expect("step at the live cursor");
    dropped(&mut state, "try_forward_step");

    keep(&mut state);
    state.clear_cross_turn_prefix_cache();
    dropped(&mut state, "clear_cross_turn_prefix_cache");

    keep(&mut state);
    assert!(
        state
            .prefill_scoring_prefix_with_cancel(&OPTION_PROMPT[..3], &mut || false)
            .expect("another prefix")
    );
    assert_eq!(state.scoring_prefix_ids(), Some(&OPTION_PROMPT[..3]));
}

#[test]
fn scoring_after_the_prefix_refuses_a_prompt_that_does_not_continue_it_and_changes_nothing() {
    let _gpu = gpu_test_lock();
    let Some(mut state) = option_scoring_state(
        "scoring_after_the_prefix_refuses_a_prompt_that_does_not_continue_it_and_changes_nothing",
    ) else {
        return;
    };
    let prefix = &OPTION_PROMPT[..2];
    match state.score_option_letters_after_scoring_prefix_with_cancel(
        &OPTION_PROMPT,
        &OPTION_LETTERS,
        &mut || false,
    ) {
        Err(lattice_inference_core::InferenceError::InvalidInput(_)) => {}
        other => panic!("no prefix kept: expected InvalidInput, got {other:?}"),
    }
    assert!(
        state
            .prefill_scoring_prefix_with_cancel(prefix, &mut || false)
            .expect("prefix")
    );
    let seq_len_before = state.session.kv_cache.seq_len;
    let kv_before = snapshot_kv_bytes(&state);
    let gdn_before = snapshot_gdn_bytes(&state);
    let diverging = [4_u32, 8, 13, 20, 11];
    let vocab = state.engine.config.vocab_size as u32;
    let cases: [(&str, &[u32], &[u32]); 5] = [
        ("the prefix itself", prefix, &OPTION_LETTERS),
        ("a shorter prompt", &OPTION_PROMPT[..1], &OPTION_LETTERS),
        ("a diverging prompt", &diverging, &OPTION_LETTERS),
        ("no letters", &OPTION_PROMPT, &[]),
        ("letter id at vocab", &OPTION_PROMPT, &[3, vocab]),
    ];
    for (name, prompt, letters) in cases {
        match state.score_option_letters_after_scoring_prefix_with_cancel(
            prompt,
            letters,
            &mut || false,
        ) {
            Err(lattice_inference_core::InferenceError::InvalidInput(_)) => {}
            other => panic!("{name}: expected InvalidInput, got {other:?}"),
        }
        assert_eq!(state.session.kv_cache.seq_len, seq_len_before, "{name}");
        assert_eq!(snapshot_kv_bytes(&state), kv_before, "{name}");
        assert_eq!(snapshot_gdn_bytes(&state), gdn_before, "{name}");
        assert_eq!(state.scoring_prefix_ids(), Some(prefix), "{name}");
    }
    for (name, ids) in [
        ("an empty prefix", &[][..]),
        (
            "a prefix filling the session",
            &[1_u32; OPTION_CACHE_LEN][..],
        ),
    ] {
        match state.prefill_scoring_prefix_with_cancel(ids, &mut || false) {
            Err(lattice_inference_core::InferenceError::InvalidInput(_)) => {}
            other => panic!("{name}: expected InvalidInput, got {other:?}"),
        }
        assert_eq!(state.scoring_prefix_ids(), Some(prefix), "{name}");
    }
}

/// Regression test: `generate_with_speculation` must REPORT an unsupported
/// (MoE) multi-token prefill as an error, not abort the process. It is a
/// request-facing entry point, so reaching the batched path's MoE rejection
/// through the panicking `forward_prefill` wrapper turns an ordinary valid
/// prompt into a host crash. Two tokens is the smallest prompt that takes
/// the batched (M>1) path.
#[test]
fn generate_with_speculation_reports_moe_prefill_rejection_without_panicking() {
    let enforce = std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_some();
    let Some(_) = metal::Device::system_default() else {
        assert!(
            !enforce,
            "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device present"
        );
        return;
    };
    let _guard = gpu_test_lock();
    let (cfg, weights) = tiny_moe_prefill_fixture();
    let mut state =
        MetalQwen35State::new(&weights, &cfg, 16).expect("moe prefill fixture must construct");

    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        state.generate_with_speculation(&[1u32, 3, 5], 4, 0, 2, 2)
    }));

    let returned =
        outcome.expect("unsupported-MoE prefill must be returned as Err, never unwound as a panic");
    let error = returned.expect_err("unsupported-MoE prefill must not produce tokens");
    let message = match &error {
        lattice_inference_core::InferenceError::UnsupportedModel(message) => message.clone(),
        other => panic!(
            "the documented contract for an unsupported-MoE prefill is \
                     InferenceError::UnsupportedModel; got {other:?}. Any other variant \
                     means a different rejection fired and this test would pass without \
                     the guard under test having run at all"
        ),
    };
    assert!(
        message.contains("MoE"),
        "the rejection must name the MoE batched-prefill limitation so a caller \
                 can act on it; got {message:?}"
    );
}

/// A kept one-token prefix does not let a two-token prompt score on an MoE model with no
/// adapter: the MoE rule counts the whole prompt, as [`MetalQwen35State::score_option_letters`]
/// does, and the refusal changes nothing.
#[test]
fn scoring_after_the_prefix_applies_the_moe_rule_to_the_whole_prompt() {
    let enforce = std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_some();
    let Some(_) = metal::Device::system_default() else {
        assert!(
            !enforce,
            "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device present"
        );
        return;
    };
    let _guard = gpu_test_lock();
    let (cfg, weights) = tiny_moe_prefill_fixture();
    let mut state =
        MetalQwen35State::new(&weights, &cfg, 16).expect("moe prefill fixture must construct");
    let prompt = [1_u32, 3];
    let letters = [2_u32, 4];
    let whole = state.score_option_letters(&prompt, &letters);
    assert!(
        matches!(
            whole,
            Err(lattice_inference_core::InferenceError::UnsupportedModel(_))
        ),
        "{whole:?}"
    );
    assert!(
        state
            .prefill_scoring_prefix_with_cancel(&prompt[..1], &mut || false)
            .expect("a one-token prefix steps")
    );
    let position = state.session.position();
    let mut calls = 0_usize;
    let after =
        state.score_option_letters_after_scoring_prefix_with_cancel(&prompt, &letters, &mut || {
            calls += 1;
            false
        });
    assert!(
        matches!(
            after,
            Err(lattice_inference_core::InferenceError::UnsupportedModel(_))
        ),
        "{after:?}"
    );
    assert_eq!(calls, 0, "refused before any dispatch");
    assert_eq!(state.scoring_prefix_ids(), Some(&prompt[..1]));
    assert_eq!(state.session.position(), position);
}

/// Regression test: batched prefill on an unsupported (MoE) config must
/// reject before any state mutation, so a retry after the failure observes
/// exactly the same clean session state — not a partially-encoded one.
/// `assert_batched_prefill_dense_only` runs before the embedding copy, the
/// command buffer, and any recurrent/KV encode, so `session.position` and
/// `activations.hidden` (non-zero embedding rows would prove the copy ran)
/// must stay untouched across repeated failed attempts.
#[test]
fn forward_prefill_batched_chunk_rejects_moe_before_any_state_mutation() {
    let enforce = std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_some();
    let Some(_) = metal::Device::system_default() else {
        assert!(
            !enforce,
            "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device present"
        );
        return;
    };
    let _guard = gpu_test_lock();
    let (cfg, weights) = tiny_moe_prefill_fixture();
    let mut state =
        MetalQwen35State::new(&weights, &cfg, 16).expect("moe prefill fixture must construct");

    let initial_position = state.session.position();
    let tokens = [1u32, 3, 5];

    for attempt in 0..2 {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            state.forward_prefill_batched_chunk(&tokens, 0, true, true, false)
        }));
        assert!(
            result.is_err(),
            "attempt {attempt}: unsupported-MoE batched prefill must fail cleanly, \
                     not silently produce logits"
        );
        assert_eq!(
            state.session.position(),
            initial_position,
            "attempt {attempt}: session position must be unchanged by a rejected prefill"
        );
        // SAFETY: StorageModeShared, read-only; the guard panics before a
        // command buffer is ever created, so there is no GPU work in flight.
        let hidden_after =
            unsafe { read_buffer(&state.session.activations.hidden, cfg.hidden_size) };
        assert!(
            hidden_after.iter().all(|&v| v == 0.0),
            "attempt {attempt}: embedding copy must not run before the MoE guard \
                     fires (activations.hidden should stay zero-initialized)"
        );
    }
}

/// Issue #171 smoke test: the block-top-k Stage-1 (fused GEMV + block-local
/// argmax) / Stage-2 (existing `argmax_merge`) dispatch must select the
/// same logit value as the untouched full-logit exact path — it is a
/// reduction over identical dot products, not an approximation. Compares
/// logit *values* (with a full-logits lookup for the returned token_id)
/// rather than requiring an exact token_id match, since the tiny fixture's
/// zeroed projection weights make several vocab rows tie on value; a
/// tie-break difference between the CPU iteration order and the GPU
/// bitonic sort is not a bug. This is a compile/dispatch smoke test for
/// the tester's deeper 100%-agreement suite, not a replacement for it.
#[test]
fn lm_head_block_argmax_matches_full_logits() {
    let Some(_) = metal::Device::system_default() else {
        return;
    };
    let _guard = gpu_test_lock();
    let (cfg, weights) = tiny_metal_qwen35_fixture();

    let mut baseline = MetalQwen35State::new(&weights, &cfg, 8).expect("baseline state");
    let full_logits = baseline.forward_step(3, 0);
    let expected_max = full_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);

    let mut blocked = MetalQwen35State::new(&weights, &cfg, 8).expect("blocked state");
    blocked.session.compact_route = GpuTopkRoute::BlockArgmax;
    blocked.session.compact_topk = 1;
    let empty_logits = blocked.forward_step(3, 0);
    assert!(
        empty_logits.is_empty(),
        "compact route must return empty logits and populate compact_result instead"
    );
    assert_eq!(
        blocked.session.compact_result.len(),
        1,
        "BlockArgmax must produce exactly one candidate"
    );
    let got = blocked.session.compact_result[0];
    assert!(
        (got.logit - expected_max).abs() < 1e-3,
        "block-topk argmax logit {} disagreed with full-logit max {expected_max}",
        got.logit
    );
    assert!(
        (full_logits[got.token_id as usize] - expected_max).abs() < 1e-3,
        "block-topk returned token_id {} whose full-logit value {} is not the max \
                 {expected_max} — Stage-1/Stage-2 row/token_id bookkeeping bug",
        got.token_id,
        full_logits[got.token_id as usize]
    );
}

/// Issue #171 smoke test: Stage-1 block-local top-k (LOCAL_K=8) merged via
/// the existing generic `topk_merge_pass` kernel must return the same
/// candidate *values* as the true top-8 of the full-logit exact path (see
/// the argmax test above for why value/row comparison is used instead of
/// token_id set equality).
#[test]
fn lm_head_block_topk8_matches_full_logits() {
    let Some(_) = metal::Device::system_default() else {
        return;
    };
    let _guard = gpu_test_lock();
    let (cfg, weights) = tiny_metal_qwen35_fixture();

    let mut baseline = MetalQwen35State::new(&weights, &cfg, 8).expect("baseline state");
    let full_logits = baseline.forward_step(3, 0);
    let mut sorted_desc = full_logits.clone();
    sorted_desc.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let eighth_largest = sorted_desc[7];

    let mut blocked = MetalQwen35State::new(&weights, &cfg, 8).expect("blocked state");
    blocked.session.compact_route = GpuTopkRoute::BlockTopK { local_k: 8 };
    blocked.session.compact_topk = 8;
    let empty_logits = blocked.forward_step(3, 0);
    assert!(empty_logits.is_empty());
    assert_eq!(
        blocked.session.compact_result.len(),
        8,
        "BlockTopK{{local_k:8}} must produce exactly 8 candidates"
    );

    let mut seen_ids = std::collections::HashSet::new();
    for c in &blocked.session.compact_result {
        assert!(
            seen_ids.insert(c.token_id),
            "duplicate token_id {} in block-topk result",
            c.token_id
        );
        assert!(
            (full_logits[c.token_id as usize] - c.logit).abs() < 1e-3,
            "candidate token_id {} logit {} does not match full-logit value {} \
                     — Stage-1/Stage-2 row/token_id bookkeeping bug",
            c.token_id,
            c.logit,
            full_logits[c.token_id as usize]
        );
        assert!(
            c.logit >= eighth_largest - 1e-3,
            "candidate logit {} is outside the true top-8 (8th largest = {eighth_largest})",
            c.logit
        );
    }
}

/// A state on the real Qwen3.5-0.8B Q4 checkpoint under `~/.lattice/models`, or `None`
/// when the checkpoint or a Metal device is absent. Callers hold `gpu_test_lock()`.
fn real_q4_scoring_state(context: &str) -> Option<MetalQwen35State> {
    let models = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
        .join(".lattice/models");
    let q4_dir = models.join("qwen3.5-0.8b-q4");
    let tokenizer = models.join("qwen3.5-0.8b/tokenizer.json");
    if !q4_dir.join("config.json").exists() || !tokenizer.exists() {
        eprintln!(
            "skipping {context}: real checkpoint missing at {}",
            q4_dir.display()
        );
        return None;
    }
    if Device::system_default().is_none() {
        eprintln!("[METAL_TEST_SKIP] context={context} reason=no_metal_device");
        return None;
    }
    let cfg = Qwen35Config::from_config_json(&q4_dir.join("config.json"))
        .expect("parse qwen3.5-0.8b-q4 config.json");
    Some(
        MetalQwen35State::from_q4_dir(&q4_dir, &tokenizer, &cfg, 2048)
            .expect("load qwen3.5-0.8b-q4"),
    )
}

/// On the real checkpoint, whose linear-attention layers reach the logits, a row that
/// continues a kept prefix ending on the chunk grid by two or more tokens gets the whole
/// prompt's scores bit for bit, suffixes longer than a prefill chunk included; a prefix that
/// ends off the grid gives different scores.
#[test]
fn scores_after_a_prefix_on_the_chunk_grid_equal_the_whole_prompt_on_the_real_checkpoint() {
    let _gpu = gpu_test_lock();
    let Some(mut state) = real_q4_scoring_state(
        "scores_after_a_prefix_on_the_chunk_grid_equal_the_whole_prompt_on_the_real_checkpoint",
    ) else {
        return;
    };
    let align = state.scoring_prefix_alignment();
    let chunk = state.session.max_prefill;
    assert_eq!(chunk % align, 0, "prefill chunks end on the grid");
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let ids: Vec<u32> = (0..1400)
        .map(|_| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            1000 + ((seed >> 33) % 40_000) as u32
        })
        .collect();
    let letters: Vec<u32> = (0..16_u32).map(|i| 200 + i * 3_517).collect();
    let mut whole_and_after = |prefix_len: usize, prompt: &[u32]| {
        let whole = state
            .score_option_letters(prompt, &letters)
            .expect("whole-prompt scores");
        assert!(
            state
                .prefill_scoring_prefix_with_cancel(&prompt[..prefix_len], &mut || false)
                .expect("prefix")
        );
        let after = state
            .score_option_letters_after_scoring_prefix_with_cancel(prompt, &letters, &mut || false)
            .expect("scores after the prefix")
            .expect("not cancelled");
        (f32_bits(&whole.logits), f32_bits(&after.logits))
    };

    for (prefix_len, suffix_len) in [
        (align, 3),
        (10 * align, 2),
        (10 * align, 40),
        (16 * align, chunk),
        (20 * align, chunk + 5),
        (31 * align, 2),
    ] {
        let (whole, after) = whole_and_after(prefix_len, &ids[..prefix_len + suffix_len]);
        assert_eq!(after, whole, "prefix {prefix_len}, suffix {suffix_len}");
    }

    let off_grid = 10 * align + 12;
    let (whole, after) = whole_and_after(off_grid, &ids[..off_grid + 40]);
    assert_ne!(
        after, whole,
        "a prefix ending off the grid moves the suffix's chunks"
    );
}

#[test]
fn gdn_checkpoint_pool_is_allocated_on_the_first_verify_not_at_load() {
    let _gpu = gpu_test_lock();
    Device::system_default().expect("Metal device required for the checkpoint pool witness");
    with_self_spec_env(|| {
        let (cfg, weights) = tiny_hybrid_fixture();
        let mut state =
            MetalQwen35State::new(&weights, &cfg, 16).expect("self-spec fixture must construct");
        assert_eq!(
            state.session.gdn_checkpoint_tokens,
            Some(1 + SELF_SPEC_MAX_DRAFT),
            "a session built with LATTICE_SELF_SPEC set must be able to checkpoint"
        );
        assert!(
            state.session.gdn_checkpoints.is_none(),
            "a loaded session must not hold the checkpoint pool"
        );
        state.reset_state();
        assert!(
            state.session.gdn_checkpoints.is_none(),
            "a reset must not allocate the checkpoint pool"
        );

        state
            .verify_tokens_batched(&[0], 0)
            .expect("verify from an empty cache");
        let pool = state
            .session
            .gdn_checkpoints
            .as_ref()
            .expect("the first verify must allocate the checkpoint pool");
        assert_eq!(pool.conv_slots.len(), 2 + SELF_SPEC_MAX_DRAFT);
        assert_eq!(pool.s_slots.len(), 2 + SELF_SPEC_MAX_DRAFT);
        assert_eq!(pool.active_base_seq_len, Some(0));
    });
}

#[test]
fn self_spec_round_without_room_leaves_the_checkpoint_pool_unallocated() {
    let _gpu = gpu_test_lock();
    Device::system_default().expect("Metal device required for the checkpoint pool witness");
    with_self_spec_env(|| {
        let (cfg, weights) = tiny_hybrid_fixture();
        let max_cache = 16;
        let mut state = MetalQwen35State::new(&weights, &cfg, max_cache)
            .expect("self-spec fixture must construct");
        let full_from = max_cache - SELF_SPEC_MAX_DRAFT - 1;
        for position in 0..full_from {
            state
                .try_forward_step(0, position)
                .expect("plain decode fills the cache");
        }
        assert_eq!(state.session.kv_cache.seq_len, full_from);
        assert!(
            state.session.gdn_checkpoints.is_none(),
            "plain decode must not allocate the checkpoint pool"
        );

        let mut metrics = SpeculativeMetrics::self_spec();
        let round = state.speculative_round(&mut metrics, 0, 4, &|_| false);
        assert!(
            round.cache_full,
            "a round without room for its drafts must report a full cache"
        );
        assert_eq!(round.committed, [0]);
        assert!(
            state.session.gdn_checkpoints.is_none(),
            "a round that cannot draft must not allocate the checkpoint pool"
        );

        state.reset_state();
        let mut metrics = SpeculativeMetrics::self_spec();
        let round = state.speculative_round(&mut metrics, 0, 4, &|_| false);
        assert!(!round.cache_full);
        assert!(
            state.session.gdn_checkpoints.is_some(),
            "a round with room must allocate the checkpoint pool"
        );
    });
}
