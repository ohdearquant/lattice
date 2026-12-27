//! Cross-turn KV prefix cache on a Metal state.

use super::*;
// ---------------------------------------------------------------------
// Cross-turn KV prefix cache (#462): Metal integration tests.
//
// `single_char_vocab_tokenizer` gives a 32-token, merge-free vocab
// (one token per ASCII letter) so growing a conversation by string
// concatenation is guaranteed to grow the token sequence by an exact
// append — no re-tokenization boundary can shift earlier tokens,
// which keeps these tests focused on the cache logic itself rather
// than on tokenizer edge cases.
// ---------------------------------------------------------------------

/// The correctness gate for #462: a growing multi-turn conversation run
/// through `generate_streaming_with_prefix_cache` on one long-lived state
/// must produce byte-identical token IDs, turn by turn, to running each
/// turn's full accumulated prompt through plain `generate_streaming` on a
/// fresh state (i.e. the pre-#462 "re-prefill everything every turn"
/// behavior). If cross-turn KV/GDN reuse ever perturbs a single sampled
/// token, this test goes red.
#[test]
fn cross_turn_cache_multiturn_token_identity_matches_full_reprefill() {
    let Some(_) = metal::Device::system_default() else {
        return;
    };
    let _gpu_guard = gpu_test_lock();

    let tokenizer = single_char_vocab_tokenizer();
    let (mut cfg, weights) = tiny_hybrid_fixture();
    // Keep EOS unreachable so every turn generates its full budget,
    // guaranteeing the conversation keeps growing turn over turn.
    cfg.eos_token_id = u32::MAX;

    let slot_id = lattice_compute::kv_cache::CrossTurnSlotId::DEFAULT;
    let mut cached_state = MetalQwen35State::new(&weights, &cfg, 64).expect("tiny hybrid fixture");

    let user_turns = ["a", "bc", "d", "ef", "g"];
    let mut conversation = String::new();
    let mut saw_exact_append = false;

    for (turn_idx, user_text) in user_turns.iter().enumerate() {
        conversation.push_str(user_text);
        let gen_cfg = cross_turn_test_gen_cfg(42, 3);

        let mut cached_delta_calls = 0u32;
        let cached_out = cached_state
            .generate_streaming_with_prefix_cache(
                slot_id,
                &conversation,
                &tokenizer,
                &gen_cfg,
                |_delta, _id| {
                    cached_delta_calls += 1;
                    true
                },
            )
            .expect("cache-aware generation must not error on a valid conversation");

        // Independent, from-scratch reference: a brand new state, full
        // re-prefill of the entire accumulated conversation so far —
        // exactly the behavior cross-turn reuse must reproduce.
        let mut reference_state =
            MetalQwen35State::new(&weights, &cfg, 64).expect("tiny hybrid fixture");
        let reference_gen_cfg = cross_turn_test_gen_cfg(42, 3);
        let reference_out = reference_state
            .generate_streaming(
                &conversation,
                &tokenizer,
                &reference_gen_cfg,
                |_delta, _id| true,
            )
            .expect("no grammar configured; must not fail closed");

        assert_eq!(
            cached_out.output.token_ids, reference_out.token_ids,
            "turn {turn_idx}: cache-aware token IDs must match full re-prefill \
                     exactly (conversation so far: {conversation:?})"
        );
        assert_eq!(
            cached_out.output.text, reference_out.text,
            "turn {turn_idx}: cache-aware decoded text must match full re-prefill"
        );
        assert_eq!(
            cached_out.output.stop_reason, reference_out.stop_reason,
            "turn {turn_idx}: stop reason must match full re-prefill"
        );

        if matches!(
            cached_out.cache.mode,
            lattice_compute::kv_cache::PrefixReuseMode::ExactAppend
        ) {
            saw_exact_append = true;
            assert!(
                cached_out.cache.reused_tokens > 0,
                "turn {turn_idx}: ExactAppend must report a nonzero reused prefix"
            );
        }

        // Grow the conversation with the (validated-identical) reply so
        // the next turn's prompt is a real append onto this one.
        conversation.push_str(&cached_out.output.text);
    }

    assert!(
        saw_exact_append,
        "at least one later turn must actually exercise ExactAppend reuse — \
                 otherwise this test only proves the FullRefill fallback path works"
    );
}

/// Sibling of the above, but exercised through the `ChatMessage`-based
/// `chat_completion_streaming_with_prefix_cache` wrapper rather than raw
/// prompt strings — this is the exact entry point `chat_metal`'s
/// interactive REPL calls (#462), so it must reproduce plain
/// `chat_completion_streaming`'s output turn-for-turn on a growing
/// conversation history, including `format_chat_template`'s ChatML
/// framing and `<|im_end|>` stop-token handling.
#[test]
fn cross_turn_cache_chat_completion_matches_full_reprefill() {
    let Some(_) = metal::Device::system_default() else {
        return;
    };
    let _gpu_guard = gpu_test_lock();

    const LEGACY_FIXTURE_CONTEXT: usize = 128;
    const CHAT_FIXTURE_CONTEXT: usize = 192;

    let tokenizer = single_char_vocab_tokenizer();
    let (mut cfg, weights) = tiny_hybrid_fixture();
    // Keep EOS unreachable so every turn generates its full budget,
    // guaranteeing the history keeps growing turn over turn (mirrors the
    // raw-prompt sibling test above).
    cfg.eos_token_id = u32::MAX;
    cfg.max_position_embeddings = CHAT_FIXTURE_CONTEXT;

    let slot_id = lattice_compute::kv_cache::CrossTurnSlotId::DEFAULT;
    let mut cached_state =
        MetalQwen35State::new(&weights, &cfg, CHAT_FIXTURE_CONTEXT).expect("tiny hybrid fixture");

    let user_turns = ["a", "bc", "d", "ef"];
    let mut history: Vec<ChatMessage> = vec![ChatMessage::system("")];
    let mut saw_exact_append = false;
    let mut prompt_lengths = Vec::with_capacity(user_turns.len());

    for (turn_idx, user_text) in user_turns.iter().enumerate() {
        history.push(ChatMessage::user(*user_text));
        let gen_cfg = cross_turn_test_gen_cfg(42, 2);
        let rendered_prompt = format_chat_template(&history);
        let prompt_len = tokenizer.tokenize(&rendered_prompt).real_length;
        prompt_lengths.push(prompt_len);
        assert!(
            prompt_len + gen_cfg.max_new_tokens <= CHAT_FIXTURE_CONTEXT,
            "turn {turn_idx}: fixture context must cover the rendered prompt and decode cap"
        );

        let cached_out = cached_state
            .chat_completion_streaming_with_prefix_cache(
                slot_id,
                &history,
                &tokenizer,
                &gen_cfg,
                |_delta, _id| true,
            )
            .expect("cache-aware chat completion must not error on a valid history");

        // Independent, from-scratch reference: a brand new state, the
        // plain (non-cache) chat_completion_streaming path over the same
        // history — exactly chat_metal's pre-#462 behavior (reset_state +
        // full re-prefill of the whole ChatML-formatted history every turn).
        let mut reference_state = MetalQwen35State::new(&weights, &cfg, CHAT_FIXTURE_CONTEXT)
            .expect("tiny hybrid fixture");
        let reference_gen_cfg = cross_turn_test_gen_cfg(42, 2);
        let reference_out = reference_state
            .chat_completion_streaming(&history, &tokenizer, &reference_gen_cfg, |_delta, _id| true)
            .expect("reference chat completion must not error on a valid history");

        assert_eq!(
            cached_out.output.message.content, reference_out.message.content,
            "turn {turn_idx}: cache-aware chat completion must match full re-prefill exactly"
        );
        assert_eq!(
            cached_out.output.prompt_tokens, reference_out.prompt_tokens,
            "turn {turn_idx}: prompt_tokens must match full re-prefill"
        );
        assert_eq!(
            cached_out.output.completion_tokens, reference_out.completion_tokens,
            "turn {turn_idx}: completion_tokens must match full re-prefill"
        );

        if matches!(
            cached_out.cache.mode,
            lattice_compute::kv_cache::PrefixReuseMode::ExactAppend
        ) {
            saw_exact_append = true;
            assert!(
                cached_out.cache.reused_tokens > 0,
                "turn {turn_idx}: ExactAppend must report a nonzero reused prefix"
            );
        }

        // Grow history with the (validated-identical) reply so the next
        // turn's prompt is a real append onto this one, matching real
        // REPL usage in chat_metal.
        history.push(cached_out.output.message.clone());
    }

    assert_eq!(
        prompt_lengths,
        [51, 92, 132, 173],
        "record the four-turn ChatML footprint so template growth cannot silently \
                 invalidate this cache-parity fixture"
    );
    assert!(
        prompt_lengths
            .iter()
            .any(|&len| len + 2 > LEGACY_FIXTURE_CONTEXT),
        "the fixture must exercise history beyond the obsolete 128-token window"
    );
    assert!(
        saw_exact_append,
        "at least one later turn must actually exercise ExactAppend reuse through the \
                 ChatMessage-based wrapper — otherwise this test only proves the FullRefill \
                 path works"
    );
}

/// The correctness gate for #590: editing an earlier turn (a prompt
/// that diverges from the cached history mid-way, at or after a
/// retained sparse GDN checkpoint boundary) must take the
/// `ReplayFromCheckpoint` path — GDN state restored from the ring
/// snapshot, KV rows below the boundary reused in place, divergent
/// suffix prefilled forward — and produce byte-identical token IDs
/// to running the edited conversation as a full re-prefill on a
/// fresh state. If checkpoint replay ever perturbs a single sampled
/// token, this test goes red.
///
/// A stale deeper boundary would select the wrong replay point on turn five.
#[test]
fn cross_turn_replay_from_checkpoint_matches_full_reprefill() {
    let Some(_) = metal::Device::system_default() else {
        return;
    };
    let _gpu_guard = gpu_test_lock();

    let tokenizer = single_char_vocab_tokenizer();
    let (mut cfg, weights) = tiny_hybrid_fixture();
    cfg.eos_token_id = u32::MAX;

    let slot_id = lattice_compute::kv_cache::CrossTurnSlotId::DEFAULT;
    let mut cached_state = MetalQwen35State::new(&weights, &cfg, 64).expect("tiny hybrid fixture");
    let gen_cfg = cross_turn_test_gen_cfg(42, 3);

    // Turn 1: establish the entry whose boundary becomes the ring
    // checkpoint after turn 2's save.
    let turn1_prompt = "abc".to_string();
    let turn1 = cached_state
        .generate_streaming_with_prefix_cache(
            slot_id,
            &turn1_prompt,
            &tokenizer,
            &gen_cfg,
            |_, _| true,
        )
        .expect("turn 1 must succeed");
    let history_through_turn1 = format!("{turn1_prompt}{}", turn1.output.text);

    // Turn 2: exact append. Its save must promote turn 1's boundary
    // snapshot into the checkpoint ring.
    let turn2_prompt = format!("{history_through_turn1}de");
    let turn2 = cached_state
        .generate_streaming_with_prefix_cache(
            slot_id,
            &turn2_prompt,
            &tokenizer,
            &gen_cfg,
            |_, _| true,
        )
        .expect("turn 2 must succeed");
    assert_eq!(
        turn2.cache.mode,
        lattice_compute::kv_cache::PrefixReuseMode::ExactAppend,
        "turn 2 must exercise ExactAppend so its save carries turn 1's boundary \
                 into the checkpoint ring"
    );

    // Turn 3: second exact append — its save carries turn 1's
    // boundary forward AND promotes turn 2's boundary, so the ring
    // now holds two checkpoints at different depths.
    let turn2_full = format!("{turn2_prompt}{}", turn2.output.text);
    let turn3_prompt = format!("{turn2_full}gh");
    let turn3 = cached_state
        .generate_streaming_with_prefix_cache(
            slot_id,
            &turn3_prompt,
            &tokenizer,
            &gen_cfg,
            |_, _| true,
        )
        .expect("turn 3 must succeed");
    assert_eq!(
        turn3.cache.mode,
        lattice_compute::kv_cache::PrefixReuseMode::ExactAppend,
        "turn 3 must exercise ExactAppend so the ring holds both the \
                 turn-1 and turn-2 boundaries"
    );
    // Single-char ASCII vocab: 1 byte == 1 token, so boundary
    // lengths are plain byte lengths of the transcript strings.
    let l1_len = history_through_turn1.len();
    let l2_len = turn2_full.len();

    // Turn 4: EDIT turn 2 — same history through turn 1, different
    // user text after it. The shared prefix with the cached entry
    // ends where "de" was; the deepest eligible ring checkpoint at
    // or below that divergence is turn 1's boundary (turn 2's is
    // deeper than the divergence and must be ineligible), so the
    // planner must select ReplayFromCheckpoint at exactly `l1_len`.
    let edited_prompt = format!("{history_through_turn1}wxyz");
    let edited = cached_state
        .generate_streaming_with_prefix_cache(
            slot_id,
            &edited_prompt,
            &tokenizer,
            &gen_cfg,
            |_, _| true,
        )
        .expect("edited-history turn must succeed");
    assert_eq!(
        edited.cache.mode,
        lattice_compute::kv_cache::PrefixReuseMode::ReplayFromCheckpoint {
            checkpoint_len: l1_len
        },
        "editing turn 2 must replay from turn 1's boundary checkpoint"
    );
    assert!(
        edited.cache.reused_tokens > 0,
        "replay must report a nonzero reused prefix"
    );

    // Reference: the edited conversation as a full re-prefill on a
    // brand-new state — exactly the behavior replay must reproduce.
    let mut reference_state =
        MetalQwen35State::new(&weights, &cfg, 64).expect("tiny hybrid fixture");
    let reference_gen_cfg = cross_turn_test_gen_cfg(42, 3);
    let reference_out = reference_state
        .generate_streaming(&edited_prompt, &tokenizer, &reference_gen_cfg, |_, _| true)
        .expect("reference re-prefill generate_streaming");
    assert_eq!(
        edited.output.token_ids, reference_out.token_ids,
        "replayed-from-checkpoint token IDs must match full re-prefill exactly"
    );
    assert_eq!(
        edited.output.text, reference_out.text,
        "replayed-from-checkpoint decoded text must match full re-prefill"
    );
    assert_eq!(
        edited.output.stop_reason, reference_out.stop_reason,
        "stop reason must match full re-prefill"
    );

    // Turn 5: probe that the save after the replay PRUNED the stale
    // turn-2 boundary (its history diverged) while keeping turn 1's.
    // Diverge at exactly the old turn-2 boundary depth: a stale
    // checkpoint surviving there would be the deepest eligible one,
    // the planner would pick it, and GDN state from the abandoned
    // timeline would drive generation. The correct ring holds only
    // turn 1's boundary at or below this divergence.
    let edited_full = format!("{edited_prompt}{}", edited.output.text);
    assert!(
        edited_full.len() > l2_len,
        "edited transcript must extend past the old turn-2 boundary"
    );
    // Pick a divergent continuation guaranteed to differ from the
    // generated char at the divergence point (vocab is a-z + A-F).
    let cont = edited_full.as_bytes()[l2_len];
    let div = if cont == b'A' { "BB" } else { "AA" };
    let probe_prompt = format!("{}{div}", &edited_full[..l2_len]);
    let probe = cached_state
        .generate_streaming_with_prefix_cache(
            slot_id,
            &probe_prompt,
            &tokenizer,
            &gen_cfg,
            |_, _| true,
        )
        .expect("stale-checkpoint probe turn must succeed");
    assert_eq!(
        probe.cache.mode,
        lattice_compute::kv_cache::PrefixReuseMode::ReplayFromCheckpoint {
            checkpoint_len: l1_len
        },
        "the post-replay save must prune the stale turn-2 boundary; \
                 only turn 1's checkpoint may serve this divergence"
    );
    let mut probe_reference_state =
        MetalQwen35State::new(&weights, &cfg, 64).expect("tiny hybrid fixture");
    let probe_reference = probe_reference_state
        .generate_streaming(
            &probe_prompt,
            &tokenizer,
            &cross_turn_test_gen_cfg(42, 3),
            |_, _| true,
        )
        .expect("probe reference generate_streaming");
    assert_eq!(
        probe.output.token_ids, probe_reference.token_ids,
        "probe token IDs must match full re-prefill exactly"
    );

    // A follow-up append onto the probe history must still reuse
    // cleanly.
    let followup_prompt = format!("{probe_prompt}{}h", probe.output.text);
    let followup = cached_state
        .generate_streaming_with_prefix_cache(
            slot_id,
            &followup_prompt,
            &tokenizer,
            &gen_cfg,
            |_, _| true,
        )
        .expect("follow-up append after replay must succeed");
    assert_eq!(
        followup.cache.mode,
        lattice_compute::kv_cache::PrefixReuseMode::ExactAppend,
        "the post-replay save must leave a reusable entry for a plain append"
    );
    let mut followup_reference_state =
        MetalQwen35State::new(&weights, &cfg, 64).expect("tiny hybrid fixture");
    let followup_reference = followup_reference_state
        .generate_streaming(
            &followup_prompt,
            &tokenizer,
            &cross_turn_test_gen_cfg(42, 3),
            |_, _| true,
        )
        .expect("followup reference generate_streaming");
    assert_eq!(
        followup.output.token_ids, followup_reference.token_ids,
        "post-replay append token IDs must match full re-prefill exactly"
    );
}
/// Prefix-mismatch invalidation: when the new prompt does not share the
/// cached entry's history at all, the planner must fall back to
/// `FullRefill` (never attempt to graft an unrelated suffix onto stale
/// KV/GDN state), and the output must still be correct.
#[test]
fn cross_turn_cache_prefix_mismatch_falls_back_to_full_refill() {
    let Some(_) = metal::Device::system_default() else {
        return;
    };
    let _gpu_guard = gpu_test_lock();

    let tokenizer = single_char_vocab_tokenizer();
    let (mut cfg, weights) = tiny_hybrid_fixture();
    cfg.eos_token_id = u32::MAX;

    let slot_id = lattice_compute::kv_cache::CrossTurnSlotId::DEFAULT;
    let mut state = MetalQwen35State::new(&weights, &cfg, 64).expect("tiny hybrid fixture");
    let gen_cfg = cross_turn_test_gen_cfg(7, 2);

    let first = state
        .generate_streaming_with_prefix_cache(slot_id, "abc", &tokenizer, &gen_cfg, |_, _| true)
        .expect("first turn must succeed");
    assert_eq!(
        first.cache.mode,
        lattice_compute::kv_cache::PrefixReuseMode::FullRefill,
        "an empty cache must always plan FullRefill"
    );

    // Completely different conversation: zero shared token prefix
    // with the cached entry from "abc".
    let second = state
        .generate_streaming_with_prefix_cache(slot_id, "xyz", &tokenizer, &gen_cfg, |_, _| true)
        .expect("divergent-prefix turn must still succeed");
    assert_eq!(
        second.cache.mode,
        lattice_compute::kv_cache::PrefixReuseMode::FullRefill,
        "a prompt sharing no prefix with the cached entry must invalidate to FullRefill"
    );

    let mut reference_state =
        MetalQwen35State::new(&weights, &cfg, 64).expect("tiny hybrid fixture");
    let reference_out = reference_state
        .generate_streaming("xyz", &tokenizer, &gen_cfg, |_, _| true)
        .expect("no grammar configured; must not fail closed");
    assert_eq!(
        second.output.token_ids, reference_out.token_ids,
        "after a prefix-mismatch invalidation, output must still match full re-prefill"
    );
}

/// `clear_cross_turn_prefix_cache` must force the next call to plan
/// `FullRefill` even when the new prompt would otherwise be a valid
/// `ExactAppend` continuation of the (now-cleared) entry.
#[test]
fn cross_turn_cache_clear_forces_full_refill_next_call() {
    let Some(_) = metal::Device::system_default() else {
        return;
    };
    let _gpu_guard = gpu_test_lock();

    let tokenizer = single_char_vocab_tokenizer();
    let (mut cfg, weights) = tiny_hybrid_fixture();
    cfg.eos_token_id = u32::MAX;

    let slot_id = lattice_compute::kv_cache::CrossTurnSlotId::DEFAULT;
    let mut state = MetalQwen35State::new(&weights, &cfg, 64).expect("tiny hybrid fixture");
    let gen_cfg = cross_turn_test_gen_cfg(3, 2);

    let first = state
        .generate_streaming_with_prefix_cache(slot_id, "ab", &tokenizer, &gen_cfg, |_, _| true)
        .expect("first turn must succeed");
    let mut conversation = "ab".to_string();
    conversation.push_str(&first.output.text);

    state.clear_cross_turn_prefix_cache();

    let second = state
        .generate_streaming_with_prefix_cache(
            slot_id,
            &conversation,
            &tokenizer,
            &gen_cfg,
            |_, _| true,
        )
        .expect("second turn after clear must succeed");
    assert_eq!(
        second.cache.mode,
        lattice_compute::kv_cache::PrefixReuseMode::FullRefill,
        "a cleared cache slot must never be treated as a valid cached entry"
    );
}

// Plain-history continuations must reuse the captured turn boundary and keep
// the same output tokens as a fresh full prefill.
#[test]
fn cross_turn_thinking_off_continuation_replays_from_the_turn_start() {
    let Some(_) = metal::Device::system_default() else {
        return;
    };
    let _gpu_guard = gpu_test_lock();

    const EMPTY_THINK: &str = "<think>\n\n</think>\n\n";
    const CONTEXT: usize = 192;

    let tokenizer = single_char_vocab_tokenizer();
    let (mut cfg, weights) = tiny_hybrid_fixture();
    cfg.eos_token_id = u32::MAX;
    cfg.max_position_embeddings = CONTEXT;

    let slot_id = lattice_compute::kv_cache::CrossTurnSlotId::DEFAULT;
    let mut cached_state =
        MetalQwen35State::new(&weights, &cfg, CONTEXT).expect("tiny hybrid fixture");

    let mut history: Vec<(&str, String)> = Vec::new();
    let mut previous_turn_start = None;
    for (turn_idx, user_text) in ["ab", "cd", "e"].iter().enumerate() {
        history.push(("user", (*user_text).to_string()));
        let opened = crate::forward::metal_qwen35::format_chat_template_parts(
            history
                .iter()
                .map(|(role, content)| (*role, content.as_str())),
        );
        let prompt = format!("{opened}{EMPTY_THINK}");
        let turn_start = tokenizer.tokenize(&opened).real_length;
        assert!(
            turn_start < tokenizer.tokenize(&prompt).real_length,
            "turn {turn_idx}: the think block must add tokens after the opener"
        );

        let cached_out = cached_state
            .generate_streaming_with_prefix_cache(
                slot_id,
                &prompt,
                &tokenizer,
                &cross_turn_test_gen_cfg(42, 3),
                |_delta, _id| true,
            )
            .expect("cache-aware generation must not error on a valid conversation");

        let mut reference_state =
            MetalQwen35State::new(&weights, &cfg, CONTEXT).expect("tiny hybrid fixture");
        let reference_out = reference_state
            .generate_streaming(
                &prompt,
                &tokenizer,
                &cross_turn_test_gen_cfg(42, 3),
                |_delta, _id| true,
            )
            .expect("no grammar configured; must not fail closed");
        assert_eq!(
            cached_out.output.token_ids, reference_out.token_ids,
            "turn {turn_idx}: cache-aware token IDs must match full re-prefill"
        );

        match previous_turn_start {
            None => assert_eq!(
                cached_out.cache.mode,
                lattice_compute::kv_cache::PrefixReuseMode::FullRefill,
                "turn {turn_idx}: a cold slot refills"
            ),
            Some(checkpoint_len) => {
                assert_eq!(
                    cached_out.cache.mode,
                    lattice_compute::kv_cache::PrefixReuseMode::ReplayFromCheckpoint {
                        checkpoint_len
                    },
                    "turn {turn_idx}: the plain-history continuation must replay from the \
                     previous turn's start"
                );
                assert_eq!(cached_out.cache.reused_tokens, checkpoint_len);
            }
        }

        previous_turn_start = Some(turn_start);
        history.push(("assistant", cached_out.output.text.clone()));
    }
}

#[test]
fn cross_turn_replaying_identical_ids_discards_overwritten_boundaries() {
    let _guard = gpu_test_lock();
    if metal::Device::system_default().is_none() {
        assert!(std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none());
        return;
    }
    let (cfg, weights) = tiny_hybrid_fixture();
    let mut state = MetalQwen35State::new(&weights, &cfg, 32).unwrap();
    let metadata = state.cross_turn_metadata(&single_char_vocab_tokenizer());
    let slot = lattice_compute::kv_cache::CrossTurnSlotId::DEFAULT;
    let ids: Vec<u32> = (1..=11).collect();
    for end in (2..=10).step_by(2) {
        let plan = state.plan_cross_turn_reuse(slot, &metadata, &ids[..end]);
        let retained = state.restore_cross_turn_prefix(slot, &plan).unwrap();
        let start = plan.suffix_start;
        state
            .forward_prefill_from(&ids[start..end], start, false)
            .unwrap();
        state
            .save_cross_turn_prefix(slot, metadata.clone(), ids[..end].to_vec(), retained, None)
            .unwrap();
    }
    let boundaries = |s: &MetalQwen35State| {
        s.cross_turn_prefix_cache
            .get(slot)
            .unwrap()
            .checkpoints
            .iter()
            .map(|cp| cp.len)
            .collect::<Vec<_>>()
    };
    assert_eq!(boundaries(&state), [4, 6, 8]);

    // The prompt ends on 8, so the last two prompt rows are replayed.
    // Tokens 9 and 10 now come from decode instead of a batched prefill.
    let plan = state.plan_cross_turn_reuse(slot, &metadata, &ids[..8]);
    assert_eq!(plan.reusable_len, 6);
    let retained = state.restore_cross_turn_prefix(slot, &plan).unwrap();
    state.forward_prefill_from(&ids[6..8], 6, false).unwrap();
    for (pos, &token) in ids.iter().enumerate().skip(8) {
        state.try_forward_step(token, pos).unwrap();
    }
    state
        .save_cross_turn_prefix(slot, metadata.clone(), ids, retained, None)
        .unwrap();
    assert_eq!(boundaries(&state), [4, 6]);
    let plan = state.plan_cross_turn_reuse(slot, &metadata, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]);
    assert_eq!(plan.reusable_len, 6);
}

#[test]
fn cross_turn_and_owned_restores_preserve_two_steps_bit_for_bit() {
    use lattice_compute::kv_cache::{CrossTurnSlotId, PrefixReuseMode};

    let _guard = gpu_test_lock();
    if !prefix_cache_disposition::metal_device_present() {
        return;
    }
    let (cfg, weights) = prefix_cache_route::patterned_model();
    let request: Vec<u32> = (1..=21).collect();
    let prefix = &request[..19];
    let other: Vec<u32> = (4..=22).rev().collect();
    let layers = cfg.num_full_attention_layers();
    let recurrent = 2 * cfg.num_linear_attention_layers();
    assert_eq!((layers, recurrent), (1, 6));
    let width = cfg.num_key_value_heads * cfg.head_dim;
    for kv_f16 in [false, true] {
        let fresh = || {
            let mut state = MetalQwen35State::new(&weights, &cfg, 32).unwrap();
            state.session.kv_cache =
                MetalKvCache::new(&state.engine.device, layers, width, 32, kv_f16);
            state.use_kv_f16 = kv_f16;
            state
        };
        let row_bytes = width * if kv_f16 { 2 } else { 4 };
        let payload = |s: &MetalQwen35State, rows: usize| {
            assert_eq!(s.session.position(), rows, "checkpoint cursor");
            let kv = &s.session.kv_cache;
            let mut data = snapshot_gdn_bytes(s);
            assert_eq!(data.len(), recurrent);
            for buf in kv.k_bufs.iter().chain(&kv.v_bufs) {
                assert_eq!(buf.length() as usize, 32 * row_bytes);
                data.push(snapshot_initialized_bytes(buf, rows * row_bytes));
            }
            assert_eq!(data.len(), recurrent + 2 * layers);
            data
        };
        // The same two single-row dispatches in both arms keep accumulation order fixed.
        let advance = |s: &mut MetalQwen35State, pos: usize| {
            let logits = s.try_forward_step(request[pos], pos).unwrap();
            assert_eq!(logits.len(), cfg.vocab_size);
            assert!(logits.iter().all(|x| x.is_finite()));
            assert!(logits.iter().any(|&x| x != 0.0));
            (
                logits.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                payload(s, pos + 1),
            )
        };
        let n = prefix.len();
        let mut state = fresh();
        state.try_forward_prefill(prefix).unwrap();
        let expected = payload(&state, n);
        let steps = [n, n + 1].map(|pos| advance(&mut state, pos));
        assert_ne!(steps[0].0, steps[1].0);
        drop(state);
        let compare = |s: &mut MetalQwen35State, route: &str| {
            for (i, (saved, live)) in expected.iter().zip(payload(s, n)).enumerate() {
                assert!(
                    saved.as_slice() == live.as_slice(),
                    "{route} buffer {i} kv_f16={kv_f16}"
                );
            }
            for (pos, (want, after)) in [n, n + 1].into_iter().zip(&steps) {
                let (got, live) = advance(s, pos);
                assert_eq!(&got, want, "{route} logits pos={pos} kv_f16={kv_f16}");
                assert!(
                    live.as_slice() == after.as_slice(),
                    "{route} live pos={pos} kv_f16={kv_f16}"
                );
            }
        };

        let mut state = fresh();
        let slot = CrossTurnSlotId::DEFAULT;
        let meta = state.cross_turn_metadata(&single_char_vocab_tokenizer());
        // Diverge after the saved boundary. The prefix KV rows stay in place.
        let mut branch = prefix.to_vec();
        branch.push(27);
        let (_, checkpoint) = state.prefill_with_turn_checkpoint(prefix, 0, n).unwrap();
        assert!(payload(&state, n) == expected, "checkpoint capture");
        state.try_forward_step(branch[n], n).unwrap();
        for (i, live) in snapshot_gdn_bytes(&state).iter().enumerate() {
            assert!(
                live.as_slice() != expected[i].as_slice(),
                "unchanged branch layer buffer {i}"
            );
        }
        state
            .save_cross_turn_prefix(slot, meta.clone(), branch, None, Some(checkpoint))
            .unwrap();
        let plan = state.plan_cross_turn_reuse(slot, &meta, &request[..=n]);
        assert_eq!(
            plan.mode,
            PrefixReuseMode::ReplayFromCheckpoint { checkpoint_len: n }
        );
        assert_eq!((plan.reusable_len, plan.suffix_start), (n, n));
        assert!(
            state
                .restore_cross_turn_prefix(slot, &plan)
                .unwrap()
                .is_some()
        );
        compare(&mut state, "replay");

        // An owned checkpoint must survive overwriting every live row as well.
        state.set_prompt_checkpoint_budget(usize::MAX);
        assert!(state.store_prompt_checkpoint(prefix).unwrap());
        assert!(payload(&state, n) == expected, "stored prefix");
        state.reset_state();
        state.try_forward_prefill(&other).unwrap();
        for (i, (saved, live)) in expected.iter().zip(payload(&state, n)).enumerate() {
            let half = kv_f16 && i >= recurrent;
            let mut nonzero = false;
            for bytes in saved.chunks(if half { 2 } else { 4 }) {
                let x = if half {
                    f16_to_f32(u16::from_ne_bytes(bytes.try_into().unwrap()))
                } else {
                    f32::from_ne_bytes(bytes.try_into().unwrap())
                };
                assert!(x.is_finite(), "non-finite buffer {i}");
                nonzero |= x != 0.0;
            }
            assert!(nonzero, "empty buffer {i}");
            let unit = if i < recurrent {
                saved.len()
            } else {
                row_bytes
            };
            for (row, (a, b)) in saved
                .chunks_exact(unit)
                .zip(live.chunks_exact(unit))
                .enumerate()
            {
                assert!(a != b, "unchanged buffer {i} row {row}");
            }
        }

        state.reset_state();
        assert_eq!(state.restore_prompt_checkpoint(&request[..=n]).unwrap(), n);
        let stats = state.prompt_checkpoint_stats();
        assert_eq!((stats.checkpoints, stats.restores, stats.misses), (1, 1, 0));
        let restored = state.last_prompt_checkpoint_restore().unwrap();
        assert_eq!(restored.len, n);
        assert_eq!(restored.bytes, expected.iter().map(Vec::len).sum::<usize>());
        compare(&mut state, "owned");
        eprintln!(
            "@@restore replay+owned kv_f16={kv_f16} rows={n} bytes={} steps=2",
            restored.bytes
        );
    }
}
