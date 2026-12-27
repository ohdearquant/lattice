//! Owned prompt checkpoint regressions (ADR-118).

use super::*;

const DOCUMENT: &str = "abcdefghijklmnopqrst";

fn prompt_ids(tokenizer: &BpeTokenizer, text: &str) -> Vec<u32> {
    let input = tokenizer.tokenize(text);
    input.input_ids[..input.real_length].to_vec()
}

/// Runs `test` with a tiny hybrid session whose checkpoint budget is
/// `budget`, a fresh reference session, the tokenizer and a greedy config.
fn with_checkpoint_sessions(
    budget: usize,
    test: impl FnOnce(&mut MetalQwen35State, &mut MetalQwen35State, &BpeTokenizer, &GenerateConfig),
) {
    let Some(_) = metal::Device::system_default() else {
        assert!(
            std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
            "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device present"
        );
        return;
    };
    let _gpu_guard = gpu_test_lock();
    let tokenizer = single_char_vocab_tokenizer();
    let (mut cfg, weights) = tiny_hybrid_fixture();
    cfg.eos_token_id = u32::MAX;
    let mut state = MetalQwen35State::new(&weights, &cfg, 64).expect("tiny hybrid fixture");
    state.set_prompt_checkpoint_budget(budget);
    let mut reference = MetalQwen35State::new(&weights, &cfg, 64).expect("tiny hybrid fixture");
    let gen_cfg = cross_turn_test_gen_cfg(7, 4);
    test(&mut state, &mut reference, &tokenizer, &gen_cfg);
}

fn generate_both(
    state: &mut MetalQwen35State,
    reference: &mut MetalQwen35State,
    tokenizer: &BpeTokenizer,
    gen_cfg: &GenerateConfig,
    prompt: &str,
) {
    let got = state
        .generate_streaming(prompt, tokenizer, gen_cfg, |_, _| true)
        .expect("checkpoint session must generate");
    let want = reference
        .generate_streaming(prompt, tokenizer, gen_cfg, |_, _| true)
        .expect("reference session must generate");
    assert_eq!(
        got.token_ids, want.token_ids,
        "{prompt:?}: tokens after a checkpoint lookup must match a full prefill"
    );
}

#[test]
fn prompt_checkpoint_restore_matches_full_prefill() {
    with_checkpoint_sessions(usize::MAX, |state, reference, tokenizer, gen_cfg| {
        assert!(
            state
                .store_prompt_checkpoint(&prompt_ids(tokenizer, DOCUMENT))
                .expect("store")
        );
        for question in ["xy", "uvw", "q"] {
            generate_both(
                state,
                reference,
                tokenizer,
                gen_cfg,
                &format!("{DOCUMENT}{question}"),
            );
            let restore = state
                .last_prompt_checkpoint_restore()
                .expect("a request extending the checkpoint must restore it");
            assert_eq!(restore.len, DOCUMENT.len());
            assert!(restore.bytes > 0);
        }
        let stats = state.prompt_checkpoint_stats();
        assert_eq!((stats.restores, stats.misses), (3, 0));
    });
}

/// The case the cross-turn entry fails: an unrelated request in between
/// overwrites the live KV rows, and the checkpoint still restores.
#[test]
fn prompt_checkpoint_survives_an_interleaved_request() {
    with_checkpoint_sessions(usize::MAX, |state, reference, tokenizer, gen_cfg| {
        assert!(
            state
                .store_prompt_checkpoint(&prompt_ids(tokenizer, DOCUMENT))
                .expect("store")
        );
        generate_both(state, reference, tokenizer, gen_cfg, "zzzzzzzzzzzz");
        assert_eq!(state.prompt_checkpoint_stats().misses, 1);
        generate_both(
            state,
            reference,
            tokenizer,
            gen_cfg,
            &format!("{DOCUMENT}xy"),
        );
        let stats = state.prompt_checkpoint_stats();
        assert_eq!((stats.restores, stats.misses), (1, 1));
    });
}

#[test]
fn prompt_checkpoint_cannot_bypass_moe_prefill_rejection() {
    use lattice_inference_core::InferenceError::UnsupportedModel;

    with_moe_prefill_state(32, |_cfg, state| {
        let tokenizer = single_char_vocab_tokenizer();
        let prompt = "ab";
        let ids = prompt_ids(&tokenizer, prompt);
        assert_eq!(ids.len(), 2);
        let mut gen_cfg = cross_turn_test_gen_cfg(7, 4);
        gen_cfg.enable_mtp = Some(false);
        let reject = |state: &mut MetalQwen35State| {
            let direct = state
                .generate(prompt, &tokenizer, &gen_cfg)
                .expect_err("direct MoE prefill");
            let stream = state
                .generate_streaming(prompt, &tokenizer, &gen_cfg, |_, _| true)
                .expect_err("streaming MoE prefill");
            let (UnsupportedModel(a), UnsupportedModel(b)) = (direct, stream) else {
                panic!("both entry points must reject batched MoE prefill");
            };
            assert!(a.contains("MoE"));
            assert_eq!(a, b);
            a
        };

        let expected = reject(state);
        state.set_prompt_checkpoint_budget(usize::MAX);
        assert_eq!(reject(state), expected);
        assert!(
            state
                .store_prompt_checkpoint(&ids[..1])
                .expect("store one token")
        );
        assert_eq!(reject(state), expected);
        let stats = state.prompt_checkpoint_stats();
        assert_eq!((stats.checkpoints, stats.restores, stats.misses), (1, 0, 0));
        assert!(state.last_prompt_checkpoint_restore().is_none());
    });
}

#[test]
fn prompt_checkpoint_near_miss_prefills_in_full() {
    with_checkpoint_sessions(usize::MAX, |state, reference, tokenizer, gen_cfg| {
        assert!(
            state
                .store_prompt_checkpoint(&prompt_ids(tokenizer, DOCUMENT))
                .expect("store")
        );
        let near = format!("{}zxy", &DOCUMENT[..DOCUMENT.len() - 1]);
        generate_both(state, reference, tokenizer, gen_cfg, &near);
        let stats = state.prompt_checkpoint_stats();
        assert_eq!((stats.restores, stats.misses), (0, 1));
        assert!(state.last_prompt_checkpoint_restore().is_none());
    });
}

/// A request equal to a checkpoint's ids has no suffix to prefill after it,
/// so it uses a shorter checkpoint or prefills in full.
#[test]
fn prompt_checkpoint_whole_request_match_uses_a_shorter_one() {
    with_checkpoint_sessions(usize::MAX, |state, reference, tokenizer, gen_cfg| {
        assert!(
            state
                .store_prompt_checkpoint(&prompt_ids(tokenizer, DOCUMENT))
                .expect("store")
        );
        generate_both(state, reference, tokenizer, gen_cfg, DOCUMENT);
        assert_eq!(state.prompt_checkpoint_stats().misses, 1);

        let shorter = &DOCUMENT[..12];
        assert!(
            state
                .store_prompt_checkpoint(&prompt_ids(tokenizer, shorter))
                .expect("store")
        );
        generate_both(state, reference, tokenizer, gen_cfg, DOCUMENT);
        let restore = state
            .last_prompt_checkpoint_restore()
            .expect("shorter restore");
        assert_eq!(restore.len, shorter.len());
        let stats = state.prompt_checkpoint_stats();
        assert_eq!((stats.restores, stats.misses), (1, 1));
    });
}

/// The charge is the K and V buffers' allocation lengths, the GDN state's
/// element bytes and the stored ids; a budget that covers the first two but
/// not the ids stores nothing.
#[test]
fn prompt_checkpoint_charge_counts_buffers_state_and_ids() {
    with_checkpoint_sessions(usize::MAX, |state, reference, tokenizer, gen_cfg| {
        let ids = prompt_ids(tokenizer, DOCUMENT);
        assert!(state.store_prompt_checkpoint(&ids).expect("store"));
        let charged = state.prompt_checkpoint_stats().charged_bytes;

        let kv = &state.session.kv_cache;
        let elem = if state.use_kv_f16 { 2 } else { 4 };
        let kv_bytes = 2 * kv.k_bufs.len() * ids.len() * kv.kv_dim * elem;
        let gdn_bytes: usize = state
            .snapshot_gdn_states_checked()
            .expect("snapshot")
            .iter()
            .map(|(s, conv)| 4 * (s.len() + conv.len()))
            .sum();
        let id_bytes = 4 * ids.len();
        assert!(kv_bytes > 0 && gdn_bytes > 0);
        assert_eq!(charged, kv_bytes + gdn_bytes + id_bytes);

        state.clear_prompt_checkpoints();
        state.set_prompt_checkpoint_budget(kv_bytes + gdn_bytes);
        assert!(!state.store_prompt_checkpoint(&ids).expect("store"));
        assert_eq!(state.prompt_checkpoint_stats().checkpoints, 0);

        state.set_prompt_checkpoint_budget(charged - 1);
        let shorter = &ids[..12];
        assert!(state.store_prompt_checkpoint(shorter).expect("shorter"));
        let before = state.prompt_checkpoint_stats();
        assert!(!state.store_prompt_checkpoint(&ids).expect("one byte short"));
        assert_eq!(state.prompt_checkpoint_stats(), before);
        assert_eq!(state.session.kv_cache.seq_len, ids.len());
        // A late rejection gives the same public result after allocating the whole copy.
        let capture = state.capture_prompt_checkpoint(&ids).expect("capture");
        assert!(capture.is_none(), "oversized prefix reached the copy");

        reference.try_forward_prefill(&ids).expect("full prefill");
        let live = state
            .try_forward_step(ids[0], ids.len())
            .expect("live prefix");
        let expected = reference
            .try_forward_step(ids[0], ids.len())
            .expect("reference");
        assert_eq!(live, expected);
        generate_both(state, reference, tokenizer, gen_cfg, DOCUMENT);
        let restored = state.last_prompt_checkpoint_restore().expect("retained");
        assert_eq!(restored.len, shorter.len());

        state.set_prompt_checkpoint_budget(charged);
        assert!(state.store_prompt_checkpoint(&ids).expect("exact fit"));
        let after = state.prompt_checkpoint_stats();
        assert_eq!((after.checkpoints, after.charged_bytes), (1, charged));
    });
}

/// Insertion and restore both count as use; past the budget the least
/// recently used checkpoint goes, and the budget is never exceeded.
#[test]
fn prompt_checkpoint_budget_evicts_least_recently_used() {
    with_checkpoint_sessions(usize::MAX, |state, reference, tokenizer, gen_cfg| {
        let a = "abcdefghij";
        let b = "klmnopqrst";
        let c = "uvwxyzABCD";
        assert!(
            state
                .store_prompt_checkpoint(&prompt_ids(tokenizer, a))
                .expect("store")
        );
        let one = state.prompt_checkpoint_stats().charged_bytes;
        state.set_prompt_checkpoint_budget(2 * one);
        assert!(
            state
                .store_prompt_checkpoint(&prompt_ids(tokenizer, b))
                .expect("store")
        );
        generate_both(state, reference, tokenizer, gen_cfg, &format!("{a}xy"));
        assert!(
            state
                .store_prompt_checkpoint(&prompt_ids(tokenizer, c))
                .expect("store")
        );

        let stats = state.prompt_checkpoint_stats();
        assert_eq!(stats.checkpoints, 2);
        assert_eq!(stats.charged_bytes, 2 * one);
        assert!(stats.charged_bytes <= stats.budget_bytes);

        generate_both(state, reference, tokenizer, gen_cfg, &format!("{b}xy"));
        generate_both(state, reference, tokenizer, gen_cfg, &format!("{a}xy"));
        let stats = state.prompt_checkpoint_stats();
        assert_eq!(
            (stats.restores, stats.misses),
            (2, 1),
            "b was evicted, a kept"
        );

        state.set_prompt_checkpoint_budget(one);
        let stats = state.prompt_checkpoint_stats();
        assert_eq!(stats.checkpoints, 1);
        assert!(stats.charged_bytes <= one);
    });
}

#[test]
fn prompt_checkpoint_adapter_unload_clears_the_store() {
    with_checkpoint_sessions(usize::MAX, |state, reference, tokenizer, gen_cfg| {
        assert!(
            state
                .store_prompt_checkpoint(&prompt_ids(tokenizer, DOCUMENT))
                .expect("store")
        );
        state.unload_lora_adapter();
        let stats = state.prompt_checkpoint_stats();
        assert_eq!((stats.checkpoints, stats.charged_bytes), (0, 0));
        generate_both(
            state,
            reference,
            tokenizer,
            gen_cfg,
            &format!("{DOCUMENT}xy"),
        );
        let stats = state.prompt_checkpoint_stats();
        assert_eq!((stats.restores, stats.misses), (0, 1));
    });
}

#[test]
fn prompt_checkpoint_refuses_a_cache_of_another_element_type() {
    with_checkpoint_sessions(usize::MAX, |state, _reference, tokenizer, gen_cfg| {
        assert!(
            state
                .store_prompt_checkpoint(&prompt_ids(tokenizer, DOCUMENT))
                .expect("store")
        );
        state.use_kv_f16 = !state.use_kv_f16;
        let refused =
            state.generate_streaming(&format!("{DOCUMENT}xy"), tokenizer, gen_cfg, |_, _| true);
        state.use_kv_f16 = !state.use_kv_f16;
        assert!(
            matches!(&refused, Err(lattice_inference_core::InferenceError::PrefixCache(m)) if m.contains("element type")),
            "a restore into a cache of the other element type must be refused, got {refused:?}"
        );
        let stats = state.prompt_checkpoint_stats();
        assert_eq!((stats.checkpoints, stats.restores), (1, 0));
    });
}

#[test]
fn prompt_checkpoint_refuses_vision_ids_and_stores_nothing_at_zero_budget() {
    let Some(_) = metal::Device::system_default() else {
        return;
    };
    let _gpu_guard = gpu_test_lock();
    let tokenizer = single_char_vocab_tokenizer();
    let (mut cfg, weights) = tiny_hybrid_fixture();
    cfg.eos_token_id = u32::MAX;
    cfg.image_token_id = Some(5);
    let mut state = MetalQwen35State::new(&weights, &cfg, 64).expect("tiny hybrid fixture");

    // Id 5 is `f`; the zero-budget half uses text without it.
    let plain = "ghijklmnop";
    assert!(
        !state
            .store_prompt_checkpoint(&prompt_ids(&tokenizer, plain))
            .expect("zero budget")
    );
    state
        .generate_streaming(
            &format!("{plain}xy"),
            &tokenizer,
            &cross_turn_test_gen_cfg(7, 4),
            |_, _| true,
        )
        .expect("generate");
    let stats = state.prompt_checkpoint_stats();
    assert_eq!((stats.checkpoints, stats.restores, stats.misses), (0, 0, 0));

    state.set_prompt_checkpoint_budget(usize::MAX);
    let ids = prompt_ids(&tokenizer, DOCUMENT);
    assert!(ids.contains(&5));
    let refused = state.store_prompt_checkpoint(&ids);
    assert!(
        matches!(&refused, Err(lattice_inference_core::InferenceError::InvalidInput(m)) if m.contains("vision token id 5")),
        "got {refused:?}"
    );
    assert_eq!(state.prompt_checkpoint_stats().checkpoints, 0);
}
