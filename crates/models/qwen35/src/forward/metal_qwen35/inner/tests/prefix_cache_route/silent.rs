use super::super::speculative_route::{Head, mtp_state};
use super::*;
use crate::forward::metal_command::fault::Injection;

#[derive(PartialEq)]
struct Boundary {
    ids: Vec<u32>,
    text: String,
    stop: Option<StopReason>,
    delivered: Vec<(String, u32)>,
    saved: Vec<u32>,
    kv: Vec<Vec<u8>>,
    recurrent: Vec<Vec<u8>>,
    snapshot: Vec<u32>,
    retained: Vec<(usize, Vec<u32>)>,
}

fn live_rows(s: &MetalQwen35State) -> Vec<Vec<u8>> {
    let c = &s.session.kv_cache;
    let len = c.seq_len * c.kv_dim * if s.use_kv_f16 { 2 } else { 4 };
    c.k_bufs
        .iter()
        .chain(&c.v_bufs)
        .map(|buf| snapshot_initialized_bytes(buf, len))
        .collect()
}

fn diagnostic() -> bool {
    [
        "LATTICE_PROFILE",
        "LATTICE_DECODE_PROFILE",
        "LATTICE_GDN_CPU",
    ]
    .into_iter()
    .any(lattice_model_io::env_switch_enabled)
        || std::env::var_os("LATTICE_HIDDEN_DUMP").is_some()
}

fn turn(
    s: &mut MetalQwen35State,
    f: &Fixture,
    prompt: &[u32],
    limit: usize,
    mode: PrefixReuseMode,
    control: bool,
) -> Boundary {
    // The extra tap forces the original head without altering the sampling config.
    s.session.capture_final_hidden = control;
    s.path_proof_enabled = true;
    s.reset_path_proof_counters();
    let mut delivered = Vec::new();
    let mut last = Vec::new();
    let bytes = f.cfg.vocab_size * size_of::<f32>();
    let logits = s.session.activations.logits.clone();
    let compact = SamplingRouteEnvironment::current().compact;
    let (out, trace) = s
        .generate_streaming_with_prefix_cache_ids_with_trace(
            SLOT,
            prompt.to_vec(),
            &f.tokenizer,
            &greedy(7, limit),
            |text, id| {
                delivered.push((text.to_owned(), id));
                if !compact && delivered.len() == limit {
                    last = snapshot_initialized_bytes(&logits, bytes);
                }
                true
            },
            || false,
        )
        .unwrap();
    let g = out.output;
    assert_eq!(g.generated_tokens, limit);
    assert_eq!(g.token_ids.len(), limit);
    assert_eq!(
        delivered.iter().map(|d| d.1).collect::<Vec<_>>(),
        g.token_ids
    );
    assert!(!g.stopped);
    assert_eq!(out.cache.mode, mode);
    assert_eq!(out.cache.prompt_tokens, prompt.len());
    assert_eq!(
        out.cache.prefetched_tokens + out.cache.reused_tokens,
        prompt.len()
    );
    assert_eq!(trace.opened, limit);
    assert_eq!(trace.consumed, limit - 1);
    assert_eq!(g.stop_reason, Some(StopReason::Length));
    assert_eq!(s.session.compact_topk, 0);
    assert_eq!(s.session.compact_route, GpuTopkRoute::CpuFallback);
    let proof = s.logit_readback_path_proof_snapshot();
    let observe = control
        || compact
        || s.session.mtp.is_some()
        || s.session.gdn_checkpoints.is_some()
        || diagnostic();
    let dense = if compact {
        1
    } else {
        (limit - 1) as u64 + u64::from(observe)
    };
    assert_eq!(proof.decode_full_vocab, dense);
    assert_eq!(proof.decode_full_vocab_bytes, dense * bytes as u64);
    assert_eq!(
        proof.decode_compact_candidate,
        if compact { (limit - 1) as u64 } else { 0 }
    );
    if !observe {
        assert_eq!(last.len(), bytes);
        assert_eq!(last, snapshot_initialized_bytes(&logits, bytes));
    }
    let e = s.cross_turn_prefix_cache.get(SLOT).unwrap();
    let len = prompt.len() + limit;
    assert_eq!(e.generic.represented_len, len);
    assert_eq!(e.generic.gdn_snapshot_len, len);
    assert_eq!(
        e.generic.token_ids,
        [prompt, g.token_ids.as_slice()].concat()
    );
    assert_eq!(s.session.position(), len);
    if s.session.mtp.is_some() {
        assert_eq!(s.session.last_hidden_cursor, Some(len));
    }
    Boundary {
        ids: g.token_ids,
        text: g.text,
        stop: g.stop_reason,
        delivered,
        saved: e.generic.token_ids.clone(),
        kv: live_rows(s),
        recurrent: snapshot_gdn_bytes(s),
        snapshot: f32_bits(&gdn_values(&e.gdn_snapshot)),
        retained: e
            .checkpoints
            .iter()
            .map(|cp| (cp.len, f32_bits(&gdn_values(&cp.snapshot.host_copy()))))
            .collect(),
    }
}

fn step(
    s: &mut MetalQwen35State,
    f: &Fixture,
    lane: usize,
    history: &[Boundary],
    control: bool,
) -> Boundary {
    let k = lane as u32;
    let (prompt, limit, mode) = match history {
        [] => (
            vec![1 + k, 3, 5, 7 + k],
            1 + lane,
            PrefixReuseMode::FullRefill,
        ),
        [a] => (
            [a.saved.as_slice(), &[8, 9]].concat(),
            3,
            PrefixReuseMode::ExactAppend,
        ),
        [a, _] => (
            [a.saved.as_slice(), &[10, 11]].concat(),
            1,
            PrefixReuseMode::ReplayFromCheckpoint {
                checkpoint_len: a.saved.len(),
            },
        ),
        _ => unreachable!(),
    };
    turn(s, f, &prompt, limit, mode, control)
}

fn continuation(s: &mut MetalQwen35State) -> Vec<Vec<u32>> {
    s.session.capture_final_hidden = false;
    [13, 17, 19]
        .into_iter()
        .map(|id| {
            let pos = s.session.position();
            let out = s.forward_step_decode(id, pos).unwrap();
            assert_eq!(out.len(), s.engine.config.vocab_size);
            assert!(out.iter().all(|x| x.is_finite()));
            f32_bits(&out)
        })
        .collect()
}

#[test]
fn silent_append_matches_the_full_head_across_three_histories() {
    let _guard = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    let f = plain_fixture();
    let mut s = fresh_state(&f);
    let expected = [0, 1, 2].map(|lane| {
        s.reset_state();
        let mut turns = Vec::new();
        for _ in 0..3 {
            let result = step(&mut s, &f, lane, &turns, true);
            turns.push(result);
        }
        (turns, continuation(&mut s))
    });
    let mut lanes = [0, 1, 2].map(|_| {
        (
            s.engine.new_session(64).unwrap(),
            MetalCrossTurnPrefixCache::default(),
        )
    });
    for round in 0..3 {
        for lane in [2, 0, 1] {
            let (session, cache) = &mut lanes[lane];
            std::mem::swap(&mut s.session, session);
            std::mem::swap(&mut s.cross_turn_prefix_cache, cache);
            let (expected, future) = &expected[lane];
            let actual = step(&mut s, &f, lane, &expected[..round], false);
            assert!(actual == expected[round], "lane {lane}, turn {round}");
            if round == 2 {
                assert_eq!(&continuation(&mut s), future);
            }
            std::mem::swap(&mut s.session, session);
            std::mem::swap(&mut s.cross_turn_prefix_cache, cache);
        }
    }
}

#[test]
fn silent_append_keeps_the_last_row_and_discards_a_failed_commit() {
    let _guard = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    let f = plain_fixture();
    let mut s = fresh_state(&f);
    let prompt = [3u32; 63];
    let baseline = turn(&mut s, &f, &prompt, 1, PrefixReuseMode::FullRefill, true);
    assert_eq!(s.session.position(), s.max_context());
    // Replay the held-back token through the unmodified full decoder as well.
    s.reset_state();
    s.forward_prefill_from(&prompt, 0, false).unwrap();
    s.forward_step_decode(baseline.ids[0], prompt.len())
        .unwrap();
    assert_eq!(baseline.kv, live_rows(&s));
    assert_eq!(baseline.recurrent, snapshot_gdn_bytes(&s));
    assert_eq!(
        baseline.snapshot,
        f32_bits(&gdn_values(&s.snapshot_gdn_states_checked().unwrap()))
    );
    s.reset_state();
    s.session.capture_final_hidden = false;
    let mut delivered = Vec::new();
    let fault = Injection::at("decode.output", 1);
    let failed = s.generate_streaming_with_prefix_cache_ids_with_trace(
        SLOT,
        prompt.to_vec(),
        &f.tokenizer,
        &greedy(7, 1),
        |_, id| {
            delivered.push(id);
            true
        },
        Injection::fired,
    );
    fault.check(0);
    let Err(e) = failed else {
        panic!("a failed silent append returned success")
    };
    assert!(e.to_string().contains("decode.output"));
    assert_eq!(delivered, baseline.ids);
    assert_eq!(s.session.position(), 0);
    assert!(!s.session.commands.failed());
    assert!(s.cross_turn_prefix_cache.entry.is_none());
    assert!(s.scoring_prefix_ids().is_none());
    assert!(snapshot_gdn_bytes(&s).iter().flatten().all(|&b| b == 0));
    assert!(turn(&mut s, &f, &prompt, 1, PrefixReuseMode::FullRefill, false) == baseline);
}

#[test]
fn silent_append_preserves_hidden_state_and_respects_observers() {
    let _guard = gpu_test_lock();
    if !metal_device_present() {
        return;
    }
    let f = plain_fixture();
    let dense = SamplingRouteEnvironment {
        compact: false,
        selection: false,
        approximate_top_p: false,
    };
    let mut s = fresh_state(&f);
    let mut mtp = mtp_state(&f.weights, &f.cfg, Head::Scrambled, 64);
    mtp.use_kv_f16 = s.use_kv_f16;
    let prompt = [3u32, 1, 5, 7];
    let read = turn(&mut mtp, &f, &prompt, 1, PrefixReuseMode::FullRefill, false);
    let hidden = f32_bits(&mtp.session.last_pre_final_hidden);
    mtp.reset_state();
    mtp.forward_prefill_from(&prompt, 0, false).unwrap();
    mtp.forward_step_decode(read.ids[0], prompt.len()).unwrap();
    assert_eq!(hidden, f32_bits(&mtp.session.last_pre_final_hidden));
    let pool = mtp.session.gdn_checkpoints.take().unwrap();
    assert!(mtp.silent_step_needs_head(dense));
    if s.session.gdn_checkpoints.is_none() && !diagnostic() {
        assert!(!s.silent_step_needs_head(dense));
    }
    assert!(s.silent_step_needs_head(SamplingRouteEnvironment {
        compact: true,
        ..dense
    }));
    s.session.gdn_checkpoints = Some(pool);
    assert!(s.silent_step_needs_head(dense));
    s.session.gdn_checkpoints = None;
    s.session.compact_route = GpuTopkRoute::BlockArgmax;
    assert!(s.silent_step_needs_head(dense));
    s.session.compact_route = GpuTopkRoute::CpuFallback;
    s.session.compact_topk = 1;
    assert!(s.silent_step_needs_head(dense));
    s.session.compact_topk = 0;
    s.session.speculative_route = Some(SpeculativeRouteRecord {
        route: SpeculativeRoute::SelfSpecShared,
        trace: Default::default(),
    });
    assert!(s.silent_step_needs_head(dense));
    s.session.speculative_route = None;
    s.session.mtp_active = true;
    assert!(s.silent_step_needs_head(dense));
    s.session.mtp_active = false;
    s.engine.has_moe_layer = true;
    assert!(s.silent_step_needs_head(dense));
    s.engine.has_moe_layer = false;
    s.session.capture_final_hidden = true;
    assert!(s.silent_step_needs_head(dense));
    s.session.capture_final_hidden = false;
    let mut layer = make_valid_layer(f.cfg.hidden_size, 2);
    layer.layer_idx = 3;
    s.load_lora_adapter(vec![layer], 1.0, None).unwrap();
    assert!(s.silent_step_needs_head(dense));
}
