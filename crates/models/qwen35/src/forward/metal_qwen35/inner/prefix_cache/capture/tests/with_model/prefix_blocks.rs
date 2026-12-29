use super::*;
use std::mem::swap;

const WINDOW: usize = 10_016;

fn assert_state(s: &MetalQwen35State, other: &InferenceSession, end: usize) {
    for session in [&s.session, other] {
        assert_eq!(session.position(), end);
        assert_eq!(session.kv_cache.kv_dim, 512);
        assert_eq!(session.kv_cache.k_bufs.len(), 6);
        assert_eq!(session.kv_cache.v_bufs.len(), 6);
        assert_eq!(session.gdn_gpu_state.len(), 18);
    }
    let a = &s.session.kv_cache;
    let b = &other.kv_cache;
    // Two packed half values occupy one comparison word. Ignore unwritten capacity.
    let valid = end * if s.use_kv_f16 { 256 } else { 512 };
    for (x, y) in a
        .k_bufs
        .iter()
        .chain(&a.v_bufs)
        .zip(b.k_bufs.iter().chain(&b.v_bufs))
    {
        bits(&words(x, 0, valid), &words(y, 0, valid), "KV");
    }
    let expected = s.snapshot_gdn_states_checked().unwrap();
    assert_eq!(expected.len(), 18);
    for ((matrix, conv), layer) in expected.iter().zip(other.gdn_gpu_state.layers()) {
        bits(matrix, &words(layer.s_matrix(), 0, matrix.len()), "S");
        bits(conv, &words(layer.conv_buffer(), 0, conv.len()), "conv");
    }
    assert_eq!(s.session.last_hidden_cursor, other.last_hidden_cursor);
    if other.last_hidden_cursor.is_some() {
        bits(
            &s.session.last_pre_final_hidden,
            &other.last_pre_final_hidden,
            "last hidden",
        );
    }
}

fn logits(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), 248_320);
    assert!(a.iter().chain(b).all(|x| x.is_finite()));
    bits(a, b, "logits");
}

fn counts(s: &MetalQwen35State, blocks: u64, skips: u64) {
    let proof = s.path_proof_snapshot();
    assert_eq!(proof.prefill_kv_batch, blocks * 6);
    assert_eq!(proof.prefill_attn_batched, blocks * 6 - skips);
}

fn restore(s: &mut MetalQwen35State, tok: &BpeTokenizer, ids: &[u32], at: usize) {
    let plan = s.plan_cross_turn_reuse(SLOT, &s.cross_turn_metadata(tok), ids);
    assert_eq!(
        plan.mode,
        PrefixReuseMode::ReplayFromCheckpoint { checkpoint_len: at }
    );
    let _ = s.restore_cross_turn_prefix(SLOT, &plan).unwrap().unwrap();
    assert_eq!(s.session.position(), at);
}

fn begin(s: &mut MetalQwen35State, tok: &BpeTokenizer, ids: &[u32], start: usize) {
    s.reset_state();
    if start != 0 {
        prime(s, tok, ids, true, start);
        restore(s, tok, ids, start);
    }
    assert!(prefix_compatible(s));
    assert_eq!(compatible(s), s.engine.quant_format == QuantFormat::Q4_0);
    s.reset_path_proof_counters();
}

// Compare immediately after the KV-only boundary, before a later block can
// overwrite a bad row or hide it in the final output.
fn blocks(s: &mut MetalQwen35State, tok: &BpeTokenizer, start: usize, count: usize) {
    let ids = prompt(tok, count * 512 + 3, 0, start);
    let mut other = s.engine.new_session(s.max_context()).unwrap();
    begin(s, tok, &ids, start);
    swap(&mut s.session, &mut other);
    begin(s, tok, &ids, start);
    for (i, chunk) in ids[start..].chunks_exact(512).enumerate() {
        let pos = start + i * 512;
        s.reset_path_proof_counters();
        assert!(
            s.forward_prefill_batched_chunk(chunk, pos, false, false, false)
                .unwrap()
                .is_empty()
        );
        counts(s, 1, 0);
        swap(&mut s.session, &mut other);
        s.reset_path_proof_counters();
        assert!(
            s.prefill_chunk(chunk, pos, ChunkOutput::Prefix)
                .unwrap()
                .is_empty()
        );
        counts(s, 1, 1);
        assert_state(s, &other, pos + 512);
        assert!(s.session.last_hidden_cursor.is_none());
        swap(&mut s.session, &mut other);
    }
}

fn segment(
    s: &mut MetalQwen35State,
    tok: &BpeTokenizer,
    start: usize,
    left: usize,
    right: usize,
    skips: u64,
) {
    let ids = prompt(tok, left, right, start);
    let at = start + left;
    let mut reference = s.engine.new_session(s.max_context()).unwrap();
    begin(s, tok, &ids, start);
    // Same block boundaries and kernels as before the change, including a
    // singleton final block, which is not a one-token forward_step.
    let mut expected = Vec::new();
    for (i, chunk) in ids[start..at].chunks(512).enumerate() {
        let pos = start + i * 512;
        let emit = pos + chunk.len() == at && (right == 0 || s.session.mtp.is_some());
        expected = s
            .forward_prefill_batched_chunk(chunk, pos, false, emit, false)
            .unwrap();
    }
    let cut = s.snapshot_gdn_states_checked().unwrap();
    for (i, chunk) in ids[at..].chunks(512).enumerate() {
        let pos = at + i * 512;
        let last = pos + chunk.len() == ids.len();
        expected = s
            .forward_prefill_batched_chunk(chunk, pos, false, last, false)
            .unwrap();
    }
    let chunks = (left.div_ceil(512) + right.div_ceil(512)) as u64;
    counts(s, chunks, 0);
    swap(&mut s.session, &mut reference);
    begin(s, tok, &ids, start);
    let (actual, saved) = s
        .prefill_with_turn_checkpoint(&ids[start..], start, at)
        .unwrap();
    counts(s, chunks, skips);
    assert_eq!(saved.len, at);
    if s.engine.quant_format == QuantFormat::Q8_0 {
        assert!(matches!(&saved.snapshot, Snapshot::Host(_)));
    }
    compare_snapshot(&cut, &saved.snapshot);
    assert_state(s, &reference, ids.len());
    logits(&expected, &actual);
    let mut extended = ids;
    for id in [31, 199, 7] {
        let pos = extended.len();
        let actual = s.try_forward_step(id, pos).unwrap();
        swap(&mut s.session, &mut reference);
        let expected = s.try_forward_step(id, pos).unwrap();
        swap(&mut s.session, &mut reference);
        logits(&expected, &actual);
        extended.push(id);
        assert_state(s, &reference, extended.len());
    }
    let mut fork = extended[..=at].to_vec();
    fork[at] ^= 1;
    s.save_cross_turn_prefix(
        SLOT,
        s.cross_turn_metadata(tok),
        extended,
        None,
        Some(saved),
    )
    .unwrap();
    restore(s, tok, &fork, at);
    live(s, &cut);
    eprintln!("PREFIX_SEGMENT start={start} left={left} right={right} skips={skips}");
}

fn controls(s: &mut MetalQwen35State, ids: &[u32]) {
    assert_eq!(ids.len(), 513);
    s.reset_state();
    let all = s.forward_prefill_from(&ids[..2], 0, true).unwrap();
    assert_eq!(all.len(), 2 * 248_320);
    assert!(all.iter().all(|x| x.is_finite()));

    s.reset_state();
    s.reset_path_proof_counters();
    let (expected, hidden) = s.forward_prefill_with_hidden(ids).unwrap();
    counts(s, 2, 0);
    assert_eq!(hidden.len(), 1024);

    s.reset_state();
    s.reset_path_proof_counters();
    s.session.capture_final_hidden = true;
    logits(&expected, &s.forward_prefill_from(ids, 0, false).unwrap());
    s.session.capture_final_hidden = false;
    counts(s, 2, 0);

    s.reset_state();
    s.reset_path_proof_counters();
    let _ = s
        .forward_prefill_chunk_gdn_isolated(&ids[..512], 0, &[])
        .unwrap();
    counts(s, 1, 0);
    s.reset_path_proof_counters();
    s.traced_prefill_for_test(ids).unwrap();
    counts(s, 2, 0);

    s.reset_state();
    if !s.has_mtp() {
        return;
    }
    s.session.mtp_active = true;
    let raw = s.try_forward_prefill(ids).unwrap();
    let rows = std::mem::take(&mut s.session.mtp_prefill_hidden);
    assert_eq!(rows.len(), ids.len() * 1024);
    s.reset_state();
    s.reset_path_proof_counters();
    s.session.mtp_active = true;
    logits(&raw, &s.forward_prefill_from(ids, 0, false).unwrap());
    bits(&rows, &s.session.mtp_prefill_hidden, "active MTP");
    counts(s, 2, 0);
    s.reset_state();
}

fn failures(s: &mut MetalQwen35State, tok: &BpeTokenizer, site: &'static str) {
    use crate::forward::metal_command::fault::Injection;

    let mut cfg = GenerateConfig::default();
    cfg.temperature = 0.0;
    cfg.top_k = 0;
    cfg.top_p = 1.0;
    cfg.repetition_penalty = 1.0;
    cfg.seed = Some(7);
    cfg.enable_thinking = false;
    cfg.enable_mtp = Some(false);
    cfg.max_new_tokens = 3;
    let ids = prompt(tok, 1025, 4, 0);
    let run = |s: &mut MetalQwen35State| {
        let (run, trace) = s
            .generate_streaming_with_prefix_cache_ids_with_trace(
                SLOT,
                ids.clone(),
                tok,
                &cfg,
                |_, _| true,
                || false,
            )
            .unwrap();
        assert_eq!(run.cache.mode, PrefixReuseMode::FullRefill);
        assert_eq!(run.cache.reused_tokens, 0);
        assert_eq!(run.cache.prefetched_tokens, ids.len());
        (
            run.output.token_ids,
            run.output.text,
            run.output.stop_reason,
            trace,
        )
    };
    s.reset_state();
    s.reset_path_proof_counters();
    let expected = run(s);
    counts(s, 4, 2);
    let clean = s.cross_turn_prefix_cache.take(SLOT).unwrap();
    let keys = kv(s);
    for nth in [1, 2] {
        s.reset_state();
        s.reset_path_proof_counters();
        let fault = Injection::at(site, nth);
        let error = s
            .generate_streaming_with_prefix_cache_ids_with_trace(
                SLOT,
                ids.clone(),
                tok,
                &cfg,
                |_, _| panic!("failed prefix emitted"),
                Injection::fired,
            )
            .err()
            .unwrap();
        fault.check(0);
        assert!(error.to_string().contains(site), "{error}");
        counts(s, nth as u64, nth as u64);
        assert_eq!(s.session.position(), 0);
        assert!(s.session.last_hidden_cursor.is_none());
        assert!(s.cross_turn_prefix_cache.get(SLOT).is_none());
        assert_eq!(run(s), expected);
        let entry = s.cross_turn_prefix_cache.get(SLOT).unwrap();
        assert_eq!(entry.generic, clean.generic);
        live(s, &clean.gdn_snapshot);
        let actual = kv(s);
        assert_eq!(keys.len(), 12);
        assert_eq!(actual.len(), keys.len());
        for (x, y) in keys.iter().zip(actual) {
            bits(x, &y, "retry KV");
        }
    }
    eprintln!("PREFIX_FAILURE site={site} recovered=2");
}

fn kv_f16() -> bool {
    match std::env::var("LATTICE_KV_F16").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => panic!("set LATTICE_KV_F16=0 or 1"),
    }
}

fn check_blocks(s: &mut MetalQwen35State, tok: &BpeTokenizer, f16: bool) {
    assert_eq!(s.use_kv_f16, f16);
    assert_eq!(s.session.max_prefill, 512);
    s.path_proof_enabled = true;
    eprintln!("PREFIX_ENV f16={f16} matrix={}", s.engine.prefill_matrix);
    blocks(s, tok, 0, 19);
    blocks(s, tok, START, 2);
    for (left, skips) in [
        (64, 0),
        (74, 0),
        (511, 0),
        (512, 0),
        (513, 1),
        (1023, 1),
        (1024, 1),
        (1025, 2),
        (10_000, 19),
    ] {
        segment(s, tok, 0, left, 0, skips);
    }
    segment(s, tok, 0, 9996, 4, 19);
    segment(s, tok, START, 1025, 4, 2);
    controls(s, &prompt(tok, 513, 0, 0));
}

#[test]
#[ignore = "0.8B Q4 with MTP weights and Metal"]
fn only_nonterminal_prefix_blocks_can_end_after_kv() {
    use std::path::PathBuf;

    let _gpu = gpu_test_lock();
    let dir = PathBuf::from(std::env::var_os("LATTICE_MODEL_DIR").unwrap());
    let path =
        PathBuf::from(std::env::var_os("LATTICE_TOKENIZER_DIR").unwrap()).join("tokenizer.json");
    let tok = BpeTokenizer::from_tokenizer_json(&path)
        .unwrap()
        .with_max_seq_len(WINDOW);
    let mut cfg = Qwen35Config::from_model_dir(&dir).unwrap();
    let mut s = MetalQwen35State::from_q4_dir(&dir, &path, &cfg, WINDOW).unwrap();
    assert_eq!(s.engine.quant_format, QuantFormat::Q4_0);
    assert!(s.has_mtp());
    let f16 = kv_f16();
    check_blocks(&mut s, &tok, f16);
    failures(&mut s, &tok, "prefill.mtp");
    drop(s);

    cfg.mtp_num_hidden_layers = 0;
    let mut s = MetalQwen35State::from_q4_dir(&dir, &path, &cfg, WINDOW).unwrap();
    assert!(!s.has_mtp() && s.mtp_hidden_tap().is_none());
    assert_eq!(s.use_kv_f16, f16);
    s.path_proof_enabled = true;
    segment(&mut s, &tok, START, 1024, 4, 1);
    failures(&mut s, &tok, "prefill.intermediate");
}

#[test]
#[ignore = "original 0.8B checkpoint and Metal"]
fn q8_prefix_blocks_end_after_kv_and_restored_turns_stay_split() {
    use crate::model::qwen35::Qwen35Model;

    const CAPACITY: usize = 16_384;
    let _gpu = gpu_test_lock();
    let dir = std::path::PathBuf::from(std::env::var_os("LATTICE_MODEL_DIR").unwrap());
    let tok = BpeTokenizer::from_tokenizer_json(&dir.join("tokenizer.json"))
        .unwrap()
        .with_max_seq_len(CAPACITY);
    let mut checkpoint = Qwen35Model::stage_for_metal(&dir, None).unwrap();
    let mut s = MetalQwen35State::from_staged_model(&mut checkpoint, CAPACITY).unwrap();
    assert_eq!(s.engine.quant_format, QuantFormat::Q8_0);
    assert!(!s.has_mtp());
    check_blocks(&mut s, &tok, kv_f16());
    segment(&mut s, &tok, 0, 10_082, 0, 19);
    segment(&mut s, &tok, START, 1024, 4, 1);
    segment(&mut s, &tok, START, 70, 4, 0);
    segment(&mut s, &tok, START, 512, 513, 1);
    segment(&mut s, &tok, START, 513, 513, 2);
    failures(&mut s, &tok, "prefill.intermediate");
}
