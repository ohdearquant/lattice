use super::*;

#[test]
fn checkpoint_layout_rejects_incompatible_shapes_and_overflow() {
    let mut cfg = Qwen35Config::qwen35_0_8b();
    cfg.vocab_size = 8192;
    let p = MetalQwen35State::make_gdn_chunk_params(&cfg, 64).unwrap();
    let g = MetalGdnStateGeometry {
        architectural_layers: 17,
        active_layers: 7,
        allocated_layers: 7,
        qkv_dim: p.qkv_dim as usize,
        conv_history: cfg.linear_conv_kernel_dim - 1,
        value_heads: p.num_value_heads as usize,
        key_dim: p.key_dim as usize,
        value_dim: p.value_dim as usize,
    };
    let layout = Layout::checked(p, g).unwrap();
    let matrix = g.matrix_elements_per_layer() as u64 * 4;
    let conv = g.conv_elements_per_layer() as u64 * 4;
    assert_eq!(layout.len() as u64 * 4, 7 * (matrix + conv));
    assert!(layout.matches(matrix, conv));
    assert!(!layout.matches(matrix - 1, conv));
    assert!(!layout.matches(matrix, conv + 1));
    let altered = GdnChunkParams {
        key_dim: p.key_dim / 2,
        value_dim: p.value_dim * 2,
        ..p
    };
    assert!(Layout::checked(altered, g).is_none());
    for (active, allocated, total) in [
        (0, 0, 17),
        (7, 8, 17),
        (8, 7, 17),
        (8, 8, 7),
        (16_384, 16_384, 16_384),
    ] {
        let bad = MetalGdnStateGeometry {
            active_layers: active,
            allocated_layers: allocated,
            architectural_layers: total,
            ..g
        };
        assert!(Layout::checked(p, bad).is_none());
    }
}

#[test]
fn incomplete_or_reordered_layers_cannot_publish_a_checkpoint() {
    let layout = Layout {
        layers: 3,
        matrix: 8,
        conv: 2,
    };
    for order in [&[0, 2, 1, 2][..], &[0, 0, 1, 2], &[0, 1, 2, 3], &[0, 1]] {
        let next = Cell::new(Some(0));
        for &i in order {
            let _ = layout.claim(&next, i);
        }
        assert_ne!(next.get(), Some(layout.layers));
    }
    let next = Cell::new(Some(0));
    for i in 0..layout.layers {
        assert_eq!(layout.claim(&next, i), Some(i as u32 * 10));
    }
    assert_eq!(next.get(), Some(layout.layers));
}

#[cfg(feature = "bench-internals")]
mod with_model {
    use super::*;
    use crate::attention::gdn::GdnSnapshot;
    use lattice_compute::kv_cache::{CrossTurnSlotId, PrefixReuseMode};
    use lattice_metal_runtime::measurement::gpu_test_lock;

    const START: usize = 33;
    const CAP: usize = 256;
    const SLOT: CrossTurnSlotId = CrossTurnSlotId::DEFAULT;

    fn words(buf: &Buffer, start: usize, n: usize) -> Vec<f32> {
        assert!(n > 0 && (start + n) * 4 <= buf.length() as usize);
        // SAFETY: only used after a blocking completion, buffers are shared and the range is checked.
        unsafe { read_buffer_offset(buf, start, n) }
    }

    fn bits(a: &[f32], b: &[f32], name: &str) {
        assert_eq!(a.len(), b.len(), "{name} length");
        assert!(!a.is_empty());
        assert_eq!(
            a.iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count(),
            0,
            "{name}"
        );
    }

    fn compare_snapshot(old: &GdnSnapshot, new: &Snapshot) {
        assert!(!old.is_empty());
        let check = |i: usize, s: &[f32], c: &[f32]| {
            bits(&old[i].0, s, "cut S");
            bits(&old[i].1, c, "cut conv");
        };
        match new {
            Snapshot::Host(rows) => {
                assert_eq!(rows.len(), old.len());
                for (i, (s, c)) in rows.iter().enumerate() {
                    check(i, s, c);
                }
            }
            Snapshot::Shared(packed) => {
                assert_eq!(packed.layout.layers, old.len());
                assert_eq!(packed.buffer.allocated_size(), 20_201_472);
                for (i, (s, c)) in packed.layers().enumerate() {
                    check(i, s, c);
                }
            }
        }
    }

    fn live(state: &MetalQwen35State, old: &GdnSnapshot) {
        assert_eq!(old.len(), state.session.gdn_gpu_state.len());
        for ((s, conv), layer) in old.iter().zip(state.session.gdn_gpu_state.layers()) {
            bits(s, &words(layer.s_matrix(), 0, s.len()), "live S");
            bits(
                conv,
                &words(layer.conv_buffer(), 0, conv.len()),
                "live conv",
            );
        }
    }

    fn kv(state: &MetalQwen35State) -> Vec<Vec<f32>> {
        let kv = &state.session.kv_cache;
        let n = state.session.position() * kv.kv_dim / if state.use_kv_f16 { 2 } else { 1 };
        kv.k_bufs
            .iter()
            .chain(&kv.v_bufs)
            .map(|b| words(b, 0, n))
            .collect()
    }

    fn prime(
        state: &mut MetalQwen35State,
        tok: &BpeTokenizer,
        prompt: &[u32],
        replay: bool,
        start: usize,
    ) {
        state.reset_state();
        let mut shared = prompt[..start].to_vec();
        let _ = state.forward_prefill_from(&shared, 0, false).unwrap();
        let cut = replay.then(|| {
            let snapshot = Snapshot::Host(state.snapshot_gdn_states_checked().unwrap());
            let divergent = [prompt[start] ^ 1, 17, 18, 19];
            let _ = state
                .forward_prefill_from(&divergent, start, false)
                .unwrap();
            shared.extend(divergent);
            MetalGdnCheckpoint {
                len: start,
                snapshot,
            }
        });
        state
            .save_cross_turn_prefix(SLOT, state.cross_turn_metadata(tok), shared, None, cut)
            .unwrap();
    }

    struct Reply {
        output: GenerateOutput,
        trace: crate::decoder::driver::DriverTrace,
        deltas: Vec<(String, u32)>,
    }

    fn generate(
        state: &mut MetalQwen35State,
        tok: &BpeTokenizer,
        ids: &[u32],
        replay: bool,
        control: Control,
        start: usize,
    ) -> Result<Reply, InferenceError> {
        let mut cfg = GenerateConfig::default();
        cfg.temperature = 0.0;
        cfg.top_k = 1;
        cfg.top_p = 1.0;
        cfg.repetition_penalty = 1.0;
        cfg.seed = Some(7);
        cfg.enable_thinking = false;
        cfg.enable_mtp = Some(false);
        cfg.max_new_tokens = 4;
        let mut deltas = vec![];
        prime(state, tok, ids, replay, start);
        if state.engine.prefill_matrix {
            state.path_proof_enabled = true;
            state.reset_path_proof_counters();
            assert!(ATTENTION.replace(Some(Vec::with_capacity(12))).is_none());
        }
        CONTROL.set(control);
        let result = state.generate_streaming_with_prefix_cache_ids_with_trace(
            SLOT,
            ids.to_vec(),
            tok,
            &cfg,
            |s, id| {
                deltas.push((s.to_owned(), id));
                true
            },
            || false,
        );
        CONTROL.set(Control::Normal);
        if state.engine.prefill_matrix {
            state.path_proof_enabled = false;
        }
        let (run, trace) = result?;
        assert_eq!(run.cache.slot_id, SLOT);
        let expected = if replay {
            PrefixReuseMode::ReplayFromCheckpoint {
                checkpoint_len: start,
            }
        } else {
            PrefixReuseMode::ExactAppend
        };
        assert_eq!(run.cache.mode, expected);
        assert_eq!(run.cache.prompt_tokens, ids.len());
        assert_eq!(run.cache.reused_tokens, start);
        assert_eq!(run.cache.prefetched_tokens, ids.len() - start);
        Ok(Reply {
            output: run.output,
            trace,
            deltas,
        })
    }

    fn prompt(tok: &BpeTokenizer, left: usize, right: usize, start: usize) -> Vec<u32> {
        let at = start + left;
        let mut ids: Vec<_> = (0..at + right)
            .map(|i| ((i * 193 + 7) % 12289) as u32)
            .collect();
        let opener = ChatPromptEncoder::new(tok).generation_open_ids();
        assert!(!opener.is_empty());
        ids[at - opener.len()..at].copy_from_slice(&opener);
        ids
    }

    // Both calls consume a real entry and leave a new one. Compare the cut
    // before checking any downstream effects so an off-by-one is localized.
    fn sample(
        state: &mut MetalQwen35State,
        tok: &BpeTokenizer,
        left: usize,
        right: usize,
        replay: bool,
    ) {
        sample_at(state, tok, START, left, right, replay, None);
    }

    fn sample_at(
        state: &mut MetalQwen35State,
        tok: &BpeTokenizer,
        start: usize,
        left: usize,
        right: usize,
        replay: bool,
        widths: Option<[u32; 2]>,
    ) {
        assert_eq!(state.engine.prefill_matrix, widths.is_some());
        let ids = prompt(tok, left, right, start);
        let at = start + left;
        let want = generate(state, tok, &ids, replay, Control::TwoParts, start).unwrap();
        if let Some(pair) = widths {
            check_calls(state, start, left, right, pair, true);
        }
        let old = state.cross_turn_prefix_cache.take(SLOT).unwrap();
        let expected_kv = kv(state);
        let got = generate(state, tok, &ids, replay, Control::Normal, start).unwrap();
        if let Some(pair) = widths {
            check_calls(state, start, left, right, pair, false);
        }
        let entry = state.cross_turn_prefix_cache.get(SLOT).unwrap();
        let expected = old.checkpoints.iter().find(|c| c.len == at).unwrap();
        let Snapshot::Host(reference) = &expected.snapshot else {
            panic!("two-part checkpoint")
        };
        let cut = entry.checkpoints.iter().find(|c| c.len == at).unwrap();
        let captured = matches!(&cut.snapshot, Snapshot::Shared(_));
        assert_eq!(captured, left >= 2 && right >= 2);
        compare_snapshot(reference, &cut.snapshot);
        assert_eq!(entry.checkpoints.len(), old.checkpoints.len());
        for (a, b) in entry.checkpoints.iter().zip(&old.checkpoints) {
            assert_eq!(a.len, b.len);
            if a.len != at {
                let Snapshot::Host(prior) = &b.snapshot else {
                    panic!("prior host checkpoint")
                };
                compare_snapshot(prior, &a.snapshot);
            }
        }
        assert_eq!(entry.generic, old.generic);
        assert_eq!(state.session.position(), entry.generic.represented_len);
        live(state, &old.gdn_snapshot);
        for ((s, c), (x, y)) in old.gdn_snapshot.iter().zip(&entry.gdn_snapshot) {
            bits(s, x, "terminal S");
            bits(c, y, "terminal conv");
        }
        assert_eq!(expected_kv.len(), 12);
        for (before, now) in expected_kv.iter().zip(kv(state)) {
            bits(before, &now, "live KV");
        }
        assert_eq!(got.trace, want.trace);
        assert_eq!(got.deltas, want.deltas);
        assert_eq!(got.output.token_ids, want.output.token_ids);
        assert_eq!(got.output.generated_tokens, want.output.generated_tokens);
        assert_eq!(got.output.text, want.output.text);
        assert_eq!(got.output.stop_reason, want.output.stop_reason);
        assert_eq!(got.output.stopped, want.output.stopped);
        assert_eq!(got.output.prompt_tokens, want.output.prompt_tokens);
        if (left, right, replay) == (60, 4, false) {
            let Snapshot::Shared(mut invalid) = cut.snapshot.clone() else {
                panic!("expected shared checkpoint");
            };
            invalid.layout.layers -= 1;
            assert!(Snapshot::Shared(invalid).restore(state).is_err());
            live(state, &old.gdn_snapshot);
        }

        let mut fork = ids[..at].to_vec();
        fork.push(ids[at] ^ 1);
        let plan = state.plan_cross_turn_reuse(SLOT, &state.cross_turn_metadata(tok), &fork);
        assert_eq!(
            plan.mode,
            PrefixReuseMode::ReplayFromCheckpoint { checkpoint_len: at }
        );
        let _ = state
            .restore_cross_turn_prefix(SLOT, &plan)
            .unwrap()
            .unwrap();
        assert_eq!(state.session.position(), at);
        live(state, reference);
        eprintln!(
            "TURN_CUT left={left} right={right} replay={replay} at={at} reused={start} captured={captured} ids={:?}",
            got.output.token_ids
        );
    }

    fn matrix_cases(state: &mut MetalQwen35State, tok: &BpeTokenizer) {
        let at_48 = if state.use_kv_f16 { 2 } else { 4 };
        for (start, left, right, replay, widths) in [
            (800, 60, 4, false, [4, 2]),
            (786, 70, 4, true, [4, 2]),
            (197, 59, 4, false, [4, 0]),
            (204, 36, 16, true, [0, 2]),
            (192, 60, 4, false, [0, 0]),
            (800, 32, 4, true, [2, 2]),
            (800, 48, 4, false, [at_48, 2]),
            (800, 52, 4, true, [4, 2]),
        ] {
            sample_at(state, tok, start, left, right, replay, Some(widths));
        }
        eprintln!("TURN_MATRIX_DONE cases=8");
    }

    fn check_calls(
        state: &MetalQwen35State,
        start: usize,
        left: usize,
        right: usize,
        widths: [u32; 2],
        split: bool,
    ) {
        let calls = ATTENTION.take().expect("no attention dispatch trace");
        let joined = !split && widths == [0, 0];
        let proof = state.path_proof_snapshot();
        let kv = if split { 12 } else { 6 };
        let count = if split {
            12
        } else if joined {
            6
        } else {
            11
        };
        assert_eq!(proof.kv_f16, state.use_kv_f16);
        assert_eq!(proof.prefill_kv_batch, kv, "KV batches");
        assert_eq!(
            proof.prefill_attn_batched, count as u64,
            "attention batches"
        );
        assert_eq!(calls.len(), count, "recorded attention dispatches");
        for (i, call) in calls.into_iter().enumerate() {
            let final_tail = !split && i + 1 == count;
            let first = if split {
                i < 6
            } else {
                !final_tail && i.is_multiple_of(2)
            };
            let expected = if joined && !final_tail {
                (start, left + right, 0, 0)
            } else if first {
                (start, left, widths[0], 0)
            } else {
                let offset = if split { 0 } else { (left * 2048 * 4) as u64 };
                (start + left, right, widths[1], offset)
            };
            assert_eq!(call, expected, "attention call {i} split={split}");
        }
        eprintln!(
            "TURN_MATRIX start={start} left={left} right={right} split={split} widths={widths:?} kv={kv} attn={count}"
        );
    }

    #[test]
    #[ignore = "local 0.8B Q4 checkpoint and Metal"]
    fn assistant_checkpoint_matches_split_prefill_and_restores_the_same_state() {
        use std::path::PathBuf;
        let dir = PathBuf::from(std::env::var_os("LATTICE_MODEL_DIR").unwrap());
        let path = PathBuf::from(std::env::var_os("LATTICE_TOKENIZER_DIR").unwrap())
            .join("tokenizer.json");
        let matrix = match std::env::var_os("LATTICE_QWEN35_PREFILL_MATRIX").as_deref() {
            None => false,
            Some(v) if v == "0" => false,
            Some(v) if v == "1" => true,
            _ => panic!("select the tested attention path with 0 or 1"),
        };
        let capacity = if matrix { 896 } else { CAP };
        let tokenizer = BpeTokenizer::from_tokenizer_json(&path)
            .unwrap()
            .with_max_seq_len(capacity);
        let cfg = Qwen35Config::from_model_dir(&dir).unwrap();
        let _gpu = gpu_test_lock();
        let mut state = MetalQwen35State::from_q4_dir(&dir, &path, &cfg, capacity).unwrap();
        let f16 = match std::env::var("LATTICE_KV_F16").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => panic!("select a KV precision"),
        };
        assert_eq!(state.use_kv_f16, f16);
        assert!(compatible(&state));
        let layout = Layout::for_state(&state, 64).unwrap();
        let bytes = layout.len() * size_of::<f32>();
        assert_eq!(bytes, 20_201_472);
        eprintln!("TURN_ENV f16={f16} charge={bytes} mtp={}", state.has_mtp());
        assert_eq!(state.engine.prefill_matrix, matrix);
        if matrix {
            matrix_cases(&mut state, &tokenizer);
            return;
        }
        sample(&mut state, &tokenizer, 60, 4, false);
        sample(&mut state, &tokenizer, 70, 4, true);
        for n in 1..=80 {
            sample(&mut state, &tokenizer, n, 4, false);
            sample(&mut state, &tokenizer, 60, n, true);
        }
        for n in 1..=3 {
            sample(&mut state, &tokenizer, 1, n, false);
        }
        let ids = prompt(&tokenizer, 60, 4, START);
        prime(&mut state, &tokenizer, &ids, false, START);
        let too_many = state.session.max_prefill + 1;
        for (start, left, total) in [
            (0, 60, 64),
            (START + 1, 60, 64),
            (START, 1, 1),
            (START, 64, 64),
            (START, 1, 4),
            (START, 60, 61),
            (START, 60, too_many),
        ] {
            assert!(destination(&state, start, left, total).is_none());
        }
        state.use_gdn_chunked = false;
        assert!(destination(&state, START, 60, 64).is_none());
        state.use_gdn_chunked = true;
        let failure = generate(
            &mut state,
            &tokenizer,
            &ids,
            true,
            Control::OmitLastLayer,
            START,
        )
        .err();
        assert!(
            failure
                .unwrap()
                .to_string()
                .contains("turn checkpoint capture failed")
        );
        assert!(state.cross_turn_prefix_cache.get(SLOT).is_none());
        assert_eq!(state.session.position(), 0);
        sample(&mut state, &tokenizer, 60, 4, true);
        eprintln!("TURN_DONE cases=166 fallback=5 guards=8 injected_failures=1");
    }

    mod prefix_blocks;
}

#[test]
fn prefix_chunk_keeps_the_final_block_even_without_logits() {
    use ChunkOutput::{Last, Layers, Prefix};

    for (len, skips) in [
        (511usize, 0),
        (512, 0),
        (513, 1),
        (1023, 1),
        (1024, 1),
        (1025, 2),
        (10_000, 19),
    ] {
        for emit in [false, true] {
            let mut remaining = len;
            let mut selected = 0;
            while remaining != 0 {
                let rows = remaining.min(512);
                remaining -= rows;
                let output = ChunkOutput::prefix(rows, remaining == 0, emit);
                if remaining == 0 {
                    assert_eq!(output, if emit { Last } else { Layers });
                } else {
                    assert_eq!(output, Prefix);
                    selected += 1;
                }
            }
            assert_eq!(selected, skips);
        }
    }
    for rows in [1, 2, 64, 74, 511] {
        assert_eq!(ChunkOutput::prefix(rows, false, true), Layers);
    }
}
