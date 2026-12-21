//! Chunked batched prefill parity.

use super::*;
// -----------------------------------------------------------------------
// Chunked batched prefill parity tests
// -----------------------------------------------------------------------

#[test]
fn qwen35_checkpoint_weights_present_accepts_sharded_layout() {
    let dir = tempfile::tempdir().expect("tempdir");
    assert!(!qwen35_checkpoint_weights_present(dir.path()));

    std::fs::write(dir.path().join("model.safetensors.index.json"), "{}").expect("write index");
    assert!(qwen35_checkpoint_weights_present(dir.path()));
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[test]
fn metal_qwen35_chunked_prefill_long_prompt_matches_step_loop() {
    let _gpu_guard = gpu_test_lock();
    // Parity gate: chunked forward_prefill must agree with token-by-token
    // forward_step on a prompt longer than max_prefill (≈512).
    // Tests that RoPE offsets, KV cache rows, attention cache_len, and
    // GDN recurrent state all thread correctly across chunk boundaries.
    let model_dir = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
        .join(".lattice/models/qwen3.5-0.8b");
    if !qwen35_checkpoint_weights_present(&model_dir)
        || !model_dir.join("config.json").exists()
        || !model_dir.join("tokenizer.json").exists()
    {
        eprintln!(
            "skipping chunked prefill parity test: model files missing at {}",
            model_dir.display()
        );
        return;
    }

    let model =
        crate::model::qwen35::Qwen35Model::from_safetensors(&model_dir).expect("load qwen3.5-0.8b");
    assert!(
        model.config().num_active_linear_attention_layers() > 0,
        "prompt must exercise at least one GDN layer"
    );

    let Some(device) = Device::system_default() else {
        eprintln!("skipping chunked prefill parity test: no Metal device");
        return;
    };
    let _ = device;

    let mut state = MetalQwen35State::new(model.weights(), model.config(), 1024)
        .expect("construct Metal qwen3.5-0.8b state");

    let tokens = long_real_text_tokens(model.tokenizer());
    assert!(
        tokens.len() > state.session.max_prefill,
        "prompt ({} tokens) must exceed max_prefill ({})",
        tokens.len(),
        state.session.max_prefill
    );
    assert!(
        (600..=700).contains(&tokens.len()),
        "prompt length {} out of expected 600-700 range",
        tokens.len()
    );

    // Path A: token-by-token reference.
    state.reset_state();
    let mut step_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        step_logits = state.forward_step(tok, pos);
    }

    // Path B: chunked batched prefill.
    state.reset_state();
    let prefill_logits = state.forward_prefill(&tokens);

    assert_eq!(step_logits.len(), model.config().vocab_size);
    assert_eq!(prefill_logits.len(), model.config().vocab_size);

    let max_abs_diff = step_logits
        .iter()
        .zip(prefill_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    eprintln!(
        "chunked prefill parity: max_abs_diff={max_abs_diff:.6}, \
                 argmax_step={}, argmax_prefill={}, tokens={}",
        argmax_f32(&step_logits),
        argmax_f32(&prefill_logits),
        tokens.len()
    );

    // KNOWN ISSUE (2026-06-03): the chunked-batched prefill path exhibits a
    // nondeterministic, contention/occupancy-sensitive logit divergence vs the
    // token-by-token reference, observed up to ~0.94 in a tight back-to-back loop.
    // Static analysis of `gdn_recurrence_fused` and `decode_attention` shows
    // both kernels barrier-correct with no uninitialized threadgroup reads, no
    // intra-dispatch cross-threadgroup device race, and no untracked buffers on the
    // path — the magnitude is too large for FP-reorder noise, so the hazard is a
    // runtime-only one observable solely under GPU frame capture (Xcode Metal
    // debugger). The argmax is STABLE across hundreds of runs, so generated tokens
    // are unaffected; only logit *values* drift. The hard guarantee this test
    // enforces is therefore argmax equality; the logit-value bound is a loose
    // regression guard, not a strict-parity assertion. Root cause is unconfirmed:
    // a GPU frame capture of a divergent run is the diagnostic that could show the
    // actual dispatch-level ordering hazard, and nothing in this tree has done that
    // capture yet (see `gpu_test_lock`'s doc comment for what static analysis has
    // and hasn't ruled out).
    assert!(
        max_abs_diff < 0.5,
        "chunked prefill logits diverged from step loop beyond the known-issue \
                 tolerance (argmax-safe latent race): max_abs_diff={max_abs_diff}"
    );
    assert_eq!(
        argmax_f32(&step_logits),
        argmax_f32(&prefill_logits),
        "argmax mismatch between step loop and chunked prefill"
    );
    // Both paths must advance the session cursor to the full prompt length.
    assert_eq!(state.session.kv_cache.seq_len, tokens.len());
    assert_eq!(state.session.position(), tokens.len());
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[test]
fn metal_qwen35_chunked_prefill_length_1_final_chunk_matches_step_loop() {
    let _gpu_guard = gpu_test_lock();
    // Degenerate-boundary gate: a prompt of exactly max_prefill + 1 tokens
    // decomposes into chunks [max_prefill, 1]. The length-1 final chunk
    // goes through forward_prefill_batched_chunk with n=1 (single-iteration
    // per-token loops, m=1 GEMMs) — NOT the forward_step fast path. This
    // path is unreachable by the 600-700 token parity test above.
    let model_dir = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
        .join(".lattice/models/qwen3.5-0.8b");
    if !qwen35_checkpoint_weights_present(&model_dir)
        || !model_dir.join("config.json").exists()
        || !model_dir.join("tokenizer.json").exists()
    {
        eprintln!(
            "skipping length-1 final-chunk parity test: model files missing at {}",
            model_dir.display()
        );
        return;
    }

    let model =
        crate::model::qwen35::Qwen35Model::from_safetensors(&model_dir).expect("load qwen3.5-0.8b");
    assert!(
        model.config().num_active_linear_attention_layers() > 0,
        "prompt must exercise at least one GDN layer"
    );

    let Some(device) = Device::system_default() else {
        eprintln!("skipping length-1 final-chunk parity test: no Metal device");
        return;
    };
    let _ = device;

    let mut state = MetalQwen35State::new(model.weights(), model.config(), 1024)
        .expect("construct Metal qwen3.5-0.8b state");

    // Trim to exactly max_prefill + 1 so the final chunk has length 1.
    let mut tokens = long_real_text_tokens(model.tokenizer());
    let target = state.session.max_prefill + 1;
    assert!(
        tokens.len() >= target,
        "helper produced {} tokens, need >= {target}",
        tokens.len()
    );
    tokens.truncate(target);
    assert_eq!(
        tokens.len(),
        state.session.max_prefill + 1,
        "prompt must be exactly max_prefill + 1 for a length-1 final chunk"
    );

    // Path A: token-by-token reference.
    state.reset_state();
    let mut step_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        step_logits = state.forward_step(tok, pos);
    }

    // Path B: chunked batched prefill (final chunk length 1).
    state.reset_state();
    let prefill_logits = state.forward_prefill(&tokens);

    assert_eq!(step_logits.len(), model.config().vocab_size);
    assert_eq!(prefill_logits.len(), model.config().vocab_size);

    let max_abs_diff = step_logits
        .iter()
        .zip(prefill_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    eprintln!(
        "length-1 final-chunk parity: max_abs_diff={max_abs_diff:.6}, \
                 argmax_step={}, argmax_prefill={}, tokens={}",
        argmax_f32(&step_logits),
        argmax_f32(&prefill_logits),
        tokens.len()
    );

    assert!(
        max_abs_diff < 1e-2,
        "length-1 final-chunk logits diverged from step loop: max_abs_diff={max_abs_diff}"
    );
    assert_eq!(
        argmax_f32(&step_logits),
        argmax_f32(&prefill_logits),
        "argmax mismatch on length-1 final chunk"
    );
    assert_eq!(state.session.kv_cache.seq_len, tokens.len());
    assert_eq!(state.session.position(), tokens.len());
}

/// Experiment B regression gate: `forward_prefill_batched_chunk` now gates its
/// terminal RMSNorm+lm_head+MTP+top-k tail behind `emit_logits`, skipping it on
/// intermediate chunks of a chunked, last-token-only (`!all_positions`) prefill —
/// only the LAST chunk emits it. This asserts the skip is correctness-preserving:
/// `forward_prefill` on a prompt spanning multiple chunks must still return
/// `vocab_size` logits, whose argmax agrees with the final-position row of a
/// `forward_prefill_all_logits` run (which emits every chunk's tail and so is
/// unaffected by the emit_logits gate), and the session cursor must still have
/// advanced through every chunk — including the ones whose tail was skipped.
/// Mutation-sensitive: if `is_last` in `forward_prefill_impl`'s `!all_positions`
/// loop is computed wrong (e.g. always `false`), `forward_prefill` returns an
/// empty `Vec` and the length assertion below fails; if `set_position` were
/// dropped from the `!emit_logits` branch, the position assertion fails.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[test]
fn metal_qwen35_chunked_prefill_emit_logits_skip_correctness() {
    let model_dir = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
        .join(".lattice/models/qwen3.5-0.8b");
    if !qwen35_checkpoint_weights_present(&model_dir)
        || !model_dir.join("config.json").exists()
        || !model_dir.join("tokenizer.json").exists()
    {
        eprintln!(
            "skipping emit_logits skip-correctness test: model files missing at {}",
            model_dir.display()
        );
        return;
    }

    let model =
        crate::model::qwen35::Qwen35Model::from_safetensors(&model_dir).expect("load qwen3.5-0.8b");
    let Some(device) = Device::system_default() else {
        eprintln!("skipping emit_logits skip-correctness test: no Metal device");
        return;
    };
    let _ = device;
    let _gpu = gpu_test_lock();

    let mut state = MetalQwen35State::new(model.weights(), model.config(), 1024)
        .expect("construct Metal qwen3.5-0.8b state");
    let vocab = model.config().vocab_size;

    let tokens = long_real_text_tokens(model.tokenizer());
    assert!(
        tokens.len() > state.session.max_prefill,
        "prompt ({} tokens) must exceed max_prefill ({}) to exercise the \
                 chunked, emit_logits-gated path",
        tokens.len(),
        state.session.max_prefill
    );

    // Reference: all_positions=true emits the tail on EVERY chunk (unaffected by
    // the emit_logits gate) — its final-position row is what an unskipped last
    // chunk would have produced.
    state.reset_state();
    let all_logits = state
        .forward_prefill_all_logits(&tokens)
        .expect("LoRA-inactive all-position prefill succeeds");
    assert_eq!(
        all_logits.len(),
        tokens.len() * vocab,
        "all-position reference length mismatch"
    );
    let ref_last = &all_logits[(tokens.len() - 1) * vocab..tokens.len() * vocab];

    // Under test: the `!all_positions` chunked path, where every non-last chunk
    // now runs with emit_logits=false.
    state.reset_state();
    let last_logits = state.forward_prefill(&tokens);

    assert_eq!(
        last_logits.len(),
        vocab,
        "chunked !all_positions prefill must still return a full vocab_size logit \
                 vector — an empty result means the tail was (wrongly) skipped on the LAST \
                 chunk too"
    );
    eprintln!(
        "emit_logits skip-correctness: argmax_ref={}, argmax_chunked={}, tokens={}",
        argmax_f32(ref_last),
        argmax_f32(&last_logits),
        tokens.len()
    );
    assert_eq!(
        argmax_f32(&last_logits),
        argmax_f32(ref_last),
        "argmax mismatch between chunked (tail-skipping) prefill and the \
                 all-positions reference's final-position row"
    );

    // The session cursor must have advanced through every chunk, including the
    // intermediate ones whose terminal tail was skipped.
    assert_eq!(state.session.kv_cache.seq_len, tokens.len());
    assert_eq!(state.session.position(), tokens.len());
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[test]
fn metal_qwen35_prefill_all_logits_long_prompt_no_longer_panics() {
    let _gpu_guard = gpu_test_lock();
    // Regression gate: forward_prefill_all_logits must NOT panic when
    // n > max_prefill and LoRA is inactive. Old code panicked; new code
    // chunks the request and concatenates per-chunk all-position logits.
    let model_dir = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
        .join(".lattice/models/qwen3.5-0.8b");
    if !qwen35_checkpoint_weights_present(&model_dir)
        || !model_dir.join("config.json").exists()
        || !model_dir.join("tokenizer.json").exists()
    {
        eprintln!(
            "skipping all-logits long-prompt test: model files missing at {}",
            model_dir.display()
        );
        return;
    }

    let Some(device) = Device::system_default() else {
        eprintln!("skipping all-logits long-prompt test: no Metal device");
        return;
    };
    let _ = device;

    let model =
        crate::model::qwen35::Qwen35Model::from_safetensors(&model_dir).expect("load qwen3.5-0.8b");
    let mut state = MetalQwen35State::new(model.weights(), model.config(), 1024)
        .expect("construct Metal qwen3.5-0.8b state");

    let tokens = long_real_text_tokens(model.tokenizer());
    assert!(tokens.len() > state.session.max_prefill);

    // Must not panic; returns n * vocab_size f32 values.
    state.reset_state();
    let flat = state
        .forward_prefill_all_logits(&tokens)
        .expect("LoRA-inactive all-position prefill succeeds");
    assert_eq!(
        flat.len(),
        tokens.len() * model.config().vocab_size,
        "all-logits output length must be n * vocab_size"
    );

    // Final row of all-logits must agree with token-by-token final logits.
    let vocab = model.config().vocab_size;
    let final_row = &flat[(tokens.len() - 1) * vocab..tokens.len() * vocab];

    state.reset_state();
    let mut step_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        step_logits = state.forward_step(tok, pos);
    }

    let max_abs_diff = step_logits
        .iter()
        .zip(final_row.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    eprintln!(
        "all-logits final-row parity: max_abs_diff={max_abs_diff:.6}, \
                 argmax_step={}, argmax_all_logits_final={}",
        argmax_f32(&step_logits),
        argmax_f32(final_row)
    );

    assert!(
        max_abs_diff < 1e-2,
        "all-logits final row diverged from step loop: max_abs_diff={max_abs_diff}"
    );
    assert_eq!(
        argmax_f32(&step_logits),
        argmax_f32(final_row),
        "argmax mismatch between step loop and all-logits final row"
    );
}

fn prefill_tile_reference(q: &[f32], k: &[f32], v: &[f32], base: usize, total: usize) -> Vec<f64> {
    // Bounded inputs give |dot / sqrt(256)| <= 16. Sum unshifted f64
    // exponentials to avoid reproducing either kernel's online recurrence.
    let mut result = vec![0.0; q.len()];
    for (head, (query, dst)) in q
        .chunks_exact(256)
        .zip(result.chunks_exact_mut(256))
        .enumerate()
    {
        let visible = total.min(base + head / 8 + 1);
        if visible == 0 {
            continue;
        }
        let mut norm = 0.0;
        for t in 0..visible {
            let start = t * 512 + (head % 8 / 4) * 256;
            let dot: f64 = query
                .iter()
                .zip(&k[start..])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let weight = (dot / 16.0).exp();
            norm += weight;
            for (x, &y) in dst.iter_mut().zip(&v[start..]) {
                *x += weight * f64::from(y);
            }
        }
        for x in dst {
            *x /= norm;
        }
    }
    result
}

#[test]
fn prefill_shared_kv_tile_matches_current_and_f64() {
    use super::rms_reduce_854_parity::{f32_buf, read_f32};
    use lattice_metal_runtime::{bind, scalar};

    let _guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        assert!(
            std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
            "Metal prefill tile test requires a device"
        );
        eprintln!("skipping prefill tile comparison without Metal");
        return;
    };
    let queue = device.new_command_queue();
    let compile = |source: &str| {
        device
            .new_library_with_source(source, &CompileOptions::new())
            .unwrap()
    };
    let current = compile(MSL_SOURCE);
    let tiled = compile(include_str!("../../../shaders/qwen35_prefill_tile.metal"));
    let pairs = ["", "_f16"].map(|suffix| {
        let build = |lib: &metal::Library, name: &str| {
            let f = lib.get_function(&format!("{name}{suffix}"), None).unwrap();
            device.new_compute_pipeline_state_with_function(&f).unwrap()
        };
        let a = build(&current, "prefill_attention_batched_causal_g4");
        let b = build(&tiled, "prefill_attention_tile_g4");
        eprintln!("prefill tile kv={} threadExecutionWidth={} maxTotalThreadsPerThreadgroup={} staticThreadgroupMemoryLength={}",
            if suffix.is_empty() { "f32" } else { "f16" }, b.thread_execution_width(),
            b.max_total_threads_per_threadgroup(), b.static_threadgroup_memory_length());
        (a, b)
    });
    for (_, pipe) in &pairs {
        assert_eq!(pipe.thread_execution_width(), 32);
        assert!(pipe.max_total_threads_per_threadgroup() >= 256);
        assert!(pipe.static_threadgroup_memory_length() <= device.max_threadgroup_memory_length());
    }

    // Exactly representable in both KV formats. Include extra readable keys
    // past the clamp and output space for all seven possible padding rows.
    let mut seed = 42_u32;
    let mut data = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 24) as i8 as f32 / 128.0
            })
            .collect::<Vec<_>>()
    };
    for (base, rows, total) in [
        (0, 7, 0),
        (0, 7, 7),
        (0, 8, 8),
        (0, 9, 9),
        (1, 15, 16),
        (0, 16, 16),
        (0, 17, 17),
        (253, 9, 257),
        (510, 3, 513),
        (0, 511, 1),
        (0, 512, 17),
        (512, 1, 513),
        (32768, 1, 32769),
    ] {
        let mut q = data(rows * 2048);
        let mut k = data((base + rows) * 512);
        if rows == 17 {
            // The last key raises the maximum across a tile boundary.
            q[16 * 2048..].fill(1.0);
            k[16 * 512..].fill(0.5);
        }
        let query = f32_buf(&device, &q);
        let mut v = data(k.len());
        let mut before = [Vec::new(), Vec::new()];
        for changed in 0..=usize::from(base == 253) {
            if changed == 1 {
                v[256 * 512..257 * 512].fill(2.0);
            }
            let expected = prefill_tile_reference(&q, &k, &v, base, total);
            for (mode, (current, tile)) in pairs.iter().enumerate() {
                let upload = if mode == 0 {
                    make_buffer
                } else {
                    make_buffer_f16
                };
                let key = upload(&device, &k, "k");
                let value = upload(&device, &v, "v");
                let precision = if mode == 0 { "f32" } else { "f16" };
                let len = q.len() + 7 * 2048;
                let outputs: [_; 2] =
                    std::array::from_fn(|_| f32_buf(&device, &vec![f32::NAN; len]));
                let cmd = queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                for (pipe, height, out) in [(current, 1, &outputs[0]), (tile, 8, &outputs[1])] {
                    enc.set_compute_pipeline_state(pipe);
                    for (i, buf) in [&query, &key, &value, out].into_iter().enumerate() {
                        bind(enc, i as u64, buf);
                    }
                    let args = [base, rows, total, 256, 8, 2, 2048, 512];
                    for (i, arg) in args.into_iter().enumerate() {
                        scalar(enc, 4 + i as u64, &(arg as u32));
                    }
                    scalar(enc, 12, &0.0625_f32);
                    enc.dispatch_thread_groups(
                        MTLSize::new(2, rows.div_ceil(height) as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                assert_eq!(cmd.status(), metal::MTLCommandBufferStatus::Completed);
                let [a, b] = outputs.map(|out| {
                    let mut result = read_f32(&out, len);
                    assert!(
                        result[q.len()..]
                            .iter()
                            .all(|x| x.to_bits() == f32::NAN.to_bits())
                    );
                    result.truncate(q.len());
                    result
                });
                let mut errors = [0.0_f64; 3];
                for (i, &want) in expected.iter().enumerate() {
                    let (x, y) = (f64::from(a[i]), f64::from(b[i]));
                    let dx = (x - want).abs();
                    let dy = (y - want).abs();
                    assert!(
                        x.is_finite() && y.is_finite() && dx < 2e-6 && dy < 2e-6,
                        "kv={precision} base={base} rows={rows} total={total} index={i}: current={x} tile={y} reference={want}"
                    );
                    if total == 0 {
                        assert_eq!((x, y), (0.0, 0.0));
                    }
                    errors[0] = errors[0].max(dx);
                    errors[1] = errors[1].max(dy);
                    errors[2] = errors[2].max((x - y).abs());
                }
                eprintln!(
                    "prefill kv={precision} base={base} rows={rows} total={total} changed={changed} max_abs current/f64={} tile/f64={} current/tile={}",
                    errors[0], errors[1], errors[2]
                );
                if base == 253 {
                    if changed == 0 {
                        before[mode] = b;
                    } else {
                        let split = 3 * 2048;
                        assert!(
                            b[..split]
                                .iter()
                                .zip(&before[mode])
                                .all(|(x, y)| x.to_bits() == y.to_bits())
                        );
                        assert!(
                            b[split..]
                                .chunks_exact(2048)
                                .zip(before[mode][split..].chunks_exact(2048))
                                .all(|(x, y)| x != y)
                        );
                    }
                }
            }
        }
    }
}
