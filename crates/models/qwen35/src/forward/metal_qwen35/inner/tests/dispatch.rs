use super::*;

/// Issue #252 (#238 follow-up): runtime capability probe for the f16
/// KV-cache Metal path. GitHub's hosted `macos-latest` runner exposes a
/// PARAVIRTUAL Metal GPU (not a real Apple7 device), so this test must
/// NOT gate on `supports_family(Apple7)` — it gates on whether the f16
/// KV kernels actually construct and execute, and fails loudly
/// (LATTICE_METAL_TEST_ENFORCE=1) instead of skip-passing when a Metal
/// device is absent.
///
/// It is opt-in by environment, not by name: `LATTICE_KV_F16` and
/// `LATTICE_METAL_PATH_PROOF` select the path being probed and must be set
/// before the state is constructed, so a run that does not set them has not
/// asked the question and reports `reason=not_configured` rather than failing.
/// `LATTICE_METAL_TEST_ENFORCE=1`, which the CI leg sets alongside both, turns
/// that same absence back into a hard failure, so the fail-closed property the
/// probe exists for is unchanged where it is actually exercised.
#[test]
fn f16_kv_metal_path_executes_and_reports_capability() {
    let _gpu_guard = gpu_test_lock();
    let enforce = std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_some();
    let Some(_) = Device::system_default() else {
        eprintln!("[METAL_F16_KV_CAPABILITY] supported=false reason=no_metal_device");
        assert!(
            !enforce,
            "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device present"
        );
        return;
    };

    // Not configured to run and configured-but-incapable are different answers, and
    // only the second one is a defect. Both variables must be read before the state is
    // built, so the test cannot set them itself: `MetalQwen35State::new` reads
    // `LATTICE_KV_F16` during construction, and setting a process-wide variable from
    // inside one test would reach every other test running beside it. So the leg that
    // wants this probe sets them, and the enforcement flag is what makes their absence
    // a failure — exactly as it does for a missing device above.
    let configured = matches!(
        std::env::var("LATTICE_KV_F16").as_deref(),
        Ok("1") | Ok("true")
    ) && matches!(
        std::env::var("LATTICE_METAL_PATH_PROOF").as_deref(),
        Ok("1") | Ok("true")
    );
    if !configured {
        eprintln!("[METAL_F16_KV_CAPABILITY] supported=false reason=not_configured");
        assert!(
            !enforce,
            "LATTICE_METAL_TEST_ENFORCE=1 but LATTICE_KV_F16 and LATTICE_METAL_PATH_PROOF \
             are not both set: the probe cannot report a capability it was never asked to \
             exercise, and skipping here would be the skip-pass this test exists to prevent"
        );
        return;
    }

    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let mut state = match MetalQwen35State::new(&weights, &cfg, 16) {
        Ok(state) => state,
        Err(err) => {
            eprintln!(
                "[METAL_F16_KV_CAPABILITY] supported=false reason=construct_failed error={err}"
            );
            panic!("f16 KV Metal capability probe failed during state construction: {err}");
        }
    };

    assert!(state.use_kv_f16, "state did not enable f16 KV cache");
    assert!(state.use_kv_f16, "KV cache layout is not f16");
    assert!(state.path_proof_enabled, "path-proof counters are disabled");

    let expected_kv_bytes = 16 * cfg.full_kv_dim() * 2;
    assert_eq!(
        state.session.kv_cache.k_bufs[0].length() as usize,
        expected_kv_bytes,
        "K cache buffer must use f16 element size"
    );

    state.reset_path_proof_counters();
    let _ = state.forward_prefill(&[1, 2, 3]);
    let decode_pos = state.session.kv_cache.seq_len;
    let _ = state.forward_step(4, decode_pos);

    let proof = state.path_proof_snapshot();
    eprintln!(
        "[METAL_F16_KV_CAPABILITY] supported=true kv_f16={} prefill_kv_batch={} prefill_attn_batched={} decode_kv_copy={} decode_attn_direct={} decode_attn_split_partial={} decode_attn_split_reduce={}",
        proof.kv_f16,
        proof.prefill_kv_batch,
        proof.prefill_attn_batched,
        proof.decode_kv_copy,
        proof.decode_attn_direct,
        proof.decode_attn_split_partial,
        proof.decode_attn_split_reduce,
    );

    assert!(proof.kv_f16, "path proof did not report kv_f16=true");
    assert!(
        proof.prefill_kv_batch > 0,
        "f16 batch KV write did not execute"
    );
    assert!(
        proof.prefill_attn_batched > 0,
        "f16 batched prefill attention did not execute"
    );
    assert!(
        proof.decode_kv_copy > 0,
        "f16 decode KV copy did not execute"
    );
    assert!(
        proof.decode_attn_direct > 0
            || (proof.decode_attn_split_partial > 0 && proof.decode_attn_split_reduce > 0),
        "f16 decode attention did not execute"
    );
}

/// Regression for the Q4 decode dispatch-geometry bug (2026-06-26).
///
/// `gemv_q4_decode` writes NR=2 output rows per threadgroup, so
/// `dispatch_matmul_q4` MUST launch `ceil(N/2)` groups. The prior `ceil(N/4)`
/// left the upper ~half of the rows unwritten — on the Q4 decode/logits path
/// (`final_logits` → `dispatch_matmul` for `QuantFormat::Q4_0`, N = vocab_size)
/// this silently corrupted every token after the first prefill token, because
/// the upper half of the vocabulary logits were never produced.
///
/// N=6 is the minimal shape that exposes it: `ceil(6/4)=2` groups write only
/// rows 0..4 (rows 4,5 dropped); `ceil(6/2)=3` groups write all 6. Pre-fill Y
/// with a sentinel and assert every row is overwritten and matches the CPU
/// dequant reference. Reverting the fix to `div_ceil(4)` fails this test.
#[test]
fn dispatch_matmul_q4_writes_all_rows() {
    let _gpu_guard = gpu_test_lock();
    // Fail closed under enforce: a CI runner that provisions a Metal GPU but
    // silently skips here would make this regression gate verify nothing —
    // the same silent-skip class as the embed parity gate (#383). The
    // dedicated macOS test step sets LATTICE_METAL_TEST_ENFORCE=1.
    //
    // Note: NO Apple7 family gate. `gemv_q4_decode` uses only `simd_sum` +
    // threadgroup memory, not the Apple7-gated `simdgroup_matrix` MMA path,
    // so it runs on GitHub's paravirtual macOS GPU (which reports a Metal
    // device but NOT Apple7). The tiled-GEMM tests below DO need Apple7 and
    // skip on CI; this decode-geometry test genuinely runs there.
    let enforce = std::env::var("LATTICE_METAL_TEST_ENFORCE").is_ok();
    let Some(device) = Device::system_default() else {
        assert!(
            !enforce,
            "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device present"
        );
        return;
    };
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let state = MetalQwen35State::new(&weights, &cfg, 4).expect("tiny MetalQwen35State fixture");

    let (n, k) = (6usize, 64usize);
    let (qw_raw, w_deq) = make_q4_weight_ref(&device, 0x0FF0_1234_u64, n, k);
    let qw = Q4WeightBuf::from_buffer(qw_raw);

    let mut xrng = 0x1234_5678_u64;
    let x: Vec<f32> = (0..k)
        .map(|_| {
            xrng = xrng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((xrng >> 11) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect();
    let x_buf = device.new_buffer_with_data(
        x.as_ptr() as *const _,
        (x.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    // Pre-fill the output with a sentinel far outside the achievable result
    // range (|y| < K = 64 here); any row left untouched keeps it.
    const SENTINEL: f32 = -123_456.0;
    let y_init = vec![SENTINEL; n];
    let y_buf = device.new_buffer_with_data(
        y_init.as_ptr() as *const _,
        (n * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    let cmd = state.engine.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    state.dispatch_matmul_q4(enc, &x_buf, &qw, &y_buf, 1, n as u32, k as u32);
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    // SAFETY: StorageModeShared, GPU work completed, size matches allocation.
    let y: &[f32] = unsafe { std::slice::from_raw_parts(y_buf.contents() as *const f32, n) };
    let y_ref = cpu_matmul_ref(&x, &w_deq, 1, n, k);

    for (row, &val) in y.iter().enumerate() {
        assert!(
            val.to_bits() != SENTINEL.to_bits(),
            "row {row} of {n} never written — dispatch grid under-covers \
             gemv_q4_decode (NR=2 rows/group). This is the P0 decode-geometry bug."
        );
    }
    let diff = max_abs_diff(y, &y_ref);
    assert!(
        diff < 1e-3,
        "dispatch_matmul_q4 result diverges from CPU dequant ref: max_abs_diff={diff:.4e}"
    );
}

/// Projecting Q8_0 head rows gathered into a compact buffer, in caller order,
/// must give the same bits as those rows of the full-vocabulary projection of
/// the same post-norm row.
///
/// `gemv_q8_decode` reads each output's weights at `r * row_bytes`, so source
/// says yes; whether the compiled kernel agrees is measured here. It covers
/// widths 1 and 255, rows moved between the two output slots of a threadgroup,
/// an activation read at a nonzero row offset, and disjoint output ranges
/// whose guard words must stay untouched.
///
/// Without `LATTICE_METAL_TEST_ENFORCE` the test returns early and reports a
/// pass when there is no Metal device or the fixture resolves a format other
/// than Q8_0. Only a pass with that variable set shows the comparison ran.
#[test]
fn gathered_q8_head_rows_match_full_projection_bitwise() {
    let _gpu_guard = gpu_test_lock();
    let enforce = std::env::var("LATTICE_METAL_TEST_ENFORCE").is_ok();
    let Some(device) = Device::system_default() else {
        assert!(
            !enforce,
            "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device present"
        );
        return;
    };
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let state = MetalQwen35State::new(&weights, &cfg, 4).expect("tiny MetalQwen35State fixture");
    if !matches!(state.engine.quant_format, QuantFormat::Q8_0) {
        assert!(
            !enforce,
            "this test measures the Q8_0 head, but the fixture resolved another format"
        );
        return;
    }

    // Hidden width 1,024 matches the decision checkpoint: each lane owns one block.
    let (vocab, k) = (515usize, 1024usize);
    let row_bytes = k / 32 * 34;
    let (packed, _) = super::checkpoint_refusals::make_q8_weight_bytes(0xD1_0005_u64, vocab, k);
    assert_eq!(packed.len(), vocab * row_bytes);
    let head = Q4WeightBuf::from_buffer(device.new_buffer_with_data(
        packed.as_ptr() as *const _,
        packed.len() as u64,
        MTLResourceOptions::StorageModeShared,
    ));

    let mut xrng = 0x0D1A_11CE_u64;
    let rows_x: Vec<f32> = (0..5 * k)
        .map(|_| {
            xrng = xrng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((xrng >> 11) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect();
    let x_buf = device.new_buffer_with_data(
        rows_x.as_ptr() as *const _,
        (rows_x.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let x_offset = (3 * k * 4) as u64;

    const SENTINEL: f32 = -123_456.0;
    let full_init = vec![SENTINEL; vocab];
    let full_buf = device.new_buffer_with_data(
        full_init.as_ptr() as *const _,
        (vocab * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    // An odd row into an even slot, the last (even) row, and 255 rows in a
    // stride-7 order that mixes both slot moves. Guards sit at 0, 2, 4 and 260.
    let wide: Vec<usize> = (0..255).map(|j| (j * 7 + 3) % vocab).collect();
    let picks: [(Vec<usize>, usize); 3] = [(vec![vocab - 2], 1), (vec![vocab - 1], 3), (wide, 5)];
    let guards = [0usize, 2, 4, 260];
    let out_len = 261usize;
    let out_init = vec![SENTINEL; out_len];
    let out_buf = device.new_buffer_with_data(
        out_init.as_ptr() as *const _,
        (out_len * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    let compact: Vec<Q4WeightBuf> = picks
        .iter()
        .map(|(rows, _)| {
            let mut bytes = Vec::with_capacity(rows.len() * row_bytes);
            for &t in rows {
                let src = t * row_bytes;
                bytes.extend_from_slice(&packed[src..src + row_bytes]);
            }
            Q4WeightBuf::from_buffer(device.new_buffer_with_data(
                bytes.as_ptr() as *const _,
                bytes.len() as u64,
                MTLResourceOptions::StorageModeShared,
            ))
        })
        .collect();

    let cmd = state.engine.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    state.dispatch_gemm(
        enc,
        &x_buf,
        x_offset,
        &head,
        &full_buf,
        0,
        1,
        vocab as u32,
        k as u32,
    );
    for ((rows, off), qw) in picks.iter().zip(&compact) {
        state.dispatch_gemm(
            enc,
            &x_buf,
            x_offset,
            qw,
            &out_buf,
            (*off * 4) as u64,
            1,
            rows.len() as u32,
            k as u32,
        );
    }
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    // SAFETY: StorageModeShared, GPU work completed, lengths match the allocations.
    let full: &[f32] =
        unsafe { std::slice::from_raw_parts(full_buf.contents() as *const f32, vocab) };
    // SAFETY: as above.
    let out: &[f32] =
        unsafe { std::slice::from_raw_parts(out_buf.contents() as *const f32, out_len) };

    for (t, v) in full.iter().enumerate() {
        assert!(
            v.is_finite() && v.to_bits() != SENTINEL.to_bits(),
            "full projection row {t} not written or not finite: {v}"
        );
    }
    for (rows, off) in &picks {
        for (j, &t) in rows.iter().enumerate() {
            assert_eq!(
                out[off + j].to_bits(),
                full[t].to_bits(),
                "width {} compact row {j} (vocabulary row {t}): {} against {}",
                rows.len(),
                out[off + j],
                full[t]
            );
        }
    }
    for g in guards {
        assert_eq!(
            out[g].to_bits(),
            SENTINEL.to_bits(),
            "guard word {g} was overwritten"
        );
    }
}
