use super::*;

#[test]
fn metal_gdn_state_pairs_buffers_with_explicit_geometry() {
    let _guard = gpu_test_lock();
    let enforce = std::env::var("LATTICE_METAL_TEST_ENFORCE").is_ok();
    let Some(device) = metal::Device::system_default() else {
        assert!(
            !enforce,
            "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device present"
        );
        return;
    };
    let (mut cfg, weights) = tiny_hybrid_fixture();
    cfg.layer_mask[1] = false;
    let allocated_layers = cfg.num_active_linear_attention_layers();

    let active_state = MetalGdnState::new(&device, &cfg, allocated_layers);
    let geometry = active_state.geometry();

    assert_eq!(geometry.architectural_layers, 3);
    assert_eq!(geometry.active_layers, 2);
    assert_eq!(geometry.allocated_layers, 2);
    assert_eq!(active_state.len(), 2);
    assert_eq!(active_state.precision(), MetalGdnStatePrecision::F32);
    assert_eq!(geometry.qkv_dim, cfg.linear_qkv_dim());
    assert_eq!(
        geometry.conv_history,
        cfg.linear_conv_kernel_dim.saturating_sub(1)
    );
    assert_eq!(geometry.value_heads, cfg.linear_num_value_heads());
    assert_eq!(geometry.key_dim, cfg.linear_key_head_dim);
    assert_eq!(geometry.value_dim, cfg.linear_value_head_dim);

    for (index, layer) in active_state.layers().enumerate() {
        assert_eq!(layer.conv_buffer().label(), format!("gdn_conv_{index}"));
        assert_eq!(layer.s_matrix().label(), format!("gdn_s_{index}"));
        assert_eq!(
            layer.conv_buffer().length(),
            (geometry.conv_elements_per_layer() * std::mem::size_of::<f32>()) as u64
        );
        assert_eq!(
            layer.s_matrix().length(),
            (geometry.matrix_elements_per_layer() * std::mem::size_of::<f32>()) as u64
        );
    }

    let in_memory_state =
        MetalQwen35State::new(&weights, &cfg, 32).expect("pruned tiny hybrid fixture");
    let in_memory_geometry = in_memory_state.session.gdn_gpu_state.geometry();
    assert_eq!(in_memory_geometry.architectural_layers, 3);
    assert_eq!(in_memory_geometry.active_layers, 2);
    assert_eq!(in_memory_geometry.allocated_layers, 3);
    assert_eq!(in_memory_state.session.gdn_gpu_state.len(), 3);
}

#[test]
fn metal_gdn_state_layer_index_drives_each_real_recurrence_pair() {
    let _guard = gpu_test_lock();
    let enforce = std::env::var("LATTICE_METAL_TEST_ENFORCE").is_ok();
    let Some(_) = metal::Device::system_default() else {
        assert!(
            !enforce,
            "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device present"
        );
        return;
    };
    let (cfg, weights) = tiny_hybrid_fixture();
    let mut state = MetalQwen35State::new(&weights, &cfg, 32).expect("tiny hybrid fixture");

    for (index, layer) in state.session.gdn_gpu_state.layers().enumerate() {
        for (buffer, seed) in [
            (layer.conv_buffer(), -(index as f32 + 1.0)),
            (layer.s_matrix(), index as f32 + 1.0),
        ] {
            let elements = (buffer.length() / std::mem::size_of::<f32>() as u64) as usize;
            // SAFETY: StorageModeShared; no command buffer is in flight in this test.
            unsafe {
                let values =
                    std::slice::from_raw_parts_mut(buffer.contents().cast::<f32>(), elements);
                values.fill(seed);
            }
        }
    }

    let read_layers = |state: &MetalQwen35State| {
        state
            .session
            .gdn_gpu_state
            .layers()
            .map(|layer| {
                [layer.s_matrix(), layer.conv_buffer()].map(|buffer| {
                    let elements = (buffer.length() / std::mem::size_of::<f32>() as u64) as usize;
                    // SAFETY: StorageModeShared; the preceding command buffer completed.
                    unsafe {
                        std::slice::from_raw_parts(buffer.contents().cast::<f32>(), elements)
                            .to_vec()
                    }
                })
            })
            .collect::<Vec<_>>()
    };

    let before = read_layers(&state);
    let _ = state.forward_step_gdn_only(1, 0).unwrap();
    let after = read_layers(&state);

    assert_eq!(before.len(), state.session.gdn_gpu_state.len());
    assert_eq!(after.len(), before.len());
    for (index, (before_layer, after_layer)) in before.iter().zip(&after).enumerate() {
        assert_ne!(
            after_layer[0], before_layer[0],
            "real recurrence must update layer {index}'s paired S matrix"
        );
        assert_ne!(
            after_layer[1], before_layer[1],
            "real recurrence must update layer {index}'s paired conv history"
        );
    }
}

#[test]
fn forward_step_gdn_only_does_not_advance_kv_cache() {
    let _gpu_guard = gpu_test_lock();
    let Some(_) = metal::Device::system_default() else {
        return;
    };
    let (cfg, weights) = tiny_hybrid_fixture();
    let mut state = MetalQwen35State::new(&weights, &cfg, 32).expect("tiny hybrid fixture");

    let seq_len_before = state.session.kv_cache.seq_len;
    let logits = state.forward_step_gdn_only(0, 0).unwrap();

    assert_eq!(
        state.session.kv_cache.seq_len, seq_len_before,
        "forward_step_gdn_only must not advance KV cache"
    );
    assert_eq!(
        logits.len(),
        cfg.vocab_size,
        "forward_step_gdn_only must return vocab_size logits"
    );
}

#[test]
fn forward_step_gdn_only_returns_finite_logits() {
    let _gpu_guard = gpu_test_lock();
    let Some(_) = metal::Device::system_default() else {
        return;
    };
    let (cfg, weights) = tiny_hybrid_fixture();
    let mut state = MetalQwen35State::new(&weights, &cfg, 32).expect("tiny hybrid fixture");

    let logits = state.forward_step_gdn_only(1, 0).unwrap();
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "all GDN-only logits must be finite"
    );
}

/// Mutation-sensitive guard for the GDN decode decay-gate clamp.
///
/// When `a_log > ~88`, the kernel's `exp(a_log)` overflows to `+inf`; when
/// `alpha + dt_bias` drives softplus to exactly `0.0`, the *unclamped*
/// product is `inf * 0 = NaN`, which poisons the recurrent state and every
/// subsequent logit (coherent-early / garbage-late on long generations).
/// The fix mirrors the CPU `compute_decay_gate` clamp (`exp(a_log).min(MAX)`).
/// This test FAILS (non-finite logits) if the decode clamp is reverted and
/// PASSES once it is present.
#[test]
fn forward_step_gdn_only_decay_gate_clamps_overflow() {
    let Some(_) = metal::Device::system_default() else {
        return;
    };
    let _guard = gpu_test_lock();
    let (cfg, mut weights) = tiny_hybrid_fixture();

    // Drive every GDN head into the overflow corner: a_log huge (exp -> +inf)
    // and dt_bias very negative (softplus -> 0). Unclamped: inf * 0 = NaN.
    for (attn, _) in weights.layers.iter_mut() {
        if let AttentionWeights::Linear(gdn) = attn {
            for a in gdn.a_log.iter_mut() {
                *a = 100.0;
            }
            for b in gdn.dt_bias.iter_mut() {
                *b = -200.0;
            }
        }
    }

    let mut state = MetalQwen35State::new(&weights, &cfg, 32).expect("tiny hybrid fixture");
    let logits = state.forward_step_gdn_only(1, 0).unwrap();

    assert!(
        logits.iter().all(|v| v.is_finite()),
        "GDN decode decay-gate must clamp exp(a_log) to finite; got non-finite \
             logits (inf * 0 = NaN poison) — the decode clamp was reverted"
    );
}

/// The weight the GPU reads back for the first element of `block` once the
/// engine has packed it in `format`.
fn engine_format_first_weight(format: QuantFormat, block: &[f32]) -> f32 {
    match format {
        QuantFormat::Q8_0 => {
            let packed = quantize_row_q8_0(block).expect("finite fixture block");
            let scale = half::f16::from_bits(u16::from_ne_bytes([packed[0], packed[1]])).to_f32();
            f32::from(packed[2] as i8) * scale
        }
        QuantFormat::Q4_0 => {
            let packed = quantize_row_q4_0(block).expect("finite fixture block");
            lattice_weights::q4_weights::dequantize_row_q4_0(&packed, QK4_0)[0]
        }
    }
}

#[test]
fn test_metal_qwen35_golden_logit_snapshot_forward_step_token_42_pos_0() {
    let _gpu_guard = gpu_test_lock();
    let Some(_) = Device::system_default() else {
        return;
    };
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let mut state = MetalQwen35State::new(&weights, &cfg, 16)
        .expect("tiny MetalQwen35State fixture constructs");

    let logits = state.forward_step(42, 0);
    assert_eq!(logits.len(), cfg.vocab_size);
    let actual = &logits[..10];
    // Math: token 42's embedding is one-hot: x[0]=1.0, x[1..]=0.0.
    // All attention and FFN weights are zero → residual stream equals the
    // raw embedding at every stage. final_norm then applies the shifted
    // RMSNorm (qwen35_rms_norm convention: output = x * (1 + gamma) / rms(x)).
    // With final_norm=[1.0] the scale is (1+1.0)=2; identity is gamma=0.
    //   rms(x) = sqrt(1/512),  output[0] = 1.0 * (1+1.0) * sqrt(512) = 2*sqrt(512) ≈ 45.254.
    // Tied lm_head col-0 pattern is [-1,0,1,-1,0,1,...], so logits ≈ ±45.25 / 0.
    // (Issue #31: the original golden ±22.62 assumed plain-gamma; ±45.24 is correct.)
    // The logits read the lm_head table in the engine's weight format, so each
    // expected logit is the final-norm output times the weight that format
    // stores for ±1 (Q8_0: 127 × f16(1/127) = 0.99993896).
    const NORMED_X0: f32 = 45.243256;
    let hidden = cfg.hidden_size;
    let expected: Vec<f32> = (0..10)
        .map(|token| {
            let block =
                &weights.embed_tokens.as_f32().unwrap()[token * hidden..token * hidden + QK8_0];
            NORMED_X0 * engine_format_first_weight(state.engine.quant_format, block)
        })
        .collect();
    // The expected values come from the engine's own packer, so pin the
    // default format to a hand-derived weight as well: a change to the Q8_0
    // packing then fails here instead of moving both sides together.
    // f16(1/127) = 2^-7 + 8 * 2^-17, and every fixture block holds one ±1 or 0.
    if matches!(state.engine.quant_format, QuantFormat::Q8_0) {
        let q8_weight_for_one = 127.0 * (2.0_f32.powi(-7) + 8.0 * 2.0_f32.powi(-17));
        for (token, e) in expected.iter().enumerate() {
            let hand = NORMED_X0
                * q8_weight_for_one
                * weights.embed_tokens.as_f32().unwrap()[token * hidden];
            assert!(
                (e - hand).abs() < 1e-6,
                "Q8_0 packing changed for token {token}: packer gives {e}, hand-derived {hand}"
            );
        }
    }
    let max_abs_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(a, e)| (a - e).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_abs_diff < 1e-4,
        "golden first-10 logits changed: actual={actual:?} expected={expected:?} max_abs_diff={max_abs_diff}"
    );
}

#[test]
fn test_metal_qwen35_kv_cache_determinism_replay_5_tokens() {
    let _gpu_guard = gpu_test_lock();
    let Some(_) = Device::system_default() else {
        return;
    };
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let tokens = [42_u32, 7, 13, 8, 42];
    let mut state = MetalQwen35State::new(&weights, &cfg, 16)
        .expect("tiny MetalQwen35State fixture constructs");

    // First pass
    let mut first_logits: Vec<Vec<f32>> = Vec::new();
    for &token in &tokens {
        let pos = state.session.kv_cache.seq_len;
        let logits = state.forward_step(token, pos);
        assert_eq!(
            state.session.kv_cache.seq_len,
            pos + 1,
            "forward_step must advance seq_len exactly once"
        );
        first_logits.push(logits);
    }
    let first_seq_len = state.session.kv_cache.seq_len;

    state.reset_state();

    // Second pass (replay)
    let mut second_logits: Vec<Vec<f32>> = Vec::new();
    for &token in &tokens {
        let pos = state.session.kv_cache.seq_len;
        let logits = state.forward_step(token, pos);
        assert_eq!(
            state.session.kv_cache.seq_len,
            pos + 1,
            "forward_step must advance seq_len exactly once"
        );
        second_logits.push(logits);
    }
    let second_seq_len = state.session.kv_cache.seq_len;

    assert_eq!(first_seq_len, tokens.len(), "first pass seq_len");
    assert_eq!(second_seq_len, tokens.len(), "second pass seq_len");
    for (step, (first, second)) in first_logits.iter().zip(second_logits.iter()).enumerate() {
        let max_abs_diff = first
            .iter()
            .zip(second.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_abs_diff < 1e-4,
            "replay logits diverged at step {step}: max_abs_diff={max_abs_diff}"
        );
    }
}
