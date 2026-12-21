use super::rms_reduce_854_parity::{f32_buf, read_f32};
use super::*;

fn metal_available() -> bool {
    if Device::system_default().is_some() {
        return true;
    }
    eprintln!("[METAL_TEST_SKIP] context=mlp_q4_fusion reason=no_metal_device");
    assert!(
        std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
        "LATTICE_METAL_TEST_ENFORCE set but no Metal device present"
    );
    false
}

fn assert_exact(label: &str, expected: &[f32], actual: &[f32]) {
    let ordered = |v: f32| {
        assert!(v.is_finite(), "{label}: nonfinite or unwritten output");
        let bits = v.to_bits();
        if v.is_sign_negative() {
            !bits
        } else {
            bits | (1 << 31)
        }
    };
    assert_eq!(expected.len(), actual.len());
    let (ulp, index) = expected
        .iter()
        .zip(actual)
        .enumerate()
        .map(|(i, (&a, &b))| (ordered(a).abs_diff(ordered(b)), i))
        .max()
        .unwrap();
    assert_eq!(
        ulp, 0,
        "{label}: max ULP at {index}, {} vs {}",
        expected[index], actual[index]
    );
}

#[test]
fn dense_q4_epilogues_match_separate_dispatches() {
    if !metal_available() {
        return;
    }
    let _gpu = gpu_test_lock();
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let state = MetalQwen35State::new(&weights, &cfg, 4).unwrap();
    let device = &state.engine.device;
    for (gate, n, k) in [
        (true, 3584, 1024),
        (false, 1024, 3584),
        (true, 5, 32),
        (false, 5, 32),
    ] {
        let rows = if gate { 2 * n } else { n };
        // Exercise both a packed buffer and a nonzero payload offset.
        let prefix = if n == 5 { 0 } else { 4 };
        let (buffer, _) = make_q4_weight_ref(device, 0xA87B_17F5, rows + prefix, k);
        let mut w = Q4WeightBuf::from_buffer(buffer);
        w.payload_offset = (prefix * (k / 32) * 20) as u64;
        let input: Vec<_> = (0..k)
            .map(|i| ((i * 17 % 101) as f32 - 50.0) / 64.0)
            .collect();
        let x = f32_buf(device, &input);
        let empty = || f32_buf(device, &vec![f32::NAN; n + 1]);
        let baseline = f32_buf(device, &vec![f32::NAN; rows]);
        let output = empty();
        let mut residual = vec![0.25; n + 1];
        residual[n] = f32::NAN;
        let (a, b) = (f32_buf(device, &residual), f32_buf(device, &residual));
        let (hidden, copy) = (empty(), empty());
        let cmd = state.engine.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        state.dispatch_matmul_q4(enc, &x, &w, &baseline, 1, rows as u32, k as u32);
        if gate {
            state.dispatch_silu_mul_fused(enc, &baseline, n as u32);
            state.dispatch_q4_gate_up_silu(enc, &x, &w, &output, n as u32, k as u32);
        } else {
            state.dispatch_add_and_copy(enc, &baseline, &a, &copy, n as u32);
            state.dispatch_q4_down_residual(enc, &x, &w, &output, &b, &hidden, n as u32, k as u32);
        }
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        let compare = |label, reference: &Buffer, fused: &Buffer| {
            let got = read_f32(fused, n + 1);
            assert!(got[n].is_nan(), "{label}: wrote beyond row {n}");
            assert_exact(label, &read_f32(reference, n), &got[..n]);
        };
        compare(if gate { "silu" } else { "ffn_out" }, &baseline, &output);
        if !gate {
            compare("hidden", &copy, &hidden);
            compare("residual", &a, &b);
        }
    }
}

#[test]
fn dense_q4_lora_precedes_each_epilogue() {
    if !metal_available() {
        return;
    }
    let _gpu = gpu_test_lock();
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let mut state = MetalQwen35State::new(&weights, &cfg, 4).unwrap();
    let (h, k) = (cfg.hidden_size, cfg.intermediate_size);
    let device = state.engine.device.clone();
    let queue = state.engine.queue.clone();
    let weight = |n, width| {
        let data = vec![1.0 / width as f32; n * width];
        Q4WeightBuf::from_buffer(make_buffer_q4_0(&device, &data, "dense").unwrap())
    };
    state.engine.quant_format = QuantFormat::Q8_0;
    assert_eq!(state.dense_mlp_fusion(0), (false, false));
    // Only the MLP is invoked. Supply both of its weights explicitly in Q4.
    state.engine.layer_weights[0].1.ffn = MetalFfnWeights::Dense {
        gate_up_proj: weight(2 * k, h),
        down_proj: weight(h, k),
    };
    state.engine.quant_format = QuantFormat::Q4_0;
    let mut baseline = Vec::new();
    for (target, expected) in [
        ("", (true, true)),
        ("gate_proj", (false, true)),
        ("up_proj", (false, true)),
        ("down_proj", (true, false)),
    ] {
        let mut selected = Vec::new();
        // Zero deltas on the remaining projections select both original paths
        // without changing the adapter's effect or adding a production switch.
        for complete in [false, true] {
            let mut layers = Vec::new();
            for module in ["gate_proj", "up_proj", "down_proj"] {
                if module != target && !complete {
                    continue;
                }
                let (d_in, d_out) = MetalQwen35State::expected_lora_shape(&cfg, 0, module).unwrap();
                let delta = if module == target { 0.25 } else { 0.0 };
                layers.push(LoraLayerData {
                    layer_idx: 0,
                    module: module.into(),
                    rank: 1,
                    d_in,
                    d_out,
                    a: vec![1.0 / d_in as f32; d_in],
                    b: vec![delta; d_out],
                });
            }
            state.unload_lora_adapter();
            if !layers.is_empty() {
                state.load_lora_adapter(layers, 1.0, None).unwrap();
            }
            assert_eq!(
                state.dense_mlp_fusion(0),
                if complete { (false, false) } else { expected }
            );
            assert_eq!(state.dense_mlp_fusion(1), (true, true));
            state.session.activations.residual = f32_buf(&device, &vec![1.0; h]);
            state.session.activations.attn_out = f32_buf(&device, &vec![0.0; h]);
            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            state.encode_mlp_block(
                enc,
                0,
                0,
                0,
                &cfg,
                &mut StepProfile::default(),
                false,
                |_| panic!("dense norm split"),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
            let out = read_f32(&state.session.activations.hidden, h);
            assert_exact(
                "residual copy",
                &out,
                &read_f32(&state.session.activations.residual, h),
            );
            if complete {
                assert_exact("LoRA", &out, &selected);
            } else {
                if target.is_empty() {
                    baseline = f32_bits(&out);
                } else {
                    assert_ne!(baseline, f32_bits(&out), "ignored {target}");
                }
                selected = out;
            }
        }
    }
}
