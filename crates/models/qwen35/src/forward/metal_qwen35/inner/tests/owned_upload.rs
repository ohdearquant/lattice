use super::*;
use crate::model::qwen35::{Qwen35Model, cpu_rope_table};
use lattice_compute::forward::cpu::weight_matrix::WeightMatrix;
use std::cell::Cell;

#[test]
fn owned_layers_live_until_their_upload_completes() {
    struct Layer<'a>(usize, &'a Cell<u32>);

    impl Drop for Layer<'_> {
        fn drop(&mut self) {
            self.1.set(self.1.get() | (1 << self.0));
        }
    }

    for fail in [None, Some(0), Some(1), Some(3)] {
        let released = Cell::new(0);
        let mut layers = (0..4).map(|i| Layer(i, &released)).collect::<Vec<_>>();
        let mut visited = 0;
        let result = engine::upload_owned_layers(&mut layers, |i, layer| {
            assert_eq!((i, layer.0), (visited, visited));
            assert_eq!(released.get(), (1 << i) - 1, "released before layer {i}");
            visited += 1;
            if fail == Some(i) {
                Err(format!("layer {i}"))
            } else {
                Ok(())
            }
        });
        assert_eq!(result.err(), fail.map(|i| format!("layer {i}")));
        assert_eq!(visited, fail.map_or(4, |i| i + 1));
        assert!(layers.is_empty());
        assert_eq!(released.get(), 0b1111);
    }
}

fn cpu_model(config: Qwen35Config, weights: ModelWeights) -> Qwen35Model {
    Qwen35Model {
        rope: cpu_rope_table(&config),
        config,
        weights,
        tokenizer: single_char_vocab_tokenizer(),
        lora: Box::new(lattice_compute::lora_hook::NoopLoraHook),
        load_report: Default::default(),
    }
}

fn staged(config: Qwen35Config, weights: ModelWeights) -> MetalQwen35State {
    MetalQwen35State::from_staged_model(cpu_model(config, weights), 32).unwrap()
}

fn keep_bf16(w: &mut WeightMatrix) {
    *w = WeightMatrix::Bf16(
        w.as_f32()
            .unwrap()
            .iter()
            .map(|v| (v.to_bits() >> 16) as u16)
            .collect(),
    );
}

fn scores(state: &mut MetalQwen35State) -> Vec<u32> {
    let mut words = Vec::new();
    for (position, token) in [3, 9, 1].into_iter().enumerate() {
        let row = state.try_forward_step(token, position).unwrap();
        assert_eq!(row.len(), 32);
        assert!(row.iter().all(|v| v.is_finite()));
        assert!(row.windows(2).any(|pair| pair[0] != pair[1]));
        words.extend(row.into_iter().map(f32::to_bits));
    }
    words
}

fn edge_logits(state: &mut MetalQwen35State) -> Vec<u32> {
    state.reset_state();
    assert!(state.try_forward_prefill(&[3; 33]).is_err());
    let mut logits = state.try_forward_prefill(&[3; 32]).unwrap();
    state.reset_state();
    assert_eq!(state.try_forward_prefill(&[3; 31]).unwrap().len(), 32);
    assert!(matches!(
        state.verify_tokens_batch_gemm(&[3, 3], 31),
        Err(lattice_inference_core::InferenceError::InvalidInput(msg)) if msg.contains("reaches position 32")
    ));
    logits.extend(state.try_forward_step(3, 31).unwrap());
    assert!(state.try_forward_step(3, 32).is_err());
    assert_eq!(state.session.kv_cache.seq_len, 32);
    assert_eq!(logits.len(), 64);
    assert!(logits.iter().all(|v| v.is_finite()));
    logits.into_iter().map(f32::to_bits).collect()
}

fn rope_bytes(state: &MetalQwen35State) -> [Vec<u8>; 2] {
    [&state.engine.rope_cos, &state.engine.rope_sin].map(snapshot_shared_bytes)
}

#[test]
fn owned_and_borrowed_uploads_match_for_both_tables() {
    let _gpu = gpu_test_lock();
    if Device::system_default().is_none() {
        assert!(std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none());
        return;
    }
    for compact in [false, true] {
        let (config, mut weights) = option_scoring_fixture();
        if compact {
            keep_bf16(&mut weights.embed_tokens);
        }
        let mut borrowed = MetalQwen35State::new(&weights, &config, 32).unwrap();
        assert!(borrowed.engine.embed_tokens.owned_words().is_none());
        let full = config.max_position_embeddings;
        let stride = config.rope_dim() / 2 * std::mem::size_of::<f32>();
        let tables = rope_bytes(&borrowed);
        assert!(tables.iter().all(|v| v.len() == full * stride));
        let expected = scores(&mut borrowed);
        let edge = edge_logits(&mut borrowed);
        drop(borrowed);
        let allocation = |words: &Vec<u16>| (words.as_ptr(), words.len(), words.capacity());
        let original = match &weights.embed_tokens {
            WeightMatrix::Bf16(words) => Some(allocation(words)),
            _ => None,
        };
        assert_eq!(weights.layers.len(), 4);
        let mut state = staged(config, weights);
        let bounded = compact && state.engine.quant_format == QuantFormat::Q8_0;
        assert_eq!(state.engine.config.max_position_embeddings, full);
        assert!(matches!(
            state.try_forward_step(3, 32),
            Err(lattice_inference_core::InferenceError::InvalidInput(msg)) if msg.contains("position 32 exceeds max position 31")
        ));
        assert_eq!(state.session.kv_cache.seq_len, 0);
        match state.engine.new_session(33) {
            Err(msg) => assert!(bounded && msg.contains("RoPE"), "{msg}"),
            Ok(_) => assert!(!bounded, "admitted RoPE position 32"),
        }
        let bytes = if bounded { 32 } else { full } * stride;
        for (got, reference) in rope_bytes(&state).into_iter().zip(tables) {
            assert_eq!(got.as_slice(), &reference[..bytes]);
        }
        let reused = state.engine.embed_tokens.owned_words().map(allocation);
        assert_eq!(
            reused,
            original.filter(|_| state.engine.quant_format == QuantFormat::Q8_0)
        );
        assert_eq!(expected, scores(&mut state), "compact table {compact}");
        state.reset_state();
        assert_eq!(
            expected,
            scores(&mut state),
            "reset, compact table {compact}"
        );
        state.session = state.engine.new_session(32).unwrap();
        assert_eq!(
            expected,
            scores(&mut state),
            "fresh session, compact table {compact}"
        );
        assert_eq!(
            state.engine.embed_tokens.owned_words().map(allocation),
            reused
        );
        assert_eq!(edge, edge_logits(&mut state));
    }
}

/// The patterned model, or the same model with an output head of its own.
fn headed_model(own_head: bool) -> (Qwen35Config, ModelWeights) {
    let (mut config, mut weights) = prefix_cache_route::patterned_model();
    if own_head {
        config.tie_word_embeddings = false;
        let head = prefix_cache_route::scrambled(weights.embed_tokens.len(), 9001, 1.0);
        weights.lm_head = Some(head.into());
    }
    (config, weights)
}

#[test]
fn an_untied_checkpoint_scores_with_its_own_head() {
    let _gpu = gpu_test_lock();
    if Device::system_default().is_none() {
        assert!(std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none());
        return;
    }
    let tokens = [3, 9, 1];
    let cpu = |own_head| {
        let (config, weights) = headed_model(own_head);
        cpu_model(config, weights)
            .forward_prompt_debug(&tokens)
            .unwrap()
    };
    let distance = |a: &[f32], b: &[f32]| {
        assert_eq!((a.len(), b.len()), (32, 32));
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    };
    let (own, tied) = (cpu(true), cpu(false));
    let apart = distance(&own, &tied);
    assert!(apart > 1.0, "the two heads score alike: {apart}");
    for upload in ["borrowed", "owned"] {
        let (config, weights) = headed_model(true);
        let mut state = if upload == "owned" {
            staged(config, weights)
        } else {
            MetalQwen35State::new(&weights, &config, 32).unwrap()
        };
        let got = state.try_forward_prefill(&tokens).unwrap();
        let (to_own, to_tied) = (distance(&got, &own), distance(&got, &tied));
        assert!(
            to_own < apart / 10.0,
            "{upload}: {to_own} from the model's own head, {to_tied} from the embedding table"
        );
    }
}

/// The batched verify pass encodes both layer kinds on its own, so its rows are held to the CPU
/// forward. The CPU rows after a gate and up swap say how close is close enough.
#[test]
fn batched_verify_rows_match_the_cpu_forward() {
    let _gpu = gpu_test_lock();
    if Device::system_default().is_none() {
        assert!(std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none());
        return;
    }
    let tokens = [3, 9];
    let cpu = |swap: bool| {
        let (config, mut weights) = headed_model(false);
        assert!(config.num_linear_attention_layers() > 0 && config.num_full_attention_layers() > 0);
        for (_, common) in &mut weights.layers {
            let FeedForwardWeights::Dense(ffn) = &mut common.ffn else {
                panic!("the fixture has dense layers")
            };
            if swap {
                std::mem::swap(&mut ffn.gate_proj, &mut ffn.up_proj);
            }
        }
        let model = cpu_model(config, weights);
        [1, 2].map(|n| model.forward_prompt_debug(&tokens[..n]).unwrap())
    };
    let (expected, swapped) = (cpu(false), cpu(true));
    let (config, weights) = headed_model(false);
    let mut state = MetalQwen35State::new(&weights, &config, 32).unwrap();
    state.session.gdn_checkpoints = Some(MetalGdnCheckpointPool::new(
        &state.engine.device,
        2,
        &state.session.gdn_gpu_state,
    ));
    let rows = state.verify_tokens_batch_gemm(&tokens, 0).unwrap().logits;
    assert_eq!(rows.len(), tokens.len());
    for (n, row) in rows.iter().enumerate() {
        let gap = |cpu: &[f32]| {
            assert_eq!((row.len(), cpu.len()), (32, 32));
            let gaps = row.iter().zip(cpu).map(|(x, y)| (x - y).abs());
            gaps.fold(0.0, f32::max)
        };
        let (own, other) = (gap(&expected[n]), gap(&swapped[n]));
        eprintln!("row {n}: {own} from the CPU forward, {other} after the swap");
        assert!(
            own < other / 10.0,
            "row {n}: {own} from the CPU forward, {other} after the swap"
        );
    }
}

fn gdn_scores(state: &mut MetalQwen35State) -> Vec<u32> {
    use crate::speculative::MtpTargetVerifier;

    let mut words = scores(state);
    state.reset_state();
    let rows = state.try_forward_prefill(&[3, 7, 2]).unwrap();
    assert_eq!(rows.len(), 32);
    words.extend(rows.into_iter().map(f32::to_bits));
    let mut snapshot = state.snapshot_gdn_states();
    assert!(!snapshot.is_empty());
    let mut marker = 1.0;
    for (matrix, conv) in &mut snapshot {
        assert!(!matrix.is_empty() && !conv.is_empty());
        for value in matrix.iter_mut().chain(conv) {
            *value = marker;
            marker += 1.0;
        }
    }
    state.reset_state();
    state.validate_gdn_restore_snapshot(&snapshot).unwrap();
    state.restore_gdn_states_validated(&snapshot);
    assert!(state.snapshot_gdn_states() == snapshot);
    assert!(!include_str!("../verify.rs").contains(".gdn_states"));

    state.reset_state();
    state.session.gdn_checkpoints = Some(MetalGdnCheckpointPool::new(
        &state.engine.device,
        2,
        &state.session.gdn_gpu_state,
    ));
    let batch = state.verify_tokens_batch_gemm(&[1, 3], 0).unwrap();
    assert_eq!(batch.logits.len(), 2);
    words.extend(batch.logits.into_iter().flatten().map(f32::to_bits));
    assert_eq!(words.len(), 6 * 32);
    assert!(words.iter().all(|&w| f32::from_bits(w).is_finite()));
    assert!(
        words
            .chunks_exact(32)
            .all(|row| row.windows(2).any(|w| w[0] != w[1]))
    );
    words
}

#[test]
fn owned_gdn_q8_uses_the_joined_projection() {
    let _gpu = gpu_test_lock();
    if Device::system_default().is_none() {
        assert!(std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none());
        return;
    }
    let (cfg, mut weights) = prefix_cache_route::patterned_model();
    for (w, _) in &mut weights.layers {
        if let AttentionWeights::Linear(gdn) = w {
            keep_bf16(&mut gdn.in_proj_qkv);
            keep_bf16(&mut gdn.in_proj_z);
        }
    }
    let mut original = MetalQwen35State::new(&weights, &cfg, 32).unwrap();
    let mut shared = staged(cfg, weights);
    let q8 = shared.engine.quant_format == QuantFormat::Q8_0;
    let (MetalLayerAttnWeights::Linear(old), MetalLayerAttnWeights::Linear(new)) = (
        &original.engine.layer_weights[0].0,
        &shared.engine.layer_weights[0].0,
    ) else {
        panic!("missing first linear layer")
    };
    let joined = &new.in_proj_qkvz;
    assert_eq!(joined.payload_offset, 0);
    let packed = snapshot_shared_bytes(&joined.buffer);
    let mut split = 0;
    for (before, after) in [
        (&old.in_proj_qkv, &new.in_proj_qkv),
        (&old.in_proj_z, &new.in_proj_z),
    ] {
        assert_ne!(before.buffer.contents(), old.in_proj_qkvz.buffer.contents());
        assert_eq!(
            after.buffer.contents() == joined.buffer.contents(),
            q8,
            "Q8 views"
        );
        assert_eq!(after.payload_offset, if q8 { split } else { 0 });
        let start = split as usize;
        split += before.buffer.length();
        assert!(snapshot_shared_bytes(&before.buffer) == packed[start..split as usize]);
    }
    assert_eq!(joined.buffer.length(), split);
    if q8 {
        let cfg = &shared.engine.config;
        let [q, z] = [cfg.linear_qkv_dim(), cfg.linear_output_dim()];
        let k = cfg.hidden_size;
        let offset = old.in_proj_qkv.buffer.length();
        for bad in [
            0,
            offset - 1,
            offset - 34,
            offset + 34,
            offset + 1,
            2 * offset,
            u64::MAX,
        ] {
            assert!(joined.gdn_q8_views(bad, [q, z], k).is_err());
        }
        for (rows, cols) in [
            ([0, z], k),
            ([q, 0], k),
            ([q, z], 0),
            ([q, z - 1], k),
            ([q, z + 1], k),
            ([q, z], k - 1),
            ([q, usize::MAX], k),
        ] {
            assert!(joined.gdn_q8_views(offset, rows, cols).is_err());
        }
        assert!(old.in_proj_qkv.gdn_q8_views(offset, [q, z], k).is_err());
        assert!(new.in_proj_z.gdn_q8_views(offset, [q, z], k).is_err());
    }
    assert_eq!(gdn_scores(&mut original), gdn_scores(&mut shared));
}
