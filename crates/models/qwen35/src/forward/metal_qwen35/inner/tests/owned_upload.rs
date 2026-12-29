use super::lm_head::finite_vocab_gap;
use super::*;
use crate::model::qwen35::{
    CpuWeightStore, ModelMatrix, Qwen35Checkpoint, Qwen35Model, cpu_rope_table,
};
use lattice_arch::qwen35_tensors::{
    LANGUAGE_MODEL_EMBED, LANGUAGE_MODEL_PREFIX, qwen_layer_tensor_prefix,
};
use lattice_compute::forward::cpu::weight_matrix::WeightMatrix;
use lattice_inference_core::InferenceError;
use lattice_weights::{Bf16Bits, TensorSource};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

#[test]
fn a_layer_is_freed_before_the_next_one_is_read() {
    struct Layer<'a>(usize, &'a Cell<u32>);

    impl Drop for Layer<'_> {
        fn drop(&mut self) {
            self.1.set(self.1.get() | (1 << self.0));
        }
    }

    for (bad_read, bad_upload) in [
        (None, None),
        (Some(0), None),
        (Some(2), None),
        (None, Some(0)),
        (None, Some(3)),
    ] {
        let released = Cell::new(0);
        let mut uploads = 0;
        let result = engine::upload_each_layer(
            4,
            |i| {
                assert_eq!(released.get(), (1 << i) - 1, "reading layer {i}");
                if bad_read == Some(i) {
                    return Err(format!("read {i}"));
                }
                Ok(Layer(i, &released))
            },
            |i, layer| {
                assert_eq!((i, layer.0), (uploads, uploads));
                assert_eq!(released.get(), (1 << i) - 1, "uploading layer {i}");
                uploads += 1;
                if bad_upload == Some(i) {
                    return Err(format!("upload {i}"));
                }
                Ok(())
            },
        );
        let expected = bad_read.map(|i| format!("read {i}"));
        let expected = expected.or(bad_upload.map(|i| format!("upload {i}")));
        assert_eq!(result.err(), expected);
        let reached = bad_read.unwrap_or(bad_upload.map_or(4, |i| i + 1));
        assert_eq!((uploads, released.get()), (reached, (1 << reached) - 1));
    }
}

type Reads = Rc<RefCell<Vec<String>>>;

/// A checkpoint in memory. Reading a tensor takes it out and logs its name.
struct Held {
    tensors: HashMap<String, (WeightMatrix, Vec<usize>)>,
    reads: Reads,
}

impl Held {
    fn take(&mut self, name: &str) -> Result<(WeightMatrix, Vec<usize>), InferenceError> {
        self.reads.borrow_mut().push(name.to_string());
        self.tensors
            .remove(name)
            .ok_or_else(|| InferenceError::MissingTensor(name.to_string()))
    }
}

impl TensorSource for Held {
    fn has_tensor(&mut self, name: &str) -> Result<bool, InferenceError> {
        Ok(self.tensors.contains_key(name))
    }

    fn tensor_shape(&mut self, name: &str) -> Result<Option<Vec<usize>>, InferenceError> {
        Ok(self.tensors.get(name).map(|(_, shape)| shape.clone()))
    }

    fn get_f32_tensor_owned(
        &mut self,
        name: &str,
    ) -> Result<(Vec<f32>, Vec<usize>), InferenceError> {
        match self.take(name)? {
            (WeightMatrix::F32(values), shape) => Ok((values, shape)),
            _ => Err(InferenceError::InvalidInput(format!("{name} is bf16"))),
        }
    }

    fn get_bf16_bits_owned(&mut self, name: &str) -> Result<Option<Bf16Bits>, InferenceError> {
        if !self.tensors.get(name).is_some_and(|(m, _)| m.is_bf16()) {
            return Ok(None);
        }
        match self.take(name)? {
            (WeightMatrix::Bf16(bits), shape) => Ok(Some((bits, shape))),
            _ => Ok(None),
        }
    }
}

/// `weights` as an opened checkpoint, with the log of what is read from it.
fn held(config: Qwen35Config, weights: ModelWeights) -> (Qwen35Checkpoint, Reads) {
    fn owned(matrix: ModelMatrix) -> WeightMatrix {
        let ModelMatrix::Owned(data) = matrix else {
            panic!("a mapped matrix cannot back the consuming fixture");
        };
        data
    }

    let mut tensors = HashMap::new();
    // The last dimension is what `lead` leaves of the length.
    let mut put = |name: String, data: WeightMatrix, lead: &[usize]| {
        let mut shape = lead.to_vec();
        shape.push(data.len() / lead.iter().product::<usize>());
        tensors.insert(name, (data, shape));
    };
    let (hidden, inter) = (config.hidden_size, config.intermediate_size);
    put(
        LANGUAGE_MODEL_EMBED.into(),
        owned(weights.embed_tokens),
        &[config.vocab_size],
    );
    if let Some(head) = weights.lm_head {
        put("lm_head.weight".into(), owned(head), &[config.vocab_size]);
    }
    let norm = format!("{LANGUAGE_MODEL_PREFIX}norm.weight");
    put(norm, weights.final_norm.into(), &[]);
    for (i, (attention, common)) in weights.layers.into_iter().enumerate() {
        let layer = qwen_layer_tensor_prefix(i);
        let mut put = |name: &str, data: WeightMatrix, lead: &[usize]| {
            put(format!("{layer}.{name}"), data, lead)
        };
        put("input_layernorm.weight", common.input_layernorm.into(), &[]);
        let post = common.post_attention_layernorm.into();
        put("post_attention_layernorm.weight", post, &[]);
        let FeedForwardWeights::Dense(ffn) = common.ffn else {
            panic!("the fixtures are dense");
        };
        put("mlp.gate_proj.weight", owned(ffn.gate_proj), &[inter]);
        put("mlp.up_proj.weight", owned(ffn.up_proj), &[inter]);
        put("mlp.down_proj.weight", owned(ffn.down_proj), &[hidden]);
        match attention {
            AttentionWeights::Linear(w) => {
                let (qkv, out) = (w.in_proj_qkv_rows, w.in_proj_z_rows);
                put("linear_attn.in_proj_qkv.weight", w.in_proj_qkv, &[qkv]);
                put("linear_attn.in_proj_z.weight", w.in_proj_z, &[out]);
                let heads = [w.in_proj_b_rows];
                put("linear_attn.in_proj_b.weight", w.in_proj_b.into(), &heads);
                put("linear_attn.in_proj_a.weight", w.in_proj_a.into(), &heads);
                put("linear_attn.A_log", w.a_log.into(), &[]);
                put("linear_attn.dt_bias", w.dt_bias.into(), &[]);
                put(
                    "linear_attn.conv1d.weight",
                    w.conv1d_weight.into(),
                    &[qkv, 1],
                );
                put("linear_attn.norm.weight", w.norm_weight.into(), &[]);
                put("linear_attn.out_proj.weight", w.out_proj, &[hidden]);
            }
            AttentionWeights::LinearMapped(_) => {
                panic!("the consuming fixture needs owned GDN weights")
            }
            AttentionWeights::Full(w) => {
                let (q, kv) = (2 * config.full_q_dim(), config.full_kv_dim());
                put("self_attn.q_proj.weight", owned(w.q_proj), &[q]);
                put("self_attn.k_proj.weight", owned(w.k_proj), &[kv]);
                put("self_attn.v_proj.weight", owned(w.v_proj), &[kv]);
                put("self_attn.o_proj.weight", owned(w.o_proj), &[hidden]);
                put("self_attn.q_norm.weight", w.q_norm.into(), &[]);
                put("self_attn.k_norm.weight", w.k_norm.into(), &[]);
            }
        }
    }
    let reads = Reads::default();
    let source = Held {
        tensors,
        reads: Rc::clone(&reads),
    };
    let checkpoint = Qwen35Checkpoint {
        source: Box::new(source),
        config: config.validate().unwrap(),
        store: CpuWeightStore::Bf16,
        report: Default::default(),
    };
    (checkpoint, reads)
}

/// The index of each layer read, in order, and `weight` for the embedding and the final norm.
fn read_order(reads: &Reads) -> Vec<String> {
    let mut order = Vec::new();
    for name in reads.borrow().iter() {
        if let Some(rest) = name.strip_prefix(LANGUAGE_MODEL_PREFIX) {
            order.push(rest.split('.').nth(1).unwrap().to_string());
        }
    }
    order.dedup();
    order
}

#[test]
fn a_checkpoint_layer_is_read_only_when_its_upload_is_next() {
    let (config, weights) = option_scoring_fixture();
    let (mut checkpoint, reads) = held(config, weights);
    let mut source = engine::CpuUpload::Checkpoint(checkpoint.reader().unwrap());
    assert!(reads.borrow().is_empty());
    let mut uploads = 0;
    source
        .upload_layers(4, |i, _| {
            uploads += 1;
            let expected = (0..=i).map(|n| n.to_string()).collect::<Vec<_>>();
            assert_eq!(read_order(&reads), expected);
            Ok(())
        })
        .unwrap();
    assert_eq!(uploads, 4);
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
    let (mut checkpoint, reads) = held(config, weights);
    let state = MetalQwen35State::from_staged_model(&mut checkpoint, 32).unwrap();
    assert_eq!(read_order(&reads), ["0", "1", "2", "3", "weight"]);
    let report = checkpoint.weight_load_report();
    assert_eq!(report.store(), CpuWeightStore::Bf16);
    assert_eq!(
        report.held_as(CpuWeightStore::F32) + report.held_as(CpuWeightStore::Bf16),
        reads.borrow().len()
    );
    state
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
            keep_bf16(weights.embed_tokens.owned_mut());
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
        let original = match weights.embed_tokens.owned_mut() {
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
    let distance =
        |a: &[f32], b: &[f32]| finite_vocab_gap(a, b, 32).expect("invalid head comparison");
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
        let gap = |cpu: &[f32]| finite_vocab_gap(row, cpu, 32).unwrap();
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

    let run = |state: &mut MetalQwen35State| {
        state.reset_state();
        let mut words = scores(state);
        state.reset_state();
        let rows = state.try_forward_prefill(&[3, 7, 2]).unwrap();
        assert_eq!(rows.len(), 32);
        words.extend(rows.into_iter().map(f32::to_bits));
        words
    };
    let mut words = run(state);
    let cfg = &state.engine.config;
    let adapter = [
        ("in_proj_qkv", cfg.linear_qkv_dim()),
        ("in_proj_z", cfg.linear_output_dim()),
    ]
    .map(|(module, d_out)| LoraLayerData {
        layer_idx: 0,
        module: module.into(),
        a: prefix_cache_route::projection(4 * cfg.hidden_size, 12, cfg.hidden_size, 1.0),
        b: prefix_cache_route::projection(4 * d_out, 77, 4, 0.25),
        rank: 4,
        d_in: cfg.hidden_size,
        d_out,
    });
    state.load_lora_adapter(adapter.into(), 1.0, None).unwrap();
    let adapted = run(state);
    assert_ne!(adapted[..96], words[..96]);
    assert_ne!(adapted[96..], words[96..]);
    state.unload_lora_adapter();
    assert_eq!(words, run(state));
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
    words.extend(adapted);
    assert_eq!(words.len(), 10 * 32);
    assert!(words.iter().all(|&w| f32::from_bits(w).is_finite()));
    assert!(
        words
            .chunks_exact(32)
            .all(|row| row.windows(2).any(|w| w[0] != w[1]))
    );
    words
}

/// Recreate the pre-sharing layout, keeping all the other allocations alive.
fn split_gdn_projections(state: &mut MetalQwen35State, weights: &ModelWeights) {
    let memory = || lattice_metal_runtime::measurement::device_allocated_bytes().unwrap();
    let before = memory();
    let mut extra = 0;
    for ((gpu, _), (cpu, _)) in state.engine.layer_weights.iter_mut().zip(&weights.layers) {
        let AttentionWeights::Linear(w) = cpu else {
            continue;
        };
        let MetalLayerAttnWeights::Linear(g) = gpu else {
            panic!("expected GDN")
        };
        let joined = &g.in_proj_qkvz.buffer;
        let mut offset = 0;
        for (view, part) in [
            (&mut g.in_proj_qkv, &w.in_proj_qkv),
            (&mut g.in_proj_z, &w.in_proj_z),
        ] {
            assert_eq!(view.buffer.contents(), joined.contents());
            assert_eq!(view.payload_offset, offset);
            let buf = make_buffer_q8_0(&state.engine.device, &[part.view()], "split").unwrap();
            offset += buf.length();
            *view = Q4WeightBuf::from_buffer(buf);
        }
        assert_eq!(offset, joined.length());
        extra += offset;
    }
    let after = memory();
    let saved = |cfg: &Qwen35Config| {
        cfg.num_linear_attention_layers()
            * (cfg.linear_qkv_dim() + cfg.linear_output_dim())
            * cfg.hidden_size
            / 32
            * 34
    };
    assert_eq!(saved(&Qwen35Config::qwen35_0_8b()), 160_432_128);
    assert_eq!(extra, 156_672);
    assert_eq!(extra, saved(&state.engine.config) as u64);
    assert!(after >= before + extra, "{after} vs {before} + {extra}");
}

#[test]
fn owned_gdn_q8_uses_the_joined_projection() {
    let _gpu = gpu_test_lock();
    if Device::system_default().is_none() {
        assert!(std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none());
        return;
    }
    let (cfg, mut weights) = prefix_cache_route::patterned_model();
    // The three GDN layers exercise BF16, F32 and a mixed QKV/Z pair on both routes.
    for (i, (w, _)) in weights.layers.iter_mut().enumerate() {
        if let AttentionWeights::Linear(gdn) = w {
            if i != 1 {
                keep_bf16(&mut gdn.in_proj_qkv);
            }
            if i == 0 {
                keep_bf16(&mut gdn.in_proj_z);
            }
        }
    }
    let mut original = MetalQwen35State::new(&weights, &cfg, 32).unwrap();
    let q8 = original.engine.quant_format == QuantFormat::Q8_0;
    if q8 {
        split_gdn_projections(&mut original, &weights);
    }
    let mut shared = staged(cfg, weights);
    assert_eq!(shared.engine.quant_format == QuantFormat::Q8_0, q8);
    for ((before, _), (after, _)) in original
        .engine
        .layer_weights
        .iter()
        .zip(&shared.engine.layer_weights)
    {
        let MetalLayerAttnWeights::Linear(old) = before else {
            continue;
        };
        let MetalLayerAttnWeights::Linear(new) = after else {
            panic!("expected GDN")
        };
        check_gdn_views(old, new, &shared.engine.config, q8);
    }
    assert_eq!(gdn_scores(&mut original), gdn_scores(&mut shared));
}

fn check_gdn_views(
    old: &MetalGdnLayerWeights,
    new: &MetalGdnLayerWeights,
    cfg: &Qwen35Config,
    q8: bool,
) {
    let joined = &new.in_proj_qkvz;
    assert_eq!(joined.payload_offset, 0);
    let packed = snapshot_shared_bytes(&joined.buffer);
    assert!(snapshot_shared_bytes(&old.in_proj_qkvz.buffer) == packed);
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
}

#[test]
fn staged_f32_head_uses_original_values_before_lookup_rounding() {
    let _gpu = gpu_test_lock();
    if Device::system_default().is_none() {
        assert!(std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none());
        return;
    }
    let (config, mut weights) = option_scoring_fixture();
    let table = weights.embed_tokens.as_f32_mut().unwrap();
    table[..32].fill(0.0);
    table[..3].copy_from_slice(&[1.0, 0.003_938, -0.003_938]);
    let q8 = quantize_row_q8_0(table).unwrap();
    let q4 = quantize_row_q4_0(table).unwrap();
    let rounded = table[..32]
        .iter()
        .map(|&v| f16_to_f32(f32_to_f16(v)))
        .collect::<Vec<_>>();
    assert_eq!(&q8[3..5], &[1, 255]);
    assert_eq!(&quantize_row_q8_0(&rounded).unwrap()[3..5], &[0, 0]);

    let (mut checkpoint, reads) = held(config, weights);
    checkpoint.store = CpuWeightStore::F32;
    let state = MetalQwen35State::from_staged_model(&mut checkpoint, 32).unwrap();
    let report = checkpoint.weight_load_report();
    assert_eq!(report.store(), CpuWeightStore::F32);
    assert_eq!(report.held_as(CpuWeightStore::F32), reads.borrow().len());
    assert_eq!(read_order(&reads), ["0", "1", "2", "3", "weight"]);
    assert!(state.engine.embed_tokens.owned_words().is_none());
    let expected = match state.engine.quant_format {
        QuantFormat::Q8_0 => q8,
        QuantFormat::Q4_0 => q4,
    };
    assert!(snapshot_shared_bytes(&state.engine.embed_tokens_q8.buffer) == expected);
    drop(state);

    let (config, mut weights) = option_scoring_fixture();
    *weights
        .embed_tokens
        .as_f32_mut()
        .unwrap()
        .last_mut()
        .unwrap() = f32::NAN;
    let (mut invalid, _) = held(config, weights);
    invalid.store = CpuWeightStore::F32;
    let err = MetalQwen35State::from_staged_model(&mut invalid, 32)
        .err()
        .expect("non-finite output weight");
    assert!(
        err.starts_with("embed_tokens.q") && err.contains("non-finite"),
        "{err}"
    );
}
