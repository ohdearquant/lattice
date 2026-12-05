//! LoRA adapters on projections that read a pre-fusion RMSNorm of a QuaRot base.

use super::*;
use lattice_inference_core::InferenceError;
use lattice_quant::quarot::PrefusionNorms;
use lattice_quant::quarot::hadamard::RandomizedHadamard;

const SEED: u64 = 0x5EED_0024;
const RANK: usize = 4;
const MODULES: [&str; 6] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
];

fn values(seed: u64, len: usize, amplitude: f32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (unit * 2.0 - 1.0) * amplitude
        })
        .collect()
}

fn gamma_in(hidden: usize) -> Vec<f32> {
    values(11, hidden, 0.5)
}

fn gamma_post(hidden: usize) -> Vec<f32> {
    values(13, hidden, 0.5)
}

fn prefusion_norms(cfg: &Qwen35Config) -> PrefusionNorms {
    PrefusionNorms::new(
        cfg.hidden_size,
        vec![gamma_in(cfg.hidden_size)],
        vec![gamma_post(cfg.hidden_size)],
    )
    .expect("finite weights of the model's hidden size")
}

fn adapter(cfg: &Qwen35Config, modules: &[&str]) -> Vec<LoraLayerData> {
    modules
        .iter()
        .enumerate()
        .map(|(i, module)| {
            let shape = crate::lora_hook::qwen35_projection_shape(cfg, 0, module)
                .expect("module exists on a full-attention layer");
            LoraLayerData {
                layer_idx: 0,
                module: (*module).into(),
                a: values(100 + i as u64, RANK * shape.d_in, 0.25),
                b: values(200 + i as u64, shape.d_out * RANK, 0.25),
                rank: RANK,
                d_in: shape.d_in,
                d_out: shape.d_out,
            }
        })
        .collect()
}

/// The unconverted model: dense embeddings and nonzero pre-fusion norms.
fn reference_weights() -> (Qwen35Config, ModelWeights) {
    let (cfg, mut weights) = tiny_metal_qwen35_fixture();
    let hidden = cfg.hidden_size;
    let embed = values(7, cfg.vocab_size * hidden, 1.0);
    weights
        .embed_tokens
        .as_f32_mut()
        .expect("fixture embeddings are f32")
        .copy_from_slice(&embed);
    weights.layers[0].1.input_layernorm = gamma_in(hidden);
    weights.layers[0].1.post_attention_layernorm = gamma_post(hidden);
    (cfg, weights)
}

/// The same model after conversion: the residual stream is rotated, so the
/// embedding rows are, and each pre-fusion norm's `(1 + weight)` is folded
/// into the (zero) projections it feeds and its weight set to zero.
fn converted_weights(rotation: &RandomizedHadamard) -> (Qwen35Config, ModelWeights) {
    let (cfg, mut weights) = reference_weights();
    let hidden = cfg.hidden_size;
    for row in weights
        .embed_tokens
        .as_f32_mut()
        .expect("fixture embeddings are f32")
        .chunks_exact_mut(hidden)
    {
        rotation.apply(row).expect("row of the rotation's size");
    }
    weights.layers[0].1.input_layernorm = vec![0.0; hidden];
    weights.layers[0].1.post_attention_layernorm = vec![0.0; hidden];
    (cfg, weights)
}

fn adapter_buffers(state: &MetalQwen35State, module: &str, rank: usize) -> (Vec<f32>, Vec<f32>) {
    let cfg = &state.engine.config;
    let shape = crate::lora_hook::qwen35_projection_shape(cfg, 0, module).expect("module shape");
    let projection = state
        .lora
        .as_ref()
        .expect("adapter loaded")
        .get_projection(0, module)
        .expect("projection present");
    unsafe {
        (
            read_buffer(&projection.a_buf, rank * shape.d_in),
            read_buffer(&projection.b_buf, shape.d_out * rank),
        )
    }
}

fn two_step_logits(state: &mut MetalQwen35State) -> Vec<f32> {
    let mut logits = state.forward_step(3, 0);
    logits.extend(state.forward_step(17, 1));
    logits
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn input_side_adapter_on_a_base_without_recorded_norms_refuses_with_the_typed_error() {
    let _gpu_guard = gpu_test_lock();
    let Some(_dev) = metal::Device::system_default() else {
        return;
    };
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let mut state = MetalQwen35State::new(&weights, &cfg, 4).expect("tiny fixture");
    state.engine.base_quarot_seed = Some(SEED);
    let err = state
        .load_lora_adapter(adapter(&cfg, &["o_proj", "v_proj"]), 1.0, None)
        .expect_err("an input-side module needs the pre-fusion norm weights");
    match err {
        InferenceError::QuarotPrefusionNormsMissing { layer, module } => {
            assert_eq!(layer, 0);
            assert_eq!(module, "v_proj");
        }
        other => panic!("expected QuarotPrefusionNormsMissing, got {other:?}"),
    }
    assert!(!state.has_lora_adapter(), "a refused adapter must not load");
}

#[test]
fn output_side_adapter_on_a_base_without_recorded_norms_still_loads() {
    let _gpu_guard = gpu_test_lock();
    let Some(_dev) = metal::Device::system_default() else {
        return;
    };
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let mut state = MetalQwen35State::new(&weights, &cfg, 4).expect("tiny fixture");
    state.engine.base_quarot_seed = Some(SEED);
    state
        .load_lora_adapter(adapter(&cfg, &["o_proj", "down_proj"]), 1.0, None)
        .expect("output-side modules read no pre-fusion norm");
    assert!(state.has_lora_adapter());
}

#[test]
fn explicit_prefusion_norms_load_the_same_adapter_as_recorded_ones() {
    let _gpu_guard = gpu_test_lock();
    let Some(_dev) = metal::Device::system_default() else {
        return;
    };
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let norms = prefusion_norms(&cfg);

    let mut recorded = MetalQwen35State::new(&weights, &cfg, 4).expect("tiny fixture");
    recorded.engine.base_quarot_seed = Some(SEED);
    recorded.engine.base_prefusion_norms = Some(norms.clone());
    recorded
        .load_lora_adapter(adapter(&cfg, &MODULES), 1.0, None)
        .expect("recorded norms rotate every module");

    let mut explicit = MetalQwen35State::new(&weights, &cfg, 4).expect("tiny fixture");
    explicit.engine.base_quarot_seed = Some(SEED);
    explicit
        .load_lora_adapter_with_prefusion_norms(adapter(&cfg, &MODULES), 1.0, None, &norms)
        .expect("explicit norms rotate every module");

    let mut both = MetalQwen35State::new(&weights, &cfg, 4).expect("tiny fixture");
    both.engine.base_quarot_seed = Some(SEED);
    both.engine.base_prefusion_norms = Some(norms.clone());
    both.load_lora_adapter_with_prefusion_norms(adapter(&cfg, &MODULES), 1.0, None, &norms)
        .expect("explicit norms equal to the recorded ones are accepted");

    let raw = adapter(&cfg, &MODULES);
    for (layer, module) in raw.iter().zip(MODULES) {
        let from_record = adapter_buffers(&recorded, module, RANK);
        assert_eq!(
            from_record,
            adapter_buffers(&explicit, module, RANK),
            "{module}: explicit and recorded norms must give the same adapter"
        );
        assert_eq!(from_record, adapter_buffers(&both, module, RANK));
        assert_ne!(
            (from_record.0, from_record.1),
            (layer.a.clone(), layer.b.clone()),
            "{module}: the adapter must have been rotated"
        );
    }
}

#[test]
fn explicit_prefusion_norms_refuse_an_unrotated_base_another_shape_and_a_disagreeing_record() {
    let _gpu_guard = gpu_test_lock();
    let Some(_dev) = metal::Device::system_default() else {
        return;
    };
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let norms = prefusion_norms(&cfg);

    let mut unrotated = MetalQwen35State::new(&weights, &cfg, 4).expect("tiny fixture");
    let message = unrotated
        .load_lora_adapter_with_prefusion_norms(adapter(&cfg, &["v_proj"]), 1.0, None, &norms)
        .expect_err("an unrotated base takes no pre-fusion norms")
        .to_string();
    assert!(message.contains("not QuaRot-rotated"), "{message}");

    let mut rotated = MetalQwen35State::new(&weights, &cfg, 4).expect("tiny fixture");
    rotated.engine.base_quarot_seed = Some(SEED);
    let two_layers = PrefusionNorms::new(
        cfg.hidden_size,
        vec![gamma_in(cfg.hidden_size); 2],
        vec![gamma_post(cfg.hidden_size); 2],
    )
    .expect("two finite layers");
    let message = rotated
        .load_lora_adapter_with_prefusion_norms(adapter(&cfg, &["v_proj"]), 1.0, None, &two_layers)
        .expect_err("norms for another layer count must refuse")
        .to_string();
    assert!(message.contains("cover 2 layers"), "{message}");
    let narrow = PrefusionNorms::new(32, vec![vec![0.0; 32]], vec![vec![0.0; 32]])
        .expect("finite narrow weights");
    let message = rotated
        .load_lora_adapter_with_prefusion_norms(adapter(&cfg, &["v_proj"]), 1.0, None, &narrow)
        .expect_err("norms for another hidden size must refuse")
        .to_string();
    assert!(message.contains("hidden_dim 32"), "{message}");

    rotated.engine.base_prefusion_norms = Some(norms);
    let mut other_gamma = gamma_in(cfg.hidden_size);
    other_gamma[0] += 0.25;
    let disagreeing = PrefusionNorms::new(
        cfg.hidden_size,
        vec![other_gamma],
        vec![gamma_post(cfg.hidden_size)],
    )
    .expect("finite weights");
    let message = rotated
        .load_lora_adapter_with_prefusion_norms(adapter(&cfg, &["v_proj"]), 1.0, None, &disagreeing)
        .expect_err("norms that disagree with the recorded ones must refuse")
        .to_string();
    assert!(message.contains("differ"), "{message}");
    assert!(!rotated.has_lora_adapter());
}

/// The converted base with the rotated adapter must produce the logits of the
/// unconverted model with the original adapter, for an adapter on both the
/// input-side and the output-side projections of attention and the MLP.
#[test]
fn converted_base_with_rotated_input_side_adapter_matches_the_unconverted_model() {
    let _gpu_guard = gpu_test_lock();
    let Some(_dev) = metal::Device::system_default() else {
        return;
    };
    let modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ];
    let rotation =
        RandomizedHadamard::new(SEED, tiny_metal_qwen35_fixture().0.hidden_size).expect("rotation");

    let (cfg, reference) = reference_weights();
    let mut base_only = MetalQwen35State::new(&reference, &cfg, 4).expect("reference");
    let base_logits = two_step_logits(&mut base_only);
    let mut unconverted = MetalQwen35State::new(&reference, &cfg, 4).expect("reference");
    unconverted
        .load_lora_adapter(adapter(&cfg, &modules), 1.0, None)
        .expect("an unrotated base loads the adapter as given");
    let expected = two_step_logits(&mut unconverted);

    let (cfg, converted) = converted_weights(&rotation);
    let mut state = MetalQwen35State::new(&converted, &cfg, 4).expect("converted");
    state.engine.base_quarot_seed = Some(SEED);
    state.engine.base_prefusion_norms = Some(prefusion_norms(&cfg));
    state
        .load_lora_adapter(adapter(&cfg, &modules), 1.0, None)
        .expect("recorded norms rotate the adapter");
    let actual = two_step_logits(&mut state);

    let effect = max_abs_diff(&expected, &base_logits);
    let diff = max_abs_diff(&expected, &actual);
    assert!(effect > 1.0, "the adapter must move the logits: {effect}");
    // The f16 embedding rows round differently once rotated: measured 0.42
    // against an adapter effect of 164 here, while leaving out the
    // `(1 + weight)` scale on the adapter's A gives 89.
    assert!(
        diff < 0.01 * effect,
        "converted logits differ from the unconverted model's by {diff} \
         (adapter effect {effect})"
    );
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// A base converted before `quantize_index.json` recorded `prefusion_norms` loads with
/// no norms. On it the plain load refuses an input-side adapter, and all-zero explicit
/// norms load an adapter with no trained scale through the rotation alone: `(1 + 0)`
/// leaves every column of A unchanged before the counter-rotation, and B is untouched.
#[test]
fn zero_prefusion_norms_load_an_adapter_on_a_base_without_recorded_norms_by_rotation_alone() {
    let _gpu_guard = gpu_test_lock();
    let Some(_dev) = metal::Device::system_default() else {
        return;
    };
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let mut state = MetalQwen35State::new(&weights, &cfg, 4).expect("tiny fixture");
    state.engine.base_quarot_seed = Some(SEED);
    assert!(state.engine.base_prefusion_norms.is_none());

    let err = state
        .load_lora_adapter(adapter(&cfg, &MODULES), 1.0, None)
        .expect_err("a base without recorded norms refuses an input-side adapter");
    assert!(
        matches!(
            &err,
            InferenceError::QuarotPrefusionNormsMissing { layer: 0, module } if module == "q_proj"
        ),
        "{err:?}"
    );
    assert!(!state.has_lora_adapter());

    let zeros = vec![vec![0.0; cfg.hidden_size]; cfg.num_hidden_layers];
    let norms = PrefusionNorms::new(cfg.hidden_size, zeros.clone(), zeros).expect("zero norms");
    state
        .load_lora_adapter_with_prefusion_norms(adapter(&cfg, &MODULES), 1.0, None, &norms)
        .expect("zero norms load the adapter");

    let rotation = RandomizedHadamard::new(SEED, cfg.hidden_size).expect("rotation");
    let mut input_side = 0;
    for (layer, module) in adapter(&cfg, &MODULES).iter().zip(MODULES) {
        if lattice_quant::quarot::prefusion::PrefusionNormKind::for_module(module).is_none() {
            continue;
        }
        input_side += 1;
        let mut expected_a = layer.a.clone();
        lattice_quant::quarot::lora::counter_rotate_a(&mut expected_a, RANK, layer.d_in, &rotation)
            .expect("A rotates");
        let (a, b) = adapter_buffers(&state, module, RANK);
        assert_eq!(
            bits(&a),
            bits(&expected_a),
            "{module}: A must be the rotation of the given A"
        );
        assert_eq!(bits(&b), bits(&layer.b), "{module}: B must be the given B");
    }
    assert_eq!(input_side, 5);
}
