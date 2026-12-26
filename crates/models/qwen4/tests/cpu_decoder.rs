//! The CPU decoder of a small model against recorded values, and against itself.
//!
//! `fixtures/small_decoder/generate.py`, a second implementation, computes the recorded values.
//! Both sides generate the weights from the tensor names, so the fixtures hold no weights.

use std::collections::BTreeMap;

use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
use lattice_inference_core::InferenceError;
use lattice_model_qwen4::cpu::{Decoder, DecoderEnds, DecoderLayer, DecoderStep, StepInput};
use lattice_model_qwen4::{ModelPart, Qwen4Config, StoredElement, expected_tensors};
use lattice_weights::TensorSource;
use serde::Deserialize;

const CONFIG: &str = include_str!("fixtures/small_decoder/config.json");
const EXPECTED: &str = include_str!("fixtures/small_decoder/expected.json");

#[derive(Deserialize)]
struct Expected {
    tokens: Vec<u32>,
    positions: Vec<[usize; 3]>,
    /// Whole token groups read by the sparse-attention layer, for each token.
    groups: Vec<Vec<usize>>,
    /// Experts for each layer and token, highest router weight first.
    experts: Vec<Vec<Vec<usize>>>,
    /// The token with the highest score after each token.
    next: Vec<usize>,
    /// The first scores of each token.
    logits: Vec<Vec<f32>>,
}

impl Expected {
    fn inputs(&self) -> Vec<StepInput> {
        self.tokens
            .iter()
            .zip(&self.positions)
            .map(|(&token, &position)| StepInput { token, position })
            .collect()
    }
}

fn expected() -> Expected {
    serde_json::from_str(EXPECTED).unwrap()
}

fn small_config() -> Qwen4Config {
    Qwen4Config::from_json(CONFIG).unwrap()
}

/// Multiples of 1/256 in [-1/4, 1/4), which BF16 holds exactly.
fn generated(name: &str, len: usize) -> Vec<f32> {
    const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut state = name.bytes().fold(0xCBF2_9CE4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3)
    });
    (0..len)
        .map(|_| {
            state = state.wrapping_add(GAMMA);
            let mut value = state;
            value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            value ^= value >> 31;
            ((value >> 57) as f32 - 64.0) / 256.0
        })
        .collect()
}

struct GeneratedTensors {
    shapes: BTreeMap<String, Vec<usize>>,
    reads: Vec<String>,
}

impl GeneratedTensors {
    fn new(config: &Qwen4Config) -> Self {
        Self {
            shapes: expected_tensors(config)
                .into_iter()
                .filter(|spec| spec.element == StoredElement::Float)
                .map(|spec| (spec.name, spec.shape))
                .collect(),
            reads: Vec::new(),
        }
    }
}

impl TensorSource for GeneratedTensors {
    fn has_tensor(&mut self, name: &str) -> Result<bool, InferenceError> {
        Ok(self.shapes.contains_key(name))
    }

    fn tensor_shape(&mut self, name: &str) -> Result<Option<Vec<usize>>, InferenceError> {
        Ok(self.shapes.get(name).cloned())
    }

    fn get_f32_tensor_owned(
        &mut self,
        name: &str,
    ) -> Result<(Vec<f32>, Vec<usize>), InferenceError> {
        let Some(shape) = self.shapes.get(name) else {
            return Err(InferenceError::MissingTensor(name.to_string()));
        };
        self.reads.push(name.to_string());
        Ok((generated(name, shape.iter().product()), shape.clone()))
    }

    fn get_bf16_bits_owned(
        &mut self,
        name: &str,
    ) -> Result<Option<(Vec<u16>, Vec<usize>)>, InferenceError> {
        let (values, shape) = self.get_f32_tensor_owned(name)?;
        let bits = values.iter().map(|value| (value.to_bits() >> 16) as u16);
        Ok(Some((bits.collect(), shape)))
    }
}

fn decoder(config: &Qwen4Config, store: CpuWeightStore) -> Decoder {
    Decoder::load(&config.text, &mut GeneratedTensors::new(config), store).unwrap()
}

fn run(decoder: &mut Decoder, inputs: &[StepInput]) -> Vec<DecoderStep> {
    inputs
        .iter()
        .map(|&input| decoder.step(input).unwrap())
        .collect()
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

#[test]
fn both_weight_stores_give_the_recorded_choices_and_logits() {
    let expected = expected();
    let config = small_config();
    let group_size = config.text.sparse_attention.group_size;
    let mut reads = (1..).zip(&expected.groups);
    assert!(
        reads.any(|(tokens, read)| read.len() < tokens / group_size),
        "no token leaves a group out"
    );
    for store in [CpuWeightStore::F32, CpuWeightStore::Bf16] {
        let steps = run(&mut decoder(&config, store), &expected.inputs());
        assert_eq!(steps.len(), expected.logits.len());
        for (token, step) in steps.iter().enumerate() {
            let experts: Vec<_> = expected.experts.iter().map(|layer| &layer[token]).collect();
            let chosen: Vec<_> = step.choices.iter().map(|choice| &choice.experts).collect();
            assert_eq!(chosen, experts, "{store}, token {token}");
            let groups: Vec<_> = step.choices.iter().map(|choice| &choice.groups).collect();
            let sparse = Some(expected.groups[token].clone());
            assert_eq!(
                groups,
                [&None, &None, &None, &sparse],
                "{store}, token {token}"
            );
            assert_eq!(step.logits.len(), config.text.vocab_size());
            let scores = step.logits.iter().enumerate();
            let next = scores.max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0;
            assert_eq!(next, expected.next[token], "{store}, token {token}");
            let recorded = &expected.logits[token];
            let difference = largest_difference(&step.logits[..recorded.len()], recorded);
            assert!(difference < 1e-4, "{store}, token {token}: {difference}");
        }
    }
}

#[test]
fn one_layer_at_a_time_gives_the_same_logits() {
    let config = small_config();
    let text = &config.text;
    let source = &mut GeneratedTensors::new(&config);
    let store = CpuWeightStore::Bf16;
    let inputs = expected().inputs();
    let ends = DecoderEnds::load(text, source, store).unwrap();
    let mut streams: Vec<Vec<f32>> = inputs
        .iter()
        .map(|input| ends.embed(input.token).unwrap())
        .collect();
    for index in 0..text.layers.len() {
        let mut layer = DecoderLayer::load(text, index, source, store).unwrap();
        for (streams, &input) in streams.iter_mut().zip(&inputs) {
            layer.step(streams, input).unwrap();
        }
    }
    let whole = run(&mut decoder(&config, store), &inputs);
    for (streams, step) in streams.iter().zip(whole) {
        assert_eq!(ends.logits(streams).unwrap(), step.logits);
    }
}

#[test]
fn loading_reads_every_float_tensor_of_the_decoder_once() {
    let config = small_config();
    let mut names = Vec::new();
    for spec in expected_tensors(&config) {
        assert!(matches!(
            spec.part,
            ModelPart::Decoder | ModelPart::NgramTable
        ));
        if spec.element == StoredElement::Float {
            names.push(spec.name);
        }
    }
    names.sort();
    for store in [CpuWeightStore::F32, CpuWeightStore::Bf16] {
        let mut source = GeneratedTensors::new(&config);
        Decoder::load(&config.text, &mut source, store).unwrap();
        source.reads.sort();
        assert_eq!(source.reads, names, "{store}");
    }
}

#[test]
fn reset_starts_a_new_sequence() {
    let inputs = expected().inputs();
    let mut decoder = decoder(&small_config(), CpuWeightStore::F32);
    let first = run(&mut decoder, &inputs);
    assert_ne!(run(&mut decoder, &inputs[..1]), first[..1]);
    decoder.reset();
    assert_eq!(run(&mut decoder, &inputs), first);
}

#[test]
fn a_tensor_of_another_shape_is_refused_by_name() {
    let config = small_config();
    let names: Vec<String> = GeneratedTensors::new(&config).shapes.into_keys().collect();
    for changed in names {
        let mut source = GeneratedTensors::new(&config);
        if let Some(shape) = source.shapes.get_mut(&changed) {
            shape.push(1);
        }
        for store in [CpuWeightStore::F32, CpuWeightStore::Bf16] {
            match Decoder::load(&config.text, &mut source, store) {
                Err(InferenceError::ShapeMismatch { name, .. }) => assert_eq!(name, changed),
                other => panic!("{changed}: {:?}", other.err()),
            }
        }
    }
}

#[test]
fn inputs_the_model_does_not_have_are_refused() {
    let config = small_config();
    let source = &mut GeneratedTensors::new(&config);
    let text = &config.text;
    let store = CpuWeightStore::F32;
    let outside = StepInput::text(text.vocab_size() as u32, 0);

    let ends = DecoderEnds::load(text, source, store).unwrap();
    let mut streams = ends.embed(0).unwrap();
    let mut layer = DecoderLayer::load(text, 0, source, store).unwrap();
    let missing_layer = DecoderLayer::load(text, text.layers.len(), source, store);
    for (refusal, message) in [
        (ends.embed(outside.token).err(), "token 97"),
        (ends.logits(&streams[1..]).err(), "95 values instead of 96"),
        (layer.step(&mut streams, outside).err(), "token 97"),
        (
            layer.step(&mut streams[1..], StepInput::text(0, 0)).err(),
            "95 values instead of 96",
        ),
        (missing_layer.err(), "layer 4"),
    ] {
        let refusal = refusal.map(|error| error.to_string());
        assert!(
            refusal.as_ref().is_some_and(|text| text.contains(message)),
            "{message}: {refusal:?}"
        );
    }
}
