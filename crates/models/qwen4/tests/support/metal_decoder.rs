//! Include this module by path from a Metal unit test or an integration test.
//! The CPU receives the values decoded from the exact blocks available to the device.

use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
use lattice_weights::TensorSource;
use lattice_weights::q4_weights::{Q4_BLOCK_WEIGHTS, quantize_bf16_to_q4};

use crate::cpu::{Decoder, DecoderStep, StepInput};
use crate::{ModelPart, Qwen4Config, StoredElement, expected_tensors};

#[path = "generated.rs"]
mod generated;
pub(crate) use generated::GeneratedTensors;

pub(crate) const CONFIG: &str = include_str!("../fixtures/metal_decoder/config.json");

// Fixed before measuring margins. EOS is an input here, never a stopping condition.
const TOKENS: [u32; 40] = [
    7, 40, 3, 96, 0, 12, 5, 40, 3, 3, 71, 8, 8, 55, 20, 33, 7, 40, 61, 2, 90, 14, 3, 77, 41, 1, 36,
    5, 9, 0, 96, 44, 3, 11, 22, 33, 44, 55, 66, 77,
];

pub(crate) struct Reference {
    pub(crate) config: Qwen4Config,
    pub(crate) weights: GeneratedTensors,
    pub(crate) steps: Vec<(StepInput, DecoderStep)>,
}

pub(crate) fn reference() -> Reference {
    reference_of(Qwen4Config::from_json(CONFIG).unwrap(), |index| [index; 3])
}

/// The same tokens through another configuration, each at the position given for its index.
pub(crate) fn reference_of(
    config: Qwen4Config,
    position: impl Fn(usize) -> [usize; 3],
) -> Reference {
    let mut weights = GeneratedTensors::new(&config);
    for spec in expected_tensors(&config) {
        let name = &spec.name;
        if spec.part != ModelPart::Decoder
            || spec.element != StoredElement::Float
            || !(spec.shape.len() == 2 || name.contains(".mlp.experts."))
            || matches!(
                name.rsplit('.').nth(1),
                Some(
                    "gate"
                        | "in_proj_a"
                        | "in_proj_b"
                        | "block_inject_weight"
                        | "shared_expert_gate"
                )
            )
        {
            continue;
        }
        let (bits, shape) = weights.get_bf16_bits_owned(name).unwrap().unwrap();
        assert!(
            shape.last().unwrap().is_multiple_of(Q4_BLOCK_WEIGHTS),
            "{name}"
        );
        let packed = quantize_bf16_to_q4(&bits, &shape).unwrap();
        assert!(weights.q4.insert(spec.name, packed).is_none());
    }

    weights.reads.clear();
    let mut decoder = Decoder::load(&config.text, &mut weights, CpuWeightStore::F32).unwrap();
    let steps = TOKENS
        .into_iter()
        .enumerate()
        .map(|(index, token)| {
            let position = position(index);
            let input = StepInput { token, position };
            (input, decoder.step(input).unwrap())
        })
        .collect();
    Reference {
        config,
        weights,
        steps,
    }
}
