//! The two small decoder fixtures share this deterministic BF16 source.

use std::collections::BTreeMap;

use lattice_inference_core::InferenceError;
use lattice_weights::TensorSource;
use lattice_weights::q4_weights::{Q4Tensor, dequantize_q4_to_f32};

use crate::{Qwen4Config, StoredElement, expected_tensors};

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

pub(crate) struct GeneratedTensors {
    pub(crate) shapes: BTreeMap<String, Vec<usize>>,
    pub(crate) reads: Vec<String>,
    pub(crate) q4: BTreeMap<String, Q4Tensor>,
}

impl GeneratedTensors {
    pub(crate) fn new(config: &Qwen4Config) -> Self {
        Self {
            shapes: expected_tensors(config)
                .into_iter()
                .filter(|spec| spec.element == StoredElement::Float)
                .map(|spec| (spec.name, spec.shape))
                .collect(),
            reads: Vec::new(),
            q4: BTreeMap::new(),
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
        let values = match self.q4.get(name) {
            Some(packed) => dequantize_q4_to_f32(packed),
            None => generated(name, shape.iter().product()),
        };
        Ok((values, shape.clone()))
    }

    fn get_bf16_bits_owned(
        &mut self,
        name: &str,
    ) -> Result<Option<(Vec<u16>, Vec<usize>)>, InferenceError> {
        if self.q4.contains_key(name) {
            return Ok(None);
        }
        let (values, shape) = self.get_f32_tensor_owned(name)?;
        let bits = values.iter().map(|value| (value.to_bits() >> 16) as u16);
        Ok(Some((bits.collect(), shape)))
    }
}
