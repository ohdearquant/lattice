//! Synthetic checkpoint shared by the conversion and scoring controls.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use lattice_inference_core::InferenceError;
use lattice_weights::TensorSource;
use serde_json::{Value, json};

use crate::{ModelPart, Qwen4Config, StoredElement, TensorSpec, expected_tensors};

pub(crate) fn fixture(root: &Path) -> Vec<TensorSpec> {
    let mut config: Value =
        serde_json::from_str(include_str!("../fixtures/small_decoder/config.json")).unwrap();
    for key in [
        "hidden_size",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
    ] {
        config["text_config"][key] = json!(32);
    }
    // Even n-gram rows now span a full block. They must still stay BF16.
    config["text_config"]["ple_embed_dim"] = json!(128);
    fs::write(root.join("config.json"), config.to_string()).unwrap();
    expected_tensors(&Qwen4Config::from_dir(root).unwrap())
}

pub(crate) fn shard(specs: &[TensorSpec]) -> Vec<u8> {
    let mut header = json!({});
    let mut data = Vec::new();
    for spec in specs {
        let start = data.len();
        let n = spec.shape.iter().product::<usize>();
        let dtype = match spec.element {
            StoredElement::Float => {
                let mut state = spec
                    .name
                    .bytes()
                    .fold(1_u32, |s, b| s.wrapping_mul(31) ^ u32::from(b));
                for _ in 0..n {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let value = ((state >> 24) as f32 - 128.0) / 512.0;
                    data.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
                }
                "BF16"
            }
            StoredElement::Int64 => {
                for i in 0..n {
                    data.extend_from_slice(&(i64::MAX - i as i64).to_le_bytes());
                }
                "I64"
            }
        };
        header[&spec.name] =
            json!({"shape":spec.shape, "dtype":dtype, "data_offsets":[start, data.len()]});
    }
    let mut bytes = serde_json::to_vec(&header).unwrap();
    bytes.resize(bytes.len().next_multiple_of(8), b' ');
    let mut result = (bytes.len() as u64).to_le_bytes().to_vec();
    result.extend(bytes);
    result.extend(data);
    result
}

pub(crate) fn packed(spec: &TensorSpec) -> bool {
    let name = &spec.name;
    spec.part == ModelPart::Decoder
        && !matches!(
            name.rsplit('.').nth(1),
            Some("gate" | "in_proj_a" | "in_proj_b" | "block_inject_weight" | "shared_expert_gate")
        )
        && (spec.shape.len() == 2 || name.contains(".experts."))
        && spec.shape.last().unwrap().is_multiple_of(32)
}

#[derive(Default)]
pub(crate) struct Matrices(pub(crate) BTreeMap<String, (Vec<f32>, Vec<usize>)>);

impl TensorSource for Matrices {
    fn has_tensor(&mut self, name: &str) -> Result<bool, InferenceError> {
        Ok(self.0.contains_key(name))
    }
    fn tensor_shape(&mut self, name: &str) -> Result<Option<Vec<usize>>, InferenceError> {
        Ok(self.0.get(name).map(|(_, shape)| shape.clone()))
    }
    fn get_f32_tensor_owned(
        &mut self,
        name: &str,
    ) -> Result<(Vec<f32>, Vec<usize>), InferenceError> {
        self.0
            .remove(name)
            .ok_or_else(|| InferenceError::MissingTensor(name.to_owned()))
    }
}
