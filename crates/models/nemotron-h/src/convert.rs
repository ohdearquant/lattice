//! Quantize a local checkpoint without holding a whole tensor or keeping shards mapped.
//!
//! The routed experts hold more than nine tenths of the weights and get 4 bits. In 4 bits the other
//! matrices raised the perplexity of the published model more than all these experts did, so they
//! get 8.

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) mod metal_weights;
#[cfg(test)]
pub(crate) mod tests;

use std::collections::BTreeMap;
use std::path::Path;

use lattice_inference_core::InferenceError;
pub use lattice_weights::converted::ConversionReport;
use lattice_weights::converted::{self, Layout, Output, Packing, Stored};
use lattice_weights::q4_weights::Q4_BLOCK_WEIGHTS;

use crate::config::read_config;
use crate::{NemotronHConfig, StoredElement, TensorSpec, expected_tensors};

const FAMILY: &str = "Nemotron-H";

/// The name for one matrix of all routed experts of a layer, given that of one expert.
fn bank(name: &str) -> Option<String> {
    let (layer, expert) = name.split_once(".experts.")?;
    let (_, matrix) = expert.split_once('.')?;
    Some(format!("{layer}.experts.{matrix}"))
}

fn output(spec: TensorSpec) -> Output {
    // A small change of a score can choose another expert, so routers keep their precision. The
    // embedding is only read by row.
    let kept = [".gate.weight", ".embeddings.weight"];
    let packed = spec.element == StoredElement::Bf16
        && matches!(spec.shape[..], [_, width] if width.is_multiple_of(Q4_BLOCK_WEIGHTS))
        && !kept.into_iter().any(|end| spec.name.ends_with(end));
    Output {
        name: spec.name,
        shape: spec.shape,
        stored: match spec.element {
            StoredElement::Bf16 => Stored::Bf16,
            StoredElement::F32 => Stored::F32,
        },
        packed: packed.then_some(Packing::U8),
        parts: Vec::new(),
    }
}

/// The files of a converted checkpoint. The routed experts of a layer share one file for each of
/// their matrices, in their order, so that the GPU finds them a fixed distance apart.
fn outputs(config: &NemotronHConfig) -> Vec<Output> {
    let mut outputs = Vec::new();
    let mut banks = BTreeMap::<String, Output>::new();
    for spec in expected_tensors(config) {
        let Some(name) = bank(&spec.name) else {
            outputs.push(output(spec));
            continue;
        };
        // The decoder reads experts in 4 bits only. The converter refuses rows that do not fill
        // whole blocks.
        let expert = Output {
            packed: Some(Packing::Q4),
            ..output(spec)
        };
        let bank = banks.entry(name.clone()).or_insert_with(|| Output {
            name,
            shape: [&[0], expert.shape.as_slice()].concat(),
            parts: Vec::new(),
            ..expert.clone()
        });
        bank.shape[0] += 1;
        bank.parts.push(expert.name);
    }
    outputs.extend(banks.into_values());
    outputs
}

/// Convert an immutable directory into KHQ4 v2 and safetensors files, one for each tensor and one
/// for each matrix of all routed experts of a layer. The experts get 4 bits and all other matrices 8,
/// except for the routers and the embedding, which stay BF16. Repeating the command resumes a partial
/// conversion or verifies a complete one.
///
/// # Errors
///
/// Refuses unclaimed, missing, misplaced or mismatched tensors, non-finite values,
/// incompatible previous output and I/O failures. The final index is published last.
pub fn quantize(input: &Path, output: &Path) -> Result<ConversionReport, InferenceError> {
    let config = &read_config(input)?;
    let layout = Layout {
        family: FAMILY,
        records: ".nemotron_h",
        config,
        outputs: outputs(&NemotronHConfig::from_json(config)?),
    };
    converted::convert(&layout, input, output)
}
