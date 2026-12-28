//! Convert a local Qwen4 checkpoint without materialising its tensors or keeping shards mapped.

#[cfg(test)]
pub(crate) mod checked;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) mod metal_weights;

use std::path::Path;

use lattice_inference_core::InferenceError;
use lattice_weights::bounded_config::read_config_json_bounded;
pub use lattice_weights::converted::ConversionReport;
use lattice_weights::converted::{self, Layout, Output, Packing, Stored};
use lattice_weights::q4_weights::Q4_BLOCK_WEIGHTS;

use crate::{ModelPart, Qwen4Config, StoredElement, TensorSpec, expected_tensors};

pub(crate) const FAMILY: &str = "Qwen4";

/// The file of one tensor.
fn output(spec: TensorSpec) -> Output {
    // Routing decisions and the small gates keep the checkpoint's precision.
    const BF16_GATES: [&str; 5] = [
        ".mlp.gate.weight",
        ".linear_attn.in_proj_a.weight",
        ".linear_attn.in_proj_b.weight",
        ".block_inject_weight.weight",
        ".mlp.shared_expert_gate.weight",
    ];
    let packed = spec.part == ModelPart::Decoder
        && spec.element == StoredElement::Float
        && !BF16_GATES
            .into_iter()
            .any(|suffix| spec.name.ends_with(suffix))
        && (spec.shape.len() == 2
            || spec.name.ends_with(".mlp.experts.gate_up_proj")
            || spec.name.ends_with(".mlp.experts.down_proj"))
        && spec
            .shape
            .last()
            .is_some_and(|width| width.is_multiple_of(Q4_BLOCK_WEIGHTS));
    Output {
        name: spec.name,
        shape: spec.shape,
        stored: match spec.element {
            StoredElement::Float => Stored::Bf16,
            StoredElement::Int64 => Stored::I64,
        },
        packed: packed.then_some(Packing::Q4),
        parts: Vec::new(),
    }
}

fn read_config(root: &Path) -> Result<String, InferenceError> {
    read_config_json_bounded(&root.join("config.json"), "Qwen4 config")
}

/// `config` is the text of `config.json`.
fn layout(config: &str) -> Result<Layout<'_>, InferenceError> {
    let specs = expected_tensors(&Qwen4Config::from_json(config)?);
    Ok(Layout {
        family: FAMILY,
        records: ".qwen4",
        config,
        outputs: specs.into_iter().map(output).collect(),
    })
}

/// Convert an immutable directory into per-tensor KHQ4 v2 and safetensors files.
/// Repeating the command resumes a partial conversion or verifies a complete one.
///
/// # Errors
///
/// Refuses unclaimed, missing, misplaced or mismatched tensors, non-finite values,
/// incompatible previous output and I/O failures. The final index is published last.
pub fn convert_q4(input: &Path, output: &Path) -> Result<ConversionReport, InferenceError> {
    converted::convert(&layout(&read_config(input)?)?, input, output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lattice_weights::converted::PAGE;
    use lattice_weights::q4_weights::Q4_BLOCK_BYTES;

    #[test]
    fn the_published_layout_keeps_all_128_tables_and_packs_the_80_routed_arrays() {
        let config =
            Qwen4Config::from_json(include_str!("../tests/fixtures/qwen4_35b_a3b_config.json"))
                .unwrap();
        let mut counts = [0; 5];
        let mut gates = [0; 5];
        let mut extra_bytes = 0_usize;
        for spec in expected_tensors(&config) {
            let part = spec.part;
            let output = output(spec);
            let numel = output.shape.iter().product::<usize>();
            if part == ModelPart::Decoder {
                let kind = output.name.rsplit('.').nth(1);
                if let Some(i) = [
                    "gate",
                    "in_proj_a",
                    "in_proj_b",
                    "block_inject_weight",
                    "shared_expert_gate",
                ]
                .iter()
                .position(|&name| Some(name) == kind)
                {
                    assert_eq!(output.stored, Stored::Bf16, "{}", output.name);
                    assert_eq!(output.packed, None, "{}", output.name);
                    gates[i] += 1;
                    extra_bytes += 2 * numel - numel / Q4_BLOCK_WEIGHTS * Q4_BLOCK_BYTES;
                }
            }
            if output.packed == Some(Packing::Q4) {
                assert_eq!(part, ModelPart::Decoder);
                counts[0] += 1;
                if let [experts, rows, width] = output.shape.as_slice() {
                    assert_eq!(*experts, 256);
                    let stride = rows * (width / Q4_BLOCK_WEIGHTS) * Q4_BLOCK_BYTES;
                    let expected = if output.name.ends_with(".gate_up_proj") {
                        1_310_720
                    } else {
                        assert!(output.name.ends_with(".down_proj"));
                        655_360
                    };
                    assert_eq!(stride, expected, "{}", output.name);
                    assert!(stride.is_multiple_of(PAGE));
                    counts[1] += 1;
                }
            } else if output.stored == Stored::I64 {
                counts[2] += 1;
            } else {
                counts[3] += 1;
                counts[4] += usize::from(part == ModelPart::NgramTable);
            }
        }
        assert_eq!(counts, [506, 80, 3, 957, 128]);
        assert_eq!(gates, [40, 30, 30, 80, 40]);
        assert_eq!(extra_bytes, 37_959_680);
    }
}
