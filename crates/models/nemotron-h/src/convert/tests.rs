use std::fs;

use lattice_weights::converted::PAGE;
use lattice_weights::q4_weights::{Q4_BLOCK_BYTES, q4_block_bytes, quantize_bf16_to_q4};
use lattice_weights::u8_blocks::{U8_BLOCK_BYTES, pack_bf16};
use serde_json::{Map, json};
use tempfile::{TempDir, tempdir};

use super::*;
use crate::cpu::tests::small_config;

/// A checkpoint of two files that hold the tensors in no simple order. `data` gives their bytes.
pub(crate) fn checkpoint(config: &str, data: impl Fn(&TensorSpec) -> Vec<u8>) -> TempDir {
    let dir = tempdir().unwrap();
    let mut specs = expected_tensors(&NemotronHConfig::from_json(config).unwrap());
    specs.reverse();
    let mut places = Map::new();
    for shard in 0..2 {
        let file = format!("model-{shard}.safetensors");
        let mut header = Map::new();
        let mut payload = Vec::new();
        for (i, spec) in specs.iter().enumerate() {
            if i / 3 % 2 != shard {
                continue;
            }
            let start = payload.len();
            payload.extend(data(spec));
            let dtype = match spec.element {
                StoredElement::Bf16 => "BF16",
                StoredElement::F32 => "F32",
            };
            let place = json!({
                "dtype": dtype, "shape": spec.shape, "data_offsets": [start, payload.len()],
            });
            header.insert(spec.name.clone(), place);
            places.insert(spec.name.clone(), json!(file));
        }
        let header = serde_json::to_vec(&header).unwrap();
        let len = (header.len() as u64).to_le_bytes();
        let bytes = [len.as_slice(), &header, &payload].concat();
        fs::write(dir.path().join(file), bytes).unwrap();
    }
    let index = json!({ "metadata": {}, "weight_map": places }).to_string();
    fs::write(dir.path().join("model.safetensors.index.json"), index).unwrap();
    fs::write(dir.path().join("config.json"), config).unwrap();
    dir
}

/// Finite values that depend on the name.
fn data(spec: &TensorSpec) -> Vec<u8> {
    let seed = spec
        .name
        .bytes()
        .fold(17u32, |s, b| s.wrapping_mul(16_777_619) ^ u32::from(b));
    let count = spec.shape.iter().product::<usize>() as u32;
    let values = (0..count).map(|i| {
        let bits = seed.wrapping_add(i).wrapping_mul(2_654_435_761) >> 24;
        (bits as f32 - 128.0) / 128.0
    });
    match spec.element {
        StoredElement::Bf16 => values
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        StoredElement::F32 => values.flat_map(f32::to_le_bytes).collect(),
    }
}

#[test]
fn the_published_layout_stacks_the_experts_and_gives_the_other_matrices_more_bits() {
    let config = include_str!("../../tests/fixtures/cascade3_config.json");
    let config = NemotronHConfig::from_json(config).unwrap();
    let outputs = outputs(&config);
    let mut sources = 0;
    let mut banks = Vec::new();
    let [mut four, mut eight, mut kept] = [[0; 2]; 3];
    for output in &outputs {
        let count: usize = output.shape.iter().product();
        sources += output.parts.len().max(1);
        let blocks = count / Q4_BLOCK_WEIGHTS;
        let (files, bytes) = match output.packed {
            Some(Packing::Q4) => (&mut four, blocks * Q4_BLOCK_BYTES),
            Some(Packing::U8) => (&mut eight, blocks * U8_BLOCK_BYTES),
            None if output.stored == Stored::F32 => (&mut kept, 4 * count),
            None => (&mut kept, 2 * count),
        };
        files[0] += 1;
        files[1] += bytes;
        if ["gate.weight", "embeddings.weight"]
            .iter()
            .any(|end| output.name.ends_with(end))
        {
            assert_eq!(output.packed, None, "{}", output.name);
        }
        assert_eq!(output.packed == Some(Packing::Q4), !output.parts.is_empty());
        if !output.parts.is_empty() {
            for (i, part) in output.parts.iter().enumerate() {
                let expert = format!(".experts.{i}.");
                assert_eq!(part.replace(&expert, ".experts."), output.name);
                assert_ne!(part, &output.name);
            }
            banks.push(output.shape.as_slice());
        }
    }
    assert_eq!((outputs.len(), sources), (401, 6243));
    banks.sort_unstable();
    banks.dedup();
    assert_eq!(banks, [[128, 1856, 2688], [128, 2688, 1856]]);
    assert_eq!(four, [46, 18_359_255_040]);
    assert_eq!(eight, [117, 2_072_189_952]);
    assert_eq!(kept, [238, 722_377_088]);
}

// The decoder reads experts in 4 bits only.
#[test]
fn experts_of_partial_blocks_are_refused_before_anything_is_written() {
    for (field, matrix) in [
        ("hidden_size", "up_proj"),
        ("moe_intermediate_size", "down_proj"),
    ] {
        let mut config: serde_json::Value = serde_json::from_str(&small_config("E")).unwrap();
        config[field] = json!(33);
        let source = checkpoint(&config.to_string(), data);
        let target = tempdir().unwrap();
        let error = quantize(source.path(), target.path()).unwrap_err();
        let error = error.to_string();
        assert!(
            error.contains(matrix) && error.contains("whole blocks"),
            "{error}"
        );
        assert!(fs::read_dir(target.path()).unwrap().next().is_none());
    }
}

#[test]
fn every_file_holds_the_bytes_of_its_tensors_in_order() {
    let config = small_config("ME*E");
    let source = checkpoint(&config, data);
    let target = tempdir().unwrap();
    let report = quantize(source.path(), target.path()).unwrap();
    let config = NemotronHConfig::from_json(&config).unwrap();
    let specs: BTreeMap<_, _> = expected_tensors(&config)
        .into_iter()
        .map(|spec| (spec.name.clone(), spec))
        .collect();
    let outputs = outputs(&config);
    assert_eq!((report.written, report.reused), (outputs.len(), 0));
    assert_eq!(outputs.len(), specs.len() - 4 * 12 + 4);
    for output in outputs {
        let parts = if output.parts.is_empty() {
            vec![output.name.clone()]
        } else {
            output.parts
        };
        let mut expected = Vec::new();
        for part in &parts {
            let spec = &specs[part];
            let bytes = data(spec);
            match output.packed {
                Some(Packing::Q4) => {
                    let bits: Vec<_> = bytes
                        .chunks_exact(2)
                        .map(|b| u16::from_le_bytes([b[0], b[1]]))
                        .collect();
                    let tensor = quantize_bf16_to_q4(&bits, &spec.shape).unwrap();
                    expected.extend_from_slice(q4_block_bytes(&tensor.blocks));
                }
                Some(Packing::U8) => pack_bf16(&bytes, &mut expected).unwrap(),
                None => expected.extend(bytes),
            }
        }
        let (extension, header) = match output.packed {
            Some(Packing::Q4) => ("q4", 44),
            _ => ("safetensors", PAGE),
        };
        let file = format!("{}.{extension}", output.name.replace('.', "_"));
        let file = fs::read(target.path().join(file)).unwrap();
        assert_eq!(file.len(), header + expected.len(), "{}", output.name);
        assert!(file[header..] == expected, "{}", output.name);
    }
    let report = quantize(source.path(), target.path()).unwrap();
    assert_eq!(report.written, 0);
}
