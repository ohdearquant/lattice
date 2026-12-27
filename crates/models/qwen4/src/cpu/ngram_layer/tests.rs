//! Real files for the n-gram rows, generated CPU weights for the rest of the layer.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
use lattice_weights::{SafetensorsFile, open_manifest_entry_once};
use serde_json::{Value, json};
use tempfile::tempdir;

use super::{FileRows, NgramFiles};
use crate::cpu::{DecoderLayer, StepInput};
use crate::{ModelPart, Qwen4Config, StoredElement, TensorSpec, expected_tensors};

const CONFIG: &str = include_str!("../../../tests/fixtures/small_decoder/config.json");

fn shard<'a>(specs: impl IntoIterator<Item = &'a TensorSpec>) -> Vec<u8> {
    let mut header = json!({});
    let mut data = Vec::new();
    for s in specs {
        let begin = data.len();
        let mut state = s
            .name
            .bytes()
            .fold(1u32, |v, x| v.wrapping_mul(31) ^ u32::from(x));
        for _ in 0..s.shape.iter().product::<usize>() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let f = ((state >> 24) as f32 - 128.0) / 1024.0;
            data.extend_from_slice(&((f.to_bits() >> 16) as u16).to_le_bytes());
        }
        header[&s.name] = json!({"shape":s.shape,"dtype":"BF16","data_offsets":[begin,data.len()]});
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut image = (header.len() as u64).to_le_bytes().to_vec();
    image.extend(header);
    image.extend(data);
    image
}

fn layers(root: &Path, store: CpuWeightStore) -> (DecoderLayer, DecoderLayer) {
    let mut json: Value = serde_json::from_str(CONFIG).unwrap();
    json["text_config"]["heads_per_ngram"] = json!(8);
    json["text_config"]["ple_embed_dim"] = json!(2048);
    let model = Qwen4Config::from_json(&json.to_string()).unwrap();
    let specs: Vec<_> = expected_tensors(&model)
        .into_iter()
        .filter(|s| {
            s.name.starts_with("model.language_model.layers.1.")
                && s.element == StoredElement::Float
        })
        .collect();
    let all = shard(&specs);
    let mut regular = SafetensorsFile::from_bytes(all).unwrap();
    let eager = DecoderLayer::load(&model.text, 1, &mut regular, store).unwrap();
    // The source for the file-backed layer has no table and cannot supply a fallback.
    let body = shard(specs.iter().filter(|s| s.part != ModelPart::NgramTable));
    let mut source = SafetensorsFile::from_bytes(body).unwrap();
    let parts: Vec<_> = specs
        .iter()
        .filter(|s| s.part == ModelPart::NgramTable)
        .collect();
    assert_eq!(parts.len(), 4);
    let mut map = HashMap::new();
    for (i, filename) in ["z.safetensors", "a.safetensors"].into_iter().enumerate() {
        let group = parts.iter().skip(i).step_by(2).copied();
        for part in group.clone() {
            map.insert(part.name.clone(), filename.to_owned());
        }
        fs::write(root.join(filename), shard(group)).unwrap();
    }
    let files = NgramFiles {
        open: Box::new(|file| open_manifest_entry_once(root, file)),
        weight_map: &map,
    };
    let disk =
        DecoderLayer::load_for_scoring(&model.text, 1, &mut source, store, Some(files)).unwrap();
    (eager, disk)
}

fn bits(values: &[f32]) -> Vec<u32> {
    assert!(values.iter().all(|n| n.is_finite()));
    values.iter().map(|n| n.to_bits()).collect()
}

fn compare(eager: &mut DecoderLayer, disk: &mut DecoderLayer, position: usize, token: u32) {
    let input = StepInput::text(token, position);
    let mut left: Vec<_> = (0..eager.width)
        .map(|i| ((i + position) % 17) as f32 / 32.0 - 0.25)
        .collect();
    let mut right = left.clone();
    let choices = eager.step(&mut left, input).unwrap();
    assert_eq!(disk.step(&mut right, input).unwrap(), choices);
    let a = &eager.ngram.as_ref().unwrap().rows.embedding;
    let b = &disk.ngram.as_ref().unwrap().rows.embedding;
    assert_eq!(b.len(), 16 * 128);
    assert_eq!(bits(a), bits(b));
    assert_eq!(bits(&left), bits(&right));
}

#[test]
fn file_rows_match_resident_layers_through_separators_and_reset() {
    for store in [CpuWeightStore::Bf16, CpuWeightStore::F32] {
        let dir = tempdir().unwrap();
        let (mut eager, mut disk) = layers(dir.path(), store);
        for _ in 0..2 {
            for (position, token) in [7, 40, 3, 96, 0, 12, 5, 3, 3, 9, 63, 25]
                .into_iter()
                .enumerate()
            {
                compare(&mut eager, &mut disk, position, token);
            }
            eager.reset();
            disk.reset();
        }
    }
}

#[test]
fn failure_on_the_sixteenth_row_allows_an_exact_retry() {
    let dir = tempdir().unwrap();
    let (mut eager, mut disk) = layers(dir.path(), CpuWeightStore::Bf16);
    for (i, token) in [7, 40, 96, 21].into_iter().enumerate() {
        compare(&mut eager, &mut disk, i, token);
    }
    let input = StepInput::text(3, 4);
    let n = disk.ngram.as_ref().unwrap();
    let mut rows = Vec::new();
    n.rows.table.rows(
        std::iter::once(&input.token).chain(&n.tokens),
        n.rows.separator,
        &mut rows,
    );
    assert_eq!(
        rows,
        [
            7, 19, 26, 58, 64, 91, 121, 165, 189, 231, 302, 330, 412, 451, 499, 575
        ]
    );
    assert_eq!(n.rows.shard_rows, 156);
    let row = rows[15] as usize;
    assert_eq!(row / n.rows.shard_rows, 3);
    let path = dir.path().join("a.safetensors");
    let image = fs::read(&path).unwrap();
    let header = SafetensorsFile::from_bytes(image.clone()).unwrap();
    let name = header
        .tensor_names_iter()
        .find(|s| s.ends_with(".shard_3.weight"))
        .unwrap();
    let start = header.tensor_file_range(name).unwrap().start;
    let end = start + (row % n.rows.shard_rows + 1) * 128 * 2;
    let tokens = n.tokens.clone();
    let conv = n.conv_inputs.clone();
    let mut streams = vec![0.125; disk.width];
    let original = bits(&streams);
    let mut nonfinite = image.clone();
    nonfinite[end - 2..end].copy_from_slice(&0x7fc1u16.to_le_bytes());
    // The header mappings have already been dropped. Only the last requested row is affected.
    for damaged in [&image[..end - 1], nonfinite.as_slice()] {
        fs::write(&path, damaged).unwrap();
        let error = disk.step(&mut streams, input).unwrap_err();
        if damaged.len() == image.len() {
            assert!(error.to_string().contains(name), "{error}");
            assert!(
                error.to_string().contains("element index 13823 "),
                "{error}"
            );
        } else {
            assert!(
                matches!(error, lattice_inference_core::InferenceError::Io(_)),
                "{error}"
            );
        }
        assert_eq!(bits(&streams), original);
        let after = disk.ngram.as_ref().unwrap();
        assert_eq!(after.tokens, tokens);
        assert_eq!(after.conv_inputs, conv);
    }
    fs::write(&path, image).unwrap();
    let mut reference = streams.clone();
    let expected = eager.step(&mut reference, input).unwrap();
    assert_eq!(disk.step(&mut streams, input).unwrap(), expected);
    assert_eq!(bits(&streams), bits(&reference));
    for (i, token) in [13, 51, 3, 0, 9, 66].into_iter().enumerate() {
        compare(&mut eager, &mut disk, i + 5, token);
    }
}

#[test]
fn file_rows_require_the_index_extent_dtype_and_shape() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let path = root.join("layer.safetensors");
    let spec = TensorSpec {
        name: "table".into(),
        shape: vec![2, 3],
        part: ModelPart::NgramTable,
        element: StoredElement::Float,
    };
    let mut image = shard([&spec]);
    let mut data = image.len() - 12;
    for word in [0x8000u16, 1, 0x7f7f, 0xff7f, 0, 0xbf80] {
        image[data..data + 2].copy_from_slice(&word.to_le_bytes());
        data += 2;
    }
    fs::write(&path, &image).unwrap();
    let open = |map: &HashMap<String, String>, shape| {
        FileRows::open(
            NgramFiles {
                open: Box::new(|file| open_manifest_entry_once(root, file)),
                weight_map: map,
            },
            std::iter::once(spec.name.clone()),
            shape,
        )
    };
    let map = HashMap::from([(spec.name.clone(), "layer.safetensors".to_owned())]);
    assert!(open(&HashMap::new(), [2, 3]).is_err());
    assert!(open(&map, [3, 2]).is_err());
    assert!(open(&map, [usize::MAX, 2]).is_err());
    let mut rows = open(&map, [2, 3]).unwrap();
    // Even if the name is replaced, rows must still use the handle that supplied the header.
    fs::rename(&path, root.join("original.safetensors")).unwrap();
    fs::write(&path, [0; 12]).unwrap();
    assert!(open(&map, [2, 3]).is_err());
    let mut values = [0.0; 3];
    rows.read(0, 1, &mut values).unwrap();
    assert_eq!(bits(&values), [0xff7f0000, 0, 0xbf800000]);
    rows.read(0, 0, &mut values).unwrap();
    assert_eq!(bits(&values), [0x80000000, 0x00010000, 0x7f7f0000]);
    assert!(rows.read(0, 2, &mut values).is_err());
    assert!(rows.read(1, 0, &mut values).is_err());
    assert!(rows.read(0, 0, &mut values[..2]).is_err());
    drop(rows);
    let pos = image.windows(6).position(|b| b == br#""BF16""#).unwrap();
    image[pos..pos + 6].copy_from_slice(br#""F16" "#);
    fs::write(&path, &image).unwrap();
    let error = open(&map, [2, 3]).unwrap_err();
    assert!(error.to_string().contains("BF16"), "{error}");
}
