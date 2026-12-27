use super::*;
use crate::convert::{PAGE, convert_q4};
use crate::cpu::NgramRows;
use crate::metal::tests::metal_decoder as fixture;
use crate::metal::{Decoder, HistoryFormat};
use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
use lattice_metal_runtime::measurement::gpu_test_lock;
use lattice_weights::TensorSource;
use sha2::{Digest, Sha256};
use std::fs;
use tempfile::{TempDir, tempdir};

const HEAD: &str = "lm_head.weight";
const BANK: &str = "model.language_model.layers.0.mlp.experts.gate_up_proj";
const GATE: &str = "model.language_model.layers.0.mlp.shared_expert_gate.weight";

fn device() -> Option<Device> {
    let device = Device::system_default();
    assert!(
        device.is_some() || std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
        "no Metal device"
    );
    device
}

fn checkpoint() -> TempDir {
    let config = Qwen4Config::from_json(fixture::CONFIG).unwrap();
    let mut weights = fixture::GeneratedTensors::new(&config);
    let mut header = serde_json::json!({});
    let mut data = Vec::new();
    for spec in expected_tensors(&config) {
        let start = data.len();
        let dtype = match spec.element {
            StoredElement::Float => {
                let (bits, _) = weights.get_bf16_bits_owned(&spec.name).unwrap().unwrap();
                data.extend(bits.into_iter().flat_map(u16::to_le_bytes));
                "BF16"
            }
            StoredElement::Int64 => {
                data.resize(start + 8 * spec.shape.iter().product::<usize>(), 0);
                "I64"
            }
        };
        header[&spec.name] = serde_json::json!({"dtype":dtype, "shape":spec.shape, "data_offsets":[start,data.len()]});
    }
    let mut bytes = json(&header).unwrap();
    bytes.resize(bytes.len().next_multiple_of(8), b' ');
    let len = (bytes.len() as u64).to_le_bytes();
    let input = tempdir().unwrap();
    let output = tempdir().unwrap();
    fs::write(input.path().join("config.json"), fixture::CONFIG).unwrap();
    fs::write(
        input.path().join("model.safetensors"),
        [len.as_slice(), &bytes, &data].concat(),
    )
    .unwrap();
    convert_q4(input.path(), output.path()).unwrap();
    input.close().unwrap();
    output
}

#[test]
fn the_index_covers_the_whole_model_but_only_decoder_floats_can_be_bound() {
    let config = Qwen4Config::from_json(include_str!(
        "../../../tests/fixtures/qwen4_35b_a3b_config.json"
    ))
    .unwrap();
    let root = tempdir().unwrap();
    let index = root.path().join(INDEX);
    let read = || decoder_entries(root.path(), &config);
    assert!(read().is_err());
    let mut expected = Vec::new();
    let mut all = Vec::new();
    for spec in expected_tensors(&config) {
        if spec.part == ModelPart::Decoder && spec.element == StoredElement::Float {
            expected.push(spec.name.clone());
        }
        let bytes = stored_bytes(std::slice::from_ref(&spec)).unwrap() as usize;
        let mut e = Entry::new(spec, bytes);
        e.source_sha256 = "a".repeat(64);
        e.sha256 = "b".repeat(64);
        all.push(e);
    }
    expected.sort_unstable();
    all.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    let write = |entries: &[Entry]| fs::write(&index, json(&entries).unwrap()).unwrap();
    write(&all);
    let entries = read().unwrap();
    assert_eq!(entries.len(), 971);
    assert_eq!(entries.iter().filter(|e| e.quantized).count(), 506);
    assert!(entries.iter().map(|e| &e.name).eq(&expected));
    write(&all[1..]);
    assert!(read().is_err());
    all.swap(0, 1);
    write(&all);
    assert!(read().is_err());
    all.swap(0, 1);
    let original = all[0].file.clone();
    all[0].file = all[1].file.clone();
    write(&all);
    assert!(read().is_err());
    all[0].file = original;
    all[0].source_sha256 = "F".repeat(64);
    write(&all);
    assert!(read().is_err());
    all[0].source_sha256 = "a".repeat(64);
    all[0].sha256 = "b".repeat(63);
    write(&all);
    assert!(read().is_err());
}

#[test]
fn widening_preserves_every_finite_bf16_pattern() {
    let data: Vec<_> = (0..=u16::MAX)
        .filter(|bits| bits & 0x7f80 != 0x7f80)
        .flat_map(u16::to_le_bytes)
        .collect();
    assert_eq!(data.len(), 2 * 65_280);
    let expected = data
        .chunks_exact(2)
        .map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
    assert!(widened(&data).map(u32::from_ne_bytes).eq(expected));
}

#[test]
fn the_decoder_keeps_the_files_after_the_source_is_gone() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let root = checkpoint();
    let mut reference = fixture::reference();
    let greedy = |values: &[f32]| {
        (1..values.len()).fold(0, |best, i| if values[i] > values[best] { i } else { best })
    };
    for format in [HistoryFormat::F32, HistoryFormat::F16] {
        let mut decoder = {
            let (config, mut weights) = ConvertedWeights::open(&device, root.path()).unwrap();
            let rows = NgramRows::load(
                &reference.config.text,
                &mut reference.weights,
                CpuWeightStore::F32,
            )
            .unwrap();
            Decoder::load(&device, &config.text, &mut weights, rows, format).unwrap()
        };
        let mut sequence = decoder.sequence(reference.steps.len()).unwrap();
        let mut largest = 0.0_f32;
        for (input, expected) in &reference.steps {
            let step = decoder.step(&mut sequence, *input).unwrap();
            assert_eq!(step.choices, expected.choices);
            assert_eq!(step.logits.len(), expected.logits.len());
            assert_eq!(greedy(&step.logits), greedy(&expected.logits));
            for (a, b) in step.logits.iter().zip(&expected.logits) {
                let error = (a - b).abs();
                assert!(error <= 1e-3, "{format:?} {input:?}: {error}");
                largest = largest.max(error);
            }
        }
        assert_eq!(sequence.tokens(), 40);
        println!("converted {format:?} maximum logit difference {largest:e}");
    }
}

#[test]
fn shape_storage_and_offsets_are_checked_before_binding() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let root = checkpoint();
    let (_, mut weights) = ConvertedWeights::open(&device, root.path()).unwrap();
    assert_eq!(weights.q4(HEAD, &[97, 32]).unwrap().1, 36);
    assert_eq!(weights.q4(BANK, &[8, 64, 32]).unwrap().1, 44);
    assert!(weights.q4(HEAD, &[32, 97]).is_err());
    assert!(weights.q4(BANK, &[512, 32]).is_err());
    assert!(weights.q4(BANK, &[8, 32, 64]).is_err());
    assert!(weights.q4(GATE, &[1, 32]).is_err());
    assert!(weights.bf16(HEAD, &[97, 32]).is_err());
    assert!(weights.f32(HEAD, &[97, 32]).is_err());
    assert!(weights.bf16("absent", &[1]).is_err());
    assert!(weights.bf16(GATE, &[32, 1]).is_err());
    let length = weights.bf16(GATE, &[1, 32]).unwrap().length();
    assert!((64..=PAGE as u64).contains(&length));
    assert_eq!(weights.f32(GATE, &[1, 32]).unwrap().length(), 128);
}

#[test]
fn malformed_data_is_rejected_even_with_a_matching_digest() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let root = checkpoint();
    let (_, mut weights) = ConvertedWeights::open(&device, root.path()).unwrap();
    for (name, shape, start) in [(HEAD, [97, 32], 36), (GATE, [1, 32], PAGE)] {
        let i = weights
            .entries
            .iter()
            .position(|entry| entry.name == name)
            .unwrap();
        let path = root.path().join(&weights.entries[i].file);
        let good = fs::read(&path).unwrap();
        let mut changed = good.clone();
        changed[start + 4] ^= 1;
        fs::write(&path, &changed).unwrap();
        let check = |weights: &mut ConvertedWeights<'_>| {
            if name == HEAD {
                weights.q4(name, &shape).unwrap_err().to_string()
            } else {
                weights.f32(name, &shape).unwrap_err().to_string()
            }
        };
        assert!(check(&mut weights).contains("digest mismatch"));
        let mut refuse = |bytes: &[u8]| {
            fs::write(&path, bytes).unwrap();
            weights.entries[i].sha256 = format!("{:x}", Sha256::digest(bytes));
            check(&mut weights)
        };
        let size_error = if name == HEAD {
            "truncated"
        } else {
            "wrong file size"
        };
        assert!(refuse(&good[..good.len() - 1]).contains(size_error));
        changed.copy_from_slice(&good);
        if name == HEAD {
            changed[start + 2..start + 4].copy_from_slice(&0x7c00_u16.to_ne_bytes());
            assert!(refuse(&changed).contains("non-finite bias"));
            changed[start..start + 2].fill(0);
            assert!(refuse(&changed).contains("invalid scale"));
        } else {
            changed[start..start + 2].copy_from_slice(&0x7f80_u16.to_le_bytes());
            assert!(refuse(&changed).contains("non-finite"));
            changed = good;
            changed[PAGE - 1] = 0;
            assert!(refuse(&changed).contains("wrong BF16 layout"));
        }
    }
}
