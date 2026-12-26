//! Convert synthetic BF16 and I64 shards and exercise the CPU decoder on the files.
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
use lattice_inference_core::InferenceError;
use lattice_model_qwen4::convert::{ConversionReport, convert_q4};
use lattice_model_qwen4::cpu::{Decoder, StepInput};
use lattice_model_qwen4::{ModelPart, Qwen4Config, StoredElement, TensorSpec, expected_tensors};
use lattice_weights::q4_weights::{
    dequantize_q4_to_f32, load_q4_file_checked, q4_block_bytes, quantize_bf16_to_q4, save_q4_file,
};
use lattice_weights::{SafetensorsFile, TensorSource};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::tempdir;

const INDEX: &str = "quantize_index.json";
const SOURCE: &str = "model.safetensors";
const MAP: &str = "model.safetensors.index.json";

fn fixture(root: &Path) -> Vec<TensorSpec> {
    let mut config: Value =
        serde_json::from_str(include_str!("fixtures/small_decoder/config.json")).unwrap();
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

fn shard(specs: &[TensorSpec]) -> Vec<u8> {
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

#[derive(Default)]
struct Matrices(BTreeMap<String, (Vec<f32>, Vec<usize>)>);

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

#[test]
fn direct_and_streamed_weights_give_identical_files_routes_and_logit_bits() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let out = root.join("out");
    let mut specs = fixture(root);
    specs.sort_by(|a, b| a.name.cmp(&b.name));
    fs::write(root.join(SOURCE), shard(&specs)).unwrap();
    let source = SafetensorsFile::open(&root.join(SOURCE)).unwrap();
    let result = convert_q4(root, &out).unwrap();
    assert_eq!(
        result,
        ConversionReport {
            written: specs.len(),
            reused: 0
        }
    );
    let entries: Vec<Value> = serde_json::from_slice(&fs::read(out.join(INDEX)).unwrap()).unwrap();
    assert_eq!(entries.len(), specs.len());
    let mut direct = Matrices::default();
    let mut disk = Matrices::default();
    let mut integers = 0;
    for (spec, entry) in specs.iter().zip(entries) {
        let name = &spec.name;
        let path = out.join(entry["file"].as_str().unwrap());
        let raw = source
            .raw_payload(name, source.tensor_dtype(name).unwrap())
            .unwrap();
        let bytes = fs::read(&path).unwrap();
        assert_eq!(entry["name"], name.as_str());
        assert_eq!(entry["shape"], json!(spec.shape));
        assert_eq!(entry["numel"], spec.shape.iter().product::<usize>());
        assert_eq!(entry["source_sha256"], format!("{:x}", Sha256::digest(raw)));
        assert_eq!(entry["sha256"], format!("{:x}", Sha256::digest(&bytes)));
        let pack = spec.part == ModelPart::Decoder
            && !matches!(
                name.rsplit('.').nth(1),
                Some(
                    "gate"
                        | "in_proj_a"
                        | "in_proj_b"
                        | "block_inject_weight"
                        | "shared_expert_gate"
                )
            )
            && (spec.shape.len() == 2 || name.contains(".experts."))
            && spec.shape.last().unwrap().is_multiple_of(32);
        assert_eq!(entry["quantized"], pack, "{name}");
        let (expected, actual) = if pack {
            assert_eq!(entry["dtype"], "Q4");
            let bits: Vec<_> = raw
                .chunks_exact(2)
                .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                .collect();
            if let &[experts, rows, width] = spec.shape.as_slice() {
                let stride = rows * width / 32 * 20;
                assert_eq!(bytes.len(), 44 + experts * stride);
                for id in 0..experts {
                    let start = id * rows * width;
                    let expert =
                        quantize_bf16_to_q4(&bits[start..start + rows * width], &[rows, width])
                            .unwrap();
                    assert_eq!(
                        &bytes[44 + id * stride..44 + (id + 1) * stride],
                        q4_block_bytes(&expert.blocks),
                        "{name} expert {id}"
                    );
                }
            }
            let reference = quantize_bf16_to_q4(&bits, &spec.shape).unwrap();
            let check = root.join("direct.q4");
            save_q4_file(&check, &reference).unwrap();
            assert_eq!(fs::read(check).unwrap(), bytes, "{name}");
            let loaded = load_q4_file_checked(&path, &spec.shape).unwrap();
            (
                dequantize_q4_to_f32(&reference),
                dequantize_q4_to_f32(&loaded),
            )
        } else {
            let copied = SafetensorsFile::open(&path).unwrap();
            let dtype = source.tensor_dtype(name).unwrap();
            assert_eq!(entry["dtype"], dtype);
            assert_eq!(copied.tensor_shape(name), Some(spec.shape.as_slice()));
            assert_eq!(copied.tensor_file_range(name).unwrap().start, 16384);
            assert_eq!(copied.raw_payload(name, dtype).unwrap(), raw);
            if spec.element == StoredElement::Int64 {
                integers += 1;
                continue;
            }
            (
                source.get_f32_tensor(name).unwrap().0.to_vec(),
                copied.get_f32_tensor(name).unwrap().0.to_vec(),
            )
        };
        direct
            .0
            .insert(name.clone(), (expected, spec.shape.clone()));
        disk.0.insert(name.clone(), (actual, spec.shape.clone()));
    }
    assert_eq!(integers, 3);
    let config = Qwen4Config::from_dir(&out).unwrap();
    let mut a = Decoder::load(&config.text, &mut direct, CpuWeightStore::F32).unwrap();
    let mut b = Decoder::load(&config.text, &mut disk, CpuWeightStore::F32).unwrap();
    for position in 0..19 {
        let step = StepInput::text((position * 7 % 97) as u32, position);
        let x = a.step(step).unwrap();
        let y = b.step(step).unwrap();
        assert_eq!(x.choices, y.choices);
        assert_eq!(x.logits.len(), 97);
        assert!(x.logits.iter().all(|v| v.is_finite()));
        assert!(
            x.logits
                .into_iter()
                .map(f32::to_bits)
                .eq(y.logits.into_iter().map(f32::to_bits))
        );
    }
}

#[test]
fn an_interruption_rechecks_source_and_output_before_resuming() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let specs = fixture(root);
    let out = root.join("out");
    let index: BTreeMap<_, _> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| {
            (
                &s.name,
                if i == 0 {
                    "a.safetensors"
                } else {
                    "b.safetensors"
                },
            )
        })
        .collect();
    fs::write(root.join(MAP), json!({"weight_map":index}).to_string()).unwrap();
    let first = root.join("a.safetensors");
    let second = root.join("b.safetensors");
    let mut source = shard(&specs[..1]);
    fs::write(&first, &source).unwrap();
    assert!(convert_q4(root, &out).is_err());
    assert!(!out.join(INDEX).exists());
    let target = out.join("lm_head_weight.q4");
    let mut bytes = fs::read(&target).unwrap();
    fs::write(&second, shard(&specs)).unwrap();
    let e = convert_q4(root, &out).unwrap_err().to_string();
    assert!(e.contains("lm_head.weight"), "{e}");
    fs::write(&second, shard(&specs[1..])).unwrap();
    let last = source.len() - 2;
    source[last] ^= 1;
    fs::write(&first, &source).unwrap();
    assert!(
        convert_q4(root, &out)
            .unwrap_err()
            .to_string()
            .contains("lm_head.weight")
    );
    source[last] ^= 1;
    fs::write(first, source).unwrap();
    bytes[44] ^= 1;
    fs::write(&target, &bytes).unwrap();
    assert!(
        convert_q4(root, &out)
            .unwrap_err()
            .to_string()
            .contains("lm_head.weight")
    );
    assert!(!out.join(INDEX).exists());
    bytes[44] ^= 1;
    fs::write(&target, &bytes).unwrap();
    fs::write(out.join(".qwen4/tensor.part"), b"interrupted").unwrap();
    assert_eq!(
        convert_q4(root, &out).unwrap(),
        ConversionReport {
            written: specs.len() - 1,
            reused: 1
        }
    );
    assert_eq!(
        convert_q4(root, &out).unwrap(),
        ConversionReport {
            written: 0,
            reused: specs.len()
        }
    );
    let cli = Command::new(env!("CARGO_BIN_EXE_quantize_qwen4"))
        .arg(root)
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        cli.status.success(),
        "{}",
        String::from_utf8_lossy(&cli.stderr)
    );
    assert!(
        String::from_utf8_lossy(&cli.stdout)
            .contains(&format!("0 tensors written, {} verified", specs.len()))
    );
    fs::write(out.join(INDEX), "[]").unwrap();
    assert!(convert_q4(root, &out).is_err());
    assert_eq!(fs::read(out.join(INDEX)).unwrap(), b"[]");
}

#[test]
fn refuses_unclaimed_absent_misshaped_and_mistyped_tensors_by_name() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let out = root.join("out");
    let specs = fixture(root);
    let refuse = |items: &[TensorSpec], name: &str| {
        fs::write(root.join(SOURCE), shard(items)).unwrap();
        let message = convert_q4(root, &out).unwrap_err().to_string();
        assert!(message.contains(name), "{message}");
        assert!(!out.join(INDEX).exists());
    };
    let mut changed = specs.clone();
    changed[0].shape.reverse();
    refuse(&changed, "lm_head.weight");
    changed[0] = specs[0].clone();
    changed[0].element = StoredElement::Int64;
    refuse(&changed, "lm_head.weight");
    refuse(&specs[1..], "lm_head.weight");
    let mut extra = specs[0].clone();
    extra.name = "unknown.weight".to_owned();
    let mut changed = specs;
    changed.push(extra);
    refuse(&changed, "unknown.weight");
}

#[test]
fn refuses_nonfinite_weights_even_in_unquantized_rows() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let mut specs = fixture(root);
    for part in [ModelPart::Decoder, ModelPart::NgramTable] {
        let first = specs.iter().position(|s| s.part == part).unwrap();
        specs.swap(0, first);
        let mut bytes = shard(&specs);
        let name = &specs[0].name;
        let offset = SafetensorsFile::from_bytes(bytes.clone())
            .unwrap()
            .tensor_file_range(name)
            .unwrap()
            .start;
        bytes[offset..offset + 2].copy_from_slice(&0x7fc1u16.to_le_bytes());
        fs::write(root.join(SOURCE), bytes).unwrap();
        let out = root.join("out");
        let message = convert_q4(root, &out).unwrap_err().to_string();
        assert!(message.contains(name), "{message}");
        assert!(!out.join(INDEX).exists());
    }
}

#[test]
fn refuses_foreign_directories_and_does_not_modify_input() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let specs = fixture(root);
    let bytes = shard(&specs);
    fs::write(root.join(SOURCE), &bytes).unwrap();
    assert!(convert_q4(root, root).is_err());
    let out = root.join("out");
    let private = out.join(".qwen4");
    fs::create_dir_all(&private).unwrap();
    let old = private.join("tensor.part");
    fs::write(&old, b"unrelated data").unwrap();
    assert!(convert_q4(root, &out).is_err());
    assert_eq!(fs::read(old).unwrap(), b"unrelated data");
    assert_eq!(fs::read(root.join(SOURCE)).unwrap(), bytes);
    assert!(!out.join(INDEX).exists());
}

#[test]
fn cli_distinguishes_help_usage_and_bad_input() {
    let bin = env!("CARGO_BIN_EXE_quantize_qwen4");
    assert!(
        Command::new(bin)
            .arg("--help")
            .output()
            .unwrap()
            .status
            .success()
    );
    assert_eq!(Command::new(bin).output().unwrap().status.code(), Some(2));
    let dir = tempdir().unwrap();
    let output = Command::new(bin)
        .arg(dir.path())
        .arg(dir.path())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
}
