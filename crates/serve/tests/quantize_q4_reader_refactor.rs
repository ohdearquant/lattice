//! Byte-identity regression gate for the `quantize_q4` binary (issue #23).
//!
//! `quantize_q4` moved off an inline SafeTensors parser onto
//! `QuarotTensorReader`. The `.q4` output format and the Q4 quantization math
//! did not change, so the binary's output for a fixed input must stay
//! byte-for-byte identical to what it produced before that refactor.
//!
//! The golden `.q4` files under `tests/fixtures/quantize_q4_reader_refactor/`
//! were captured by running the pre-refactor binary (inline parser) on the
//! fixture built by `write_sharded_fixture`/`write_single_file_fixture` below.
//! The refactor no longer has that old binary to compare against at test
//! time, so the committed golden bytes are the behavior contract instead of
//! a within-test before/after.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::Command;

const GATE_PROJ_GOLDEN: &[u8] =
    include_bytes!("fixtures/quantize_q4_reader_refactor/gate_proj_golden.q4");
const K_PROJ_GOLDEN: &[u8] =
    include_bytes!("fixtures/quantize_q4_reader_refactor/k_proj_golden.q4");
const CONFIG_JSON: &str = "{\n  \"model_type\": \"fixture\"\n}\n";

/// BF16 bit pattern for an arbitrary finite `f32`: truncate to the top 16
/// bits, matching `QuarotTensorReader`'s BF16 decode (`f32::from_bits((bits
/// as u32) << 16)`).
fn f32_to_bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

/// Deterministic, varied, finite fill values — matches the values used to
/// generate the committed golden fixture.
fn gen_values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + seed * 13) % 200) as i64 - 100) as f32 / 4.0)
        .collect()
}

fn write_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut payload: Vec<u8> = Vec::new();
    for (name, shape, values) in tensors {
        let start = payload.len();
        for &v in values {
            payload.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        let end = payload.len();

        let mut entry = serde_json::Map::new();
        entry.insert("dtype".into(), serde_json::Value::String("BF16".into()));
        entry.insert(
            "shape".into(),
            serde_json::Value::Array(shape.iter().map(|d| serde_json::Value::from(*d)).collect()),
        );
        entry.insert(
            "data_offsets".into(),
            serde_json::Value::Array(vec![
                serde_json::Value::from(start),
                serde_json::Value::from(end),
            ]),
        );
        header.insert((*name).to_string(), serde_json::Value::Object(entry));
    }
    let header_bytes = serde_json::to_string(&serde_json::Value::Object(header))
        .expect("header serializes")
        .into_bytes();
    let mut file = std::fs::File::create(path).expect("create safetensors file");
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .expect("write header length");
    file.write_all(&header_bytes).expect("write header");
    file.write_all(&payload).expect("write payload");
}

/// Writes a SafeTensors file with tensors declared as `F16`, given as raw f16
/// bit patterns rather than values derived from `f32` — the only way to place
/// exact edge-case bit patterns (e.g. subnormals) precisely in the fixture.
fn write_safetensors_f16(path: &Path, tensors: &[(&str, Vec<usize>, Vec<u16>)]) {
    let mut header = serde_json::Map::new();
    let mut payload: Vec<u8> = Vec::new();
    for (name, shape, values) in tensors {
        let start = payload.len();
        for &v in values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();

        let mut entry = serde_json::Map::new();
        entry.insert("dtype".into(), serde_json::Value::String("F16".into()));
        entry.insert(
            "shape".into(),
            serde_json::Value::Array(shape.iter().map(|d| serde_json::Value::from(*d)).collect()),
        );
        entry.insert(
            "data_offsets".into(),
            serde_json::Value::Array(vec![
                serde_json::Value::from(start),
                serde_json::Value::from(end),
            ]),
        );
        header.insert((*name).to_string(), serde_json::Value::Object(entry));
    }
    let header_bytes = serde_json::to_string(&serde_json::Value::Object(header))
        .expect("header serializes")
        .into_bytes();
    let mut file = std::fs::File::create(path).expect("create safetensors file");
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .expect("write header length");
    file.write_all(&header_bytes).expect("write header");
    file.write_all(&payload).expect("write payload");
}

/// Same three tensors used to generate the committed golden: one Q4 tensor
/// spanning two full blocks plus a partial tail, one exactly-one-block Q4
/// tensor, and one kept `.f16` norm tensor.
fn fixture_tensors() -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
    vec![
        (
            "model.layers.0.mlp.gate_proj.weight",
            vec![2, 33],
            gen_values(66, 1),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            vec![1, 32],
            gen_values(32, 2),
        ),
        (
            "model.layers.0.input_layernorm.weight",
            vec![4],
            gen_values(4, 3),
        ),
    ]
}

fn write_sharded_fixture(model_dir: &Path) {
    std::fs::create_dir_all(model_dir).expect("create model dir");
    std::fs::write(model_dir.join("config.json"), CONFIG_JSON).expect("write config");
    let shard_name = "model-00001-of-00001.safetensors";
    write_safetensors(&model_dir.join(shard_name), &fixture_tensors());

    let weight_map: serde_json::Map<String, serde_json::Value> = fixture_tensors()
        .into_iter()
        .map(|(name, _, _)| {
            (
                name.to_string(),
                serde_json::Value::String(shard_name.into()),
            )
        })
        .collect();
    let index = serde_json::json!({
        "metadata": {},
        "weight_map": serde_json::Value::Object(weight_map),
    });
    std::fs::write(
        model_dir.join("model.safetensors.index.json"),
        serde_json::to_string(&index).expect("index serializes"),
    )
    .expect("write index");
}

fn write_single_file_fixture(model_dir: &Path) {
    std::fs::create_dir_all(model_dir).expect("create model dir");
    std::fs::write(model_dir.join("config.json"), CONFIG_JSON).expect("write config");
    write_safetensors(&model_dir.join("model.safetensors"), &fixture_tensors());
}

fn quantize_q4_command(model_dir: &Path, output_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_quantize_q4"));
    cmd.arg("--model-dir")
        .arg(model_dir)
        .arg("--output-dir")
        .arg(output_dir);
    cmd
}

fn run_quantize_q4(model_dir: &Path, output_dir: &Path) {
    let status = quantize_q4_command(model_dir, output_dir)
        .status()
        .expect("spawn quantize_q4");
    assert!(status.success(), "quantize_q4 exited with {status}");
}

fn assert_q4_matches_golden(output_dir: &Path) {
    let gate_proj =
        std::fs::read(output_dir.join("model_layers_0_mlp_gate_proj_weight.q4")).unwrap();
    let k_proj =
        std::fs::read(output_dir.join("model_layers_0_self_attn_k_proj_weight.q4")).unwrap();
    assert_eq!(
        gate_proj, GATE_PROJ_GOLDEN,
        "gate_proj .q4 bytes diverged from the pre-refactor golden"
    );
    assert_eq!(
        k_proj, K_PROJ_GOLDEN,
        "k_proj .q4 bytes diverged from the pre-refactor golden"
    );
}

#[test]
fn sharded_fixture_matches_pre_refactor_q4_golden() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model_dir = dir.path().join("model");
    let output_dir = dir.path().join("out");
    write_sharded_fixture(&model_dir);

    run_quantize_q4(&model_dir, &output_dir);
    assert_q4_matches_golden(&output_dir);

    let index: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(output_dir.join("quantize_index.json")).unwrap(),
    )
    .expect("index parses");
    let entries = index.as_array().expect("index is an array");
    assert_eq!(entries.len(), 3);
    let names: Vec<&str> = entries
        .iter()
        .map(|e| e["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"model.layers.0.mlp.gate_proj.weight"));
    assert!(names.contains(&"model.layers.0.self_attn.k_proj.weight"));
    assert!(names.contains(&"model.layers.0.input_layernorm.weight"));
    let quantized_flags: Vec<bool> = entries
        .iter()
        .map(|e| e["quantized"].as_bool().unwrap())
        .collect();
    assert_eq!(quantized_flags.iter().filter(|&&q| q).count(), 2);
}

#[test]
fn single_file_fixture_matches_same_q4_golden() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model_dir = dir.path().join("model");
    let output_dir = dir.path().join("out");
    write_single_file_fixture(&model_dir);

    run_quantize_q4(&model_dir, &output_dir);
    assert_q4_matches_golden(&output_dir);
}

#[test]
fn output_includes_source_config_json_verbatim() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model_dir = dir.path().join("model");
    let output_dir = dir.path().join("out");
    write_single_file_fixture(&model_dir);

    run_quantize_q4(&model_dir, &output_dir);

    let output_config = std::fs::read_to_string(output_dir.join("config.json"))
        .expect("quantized artifact includes config.json");
    assert_eq!(output_config, CONFIG_JSON);
}

fn snapshot(dir: &Path) -> BTreeMap<OsString, Vec<u8>> {
    fs::read_dir(dir)
        .unwrap()
        .map(|entry| {
            let file = entry.unwrap();
            (file.file_name(), fs::read(file.path()).unwrap())
        })
        .collect()
}

fn assert_dry_run(model: &Path, output: &Path) {
    let run = quantize_q4_command(model, output)
        .arg("--dry-run")
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{log}");
    assert!(log.contains("Tensors processed: 3"), "{log}");
}

fn assert_protected(model: &Path, output: &Path) {
    let dir = if output.is_file() {
        output.parent().unwrap()
    } else {
        output
    };
    let before = snapshot(dir);
    assert_dry_run(model, output);
    assert_eq!(snapshot(dir), before);
    let run = quantize_q4_command(model, output).output().unwrap();
    assert_refusal(run.status, &String::from_utf8_lossy(&run.stderr), output);
    assert_eq!(snapshot(dir), before);
}

fn assert_refusal(status: std::process::ExitStatus, log: &str, path: &Path) {
    assert_eq!(status.code(), Some(1), "{log}");
    assert!(log.contains(path.to_string_lossy().as_ref()), "{log}");
    assert!(log.contains("new or empty directory"), "{log}");
}

#[test]
fn refuses_occupied_outputs_before_writing() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    write_single_file_fixture(&model);
    let occupied = dir.path().join("occupied");
    fs::create_dir(&occupied).unwrap();
    let file = occupied.join(".keep");
    fs::write(&file, b"keep").unwrap();
    let original = snapshot(&model);
    for output in [&occupied, &file, &model, &model.join("../model")] {
        assert_protected(&model, output);
    }
    #[cfg(unix)]
    {
        let alias = dir.path().join("alias");
        std::os::unix::fs::symlink(&model, &alias).unwrap();
        assert_protected(&model, &alias);
    }
    assert_eq!(snapshot(&model), original);
}

#[cfg(unix)]
#[test]
fn refuses_files_created_after_the_directory_check() {
    use std::io::{self, Read};
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;
    use std::time::{Duration, Instant};

    let model = tempfile::tempdir().unwrap();
    write_single_file_fixture(model.path());
    for file in [
        "model_layers_0_mlp_gate_proj_weight.q4",
        "model_layers_0_input_layernorm_weight.f16",
        "quantize_index.json",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        let target = dir.path().join(file);

        // The first diagnostic follows config creation and precedes all tensor writes.
        // Backpressure holds the real CLI there until the other writer has finished.
        let (mut stderr, mut reader) = UnixStream::pair().unwrap();
        stderr.set_nonblocking(true).unwrap();
        let mut padding = io::repeat(b' ').take(8 << 20);
        let full = io::copy(&mut padding, &mut stderr).unwrap_err();
        assert_eq!(full.kind(), io::ErrorKind::WouldBlock);
        stderr.set_nonblocking(false).unwrap();
        let timeout = Duration::from_secs(30);
        reader.set_read_timeout(Some(timeout)).unwrap();
        let mut child = quantize_q4_command(model.path(), dir.path())
            .stderr(OwnedFd::from(stderr))
            .spawn()
            .unwrap();
        let start = Instant::now();
        while !config.is_file() {
            if child.try_wait().unwrap().is_some() || start.elapsed() >= timeout {
                let _ = child.kill();
                let _ = child.wait();
                panic!("converter did not reach config creation for {file}");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let planted = fs::File::create_new(&target).and_then(|mut f| f.write_all(b"other writer"));
        let mut log = String::new();
        let drain = reader.read_to_string(&mut log);
        if drain.is_err() {
            let _ = child.kill();
        }
        let status = child.wait().unwrap();
        drain.unwrap();
        planted.unwrap();
        assert_refusal(status, log.trim_start(), &target);
        assert_eq!(fs::read(&target).unwrap(), b"other writer");
        assert_eq!(fs::read_to_string(config).unwrap(), CONFIG_JSON);
    }
}

#[test]
fn writes_once_to_new_or_empty_directories() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    write_single_file_fixture(&model);
    let original = snapshot(&model);
    let new = dir.path().join("nested/out");
    let empty = dir.path().join("empty");
    fs::create_dir(&empty).unwrap();
    assert_dry_run(&model, &new);
    assert_dry_run(&model, &empty);
    assert!(!dir.path().join("nested").exists());
    assert!(snapshot(&empty).is_empty());
    for output in [&new, &empty] {
        run_quantize_q4(&model, output);
        assert_q4_matches_golden(output);
        assert_eq!(
            fs::read_to_string(output.join("config.json")).unwrap(),
            CONFIG_JSON
        );
        assert!(output.join("quantize_index.json").is_file());
        assert_protected(&model, output);
    }
    assert_eq!(snapshot(&model), original);
}

/// Parses the kept-tensor `.f16` output format `quantize_q4` writes: magic
/// `KHF1` + version `u32` + ndim `u32` + shape dims (`u64` each) + numel
/// (`u64`) + raw little-endian f16 bit patterns — returns the bit patterns.
fn read_kept_f16_output(path: &Path) -> Vec<u16> {
    let bytes = std::fs::read(path).expect("read kept f16 output");
    assert_eq!(&bytes[0..4], b"KHF1", "unexpected magic");
    let ndim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let shape_end = 12 + ndim * 8;
    let numel = u64::from_le_bytes(bytes[shape_end..shape_end + 8].try_into().unwrap()) as usize;
    let data_start = shape_end + 8;
    bytes[data_start..data_start + numel * 2]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

/// A kept (non-quantized) norm-weight tensor whose *source* dtype is F16, and
/// whose values are genuine F16 subnormal bit patterns at both magnitude
/// extremes and both signs. `QuarotTensorReader` widens F16 bytes to `f64`
/// exactly, and narrowing back to `f32` is exact for values this small, so
/// each subnormal arrives at the kept-tensor f16 re-encode as a tiny
/// *normal* f32 — the re-encoder must still place it back in the f16
/// subnormal range instead of flushing it to zero.
#[test]
fn f16_source_subnormals_survive_kept_tensor_round_trip() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model_dir = dir.path().join("model");
    let output_dir = dir.path().join("out");
    std::fs::create_dir_all(&model_dir).expect("create model dir");
    std::fs::write(model_dir.join("config.json"), CONFIG_JSON).expect("write config");

    let values: Vec<u16> = vec![
        0x0001, // smallest positive subnormal
        0x03ff, // largest positive subnormal
        0x8001, // smallest negative subnormal
        0x83ff, // largest negative subnormal
    ];
    write_safetensors_f16(
        &model_dir.join("model.safetensors"),
        &[(
            "model.layers.0.input_layernorm.weight",
            vec![values.len()],
            values.clone(),
        )],
    );

    run_quantize_q4(&model_dir, &output_dir);

    let out_path = output_dir.join("model_layers_0_input_layernorm_weight.f16");
    let round_tripped = read_kept_f16_output(&out_path);
    assert_eq!(
        round_tripped, values,
        "F16 subnormal bit patterns did not survive the kept-tensor round trip"
    );
}
