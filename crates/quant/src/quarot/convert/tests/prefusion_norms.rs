//! The `prefusion_norms` manifest field (ADR-045 Amendment 1): what the converter
//! writes, and every malformed record the reader refuses.

use super::*;

const SEED: u64 = 0x9E37_79B9;

fn convert_tiny(root: &Path) -> (Qwen35Config, PathBuf, PathBuf) {
    let input = root.join("input");
    let output = root.join("output");
    let cfg = tiny_cfg(false);
    write_input_dir(&cfg, &input, 7);
    convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            rotation_seed: SEED,
            tolerance: 1e-5,
            num_probe_tokens: 2,
            dry_run: false,
        },
    )
    .unwrap();
    (cfg, input, output)
}

fn read_index(output: &Path) -> Value {
    serde_json::from_slice(&fs::read(output.join("quantize_index.json")).unwrap()).unwrap()
}

fn write_index(output: &Path, index: &Value) {
    fs::write(
        output.join("quantize_index.json"),
        serde_json::to_vec_pretty(index).unwrap(),
    )
    .unwrap();
}

fn read_norms(cfg: &Qwen35Config, output: &Path) -> Result<Option<PrefusionNorms>, String> {
    read_prefusion_norms_from_index(output, cfg.num_hidden_layers, cfg.hidden_size)
}

fn assert_refused(cfg: &Qwen35Config, output: &Path, needle: &str) {
    let err = read_norms(cfg, output).expect_err("a malformed prefusion_norms record must refuse");
    assert!(err.contains(needle), "expected {needle:?} in: {err}");
}

fn entries_mut(index: &mut Value) -> &mut Vec<Value> {
    index["prefusion_norms"]["entries"].as_array_mut().unwrap()
}

fn tensor_file(output: &Path, layer: usize, kind: PrefusionNormKind) -> PathBuf {
    output.join(kind.file_name(layer))
}

#[test]
fn converter_records_every_fused_norm_and_the_reader_returns_the_source_weights() {
    let tmp = tempfile::tempdir().unwrap();
    let (cfg, input, output) = convert_tiny(tmp.path());

    let index = read_index(&output);
    let record = &index["prefusion_norms"];
    assert_eq!(record["version"], 1);
    assert_eq!(record["scale"], "one_plus_weight");
    assert_eq!(record["dtype"], "f32");
    assert_eq!(record["hidden_dim"], cfg.hidden_size);
    let entries = record["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 2 * cfg.num_hidden_layers);
    let tensors = index["tensors"].as_array().unwrap();
    for entry in entries {
        let name = entry["tensor"].as_str().unwrap();
        let listed: Vec<&Value> = tensors.iter().filter(|t| t["name"] == name).collect();
        assert_eq!(listed.len(), 1, "{name} must be listed once in tensors");
        assert_eq!(listed[0]["quantized"], false);
        assert_eq!(listed[0]["shape"], serde_json::json!([cfg.hidden_size]));
    }

    let norms = read_norms(&cfg, &output)
        .unwrap()
        .expect("a converted artifact carries prefusion_norms");
    assert_eq!(norms.num_layers(), cfg.num_hidden_layers);
    let reader = QuarotTensorReader::open(&input).unwrap();
    for layer in 0..cfg.num_hidden_layers {
        for kind in PrefusionNormKind::ALL {
            let name = format!(
                "model.language_model.layers.{layer}.{}.weight",
                kind.as_str()
            );
            let (source, shape) = reader.read_tensor_f64(&name).unwrap();
            assert_eq!(shape, vec![cfg.hidden_size]);
            let expected: Vec<f32> = source.iter().map(|&v| v as f32).collect();
            assert!(
                expected.iter().any(|&v| v != 0.0),
                "fixture norm {name} must be nonzero for this comparison to mean anything"
            );
            assert_eq!(
                norms.weight(layer, kind).unwrap(),
                expected.as_slice(),
                "layer {layer} {}",
                kind.as_str()
            );
        }
    }
}

#[test]
fn artifact_without_the_field_reads_as_none() {
    let tmp = tempfile::tempdir().unwrap();
    let (cfg, _, output) = convert_tiny(tmp.path());
    let mut index = read_index(&output);
    index.as_object_mut().unwrap().remove("prefusion_norms");
    write_index(&output, &index);
    assert_eq!(read_norms(&cfg, &output).unwrap(), None);
}

#[test]
fn recording_a_ppl_gate_result_keeps_the_field() {
    let tmp = tempfile::tempdir().unwrap();
    let (cfg, _, output) = convert_tiny(tmp.path());
    let before = read_index(&output)["prefusion_norms"].clone();
    assert!(before.is_object());
    record_ppl_gate_result(&output, 10.0, 10.1, 0.5).unwrap();
    assert_eq!(read_index(&output)["prefusion_norms"], before);
    assert!(read_norms(&cfg, &output).unwrap().is_some());
}

#[test]
fn reader_refuses_an_unknown_version() {
    let tmp = tempfile::tempdir().unwrap();
    let (cfg, _, output) = convert_tiny(tmp.path());
    let mut index = read_index(&output);
    index["prefusion_norms"]["version"] = Value::from(2);
    write_index(&output, &index);
    assert_refused(&cfg, &output, "unknown version 2");
}

#[test]
fn reader_refuses_a_hidden_dim_that_disagrees_with_the_model() {
    let tmp = tempfile::tempdir().unwrap();
    let (cfg, _, output) = convert_tiny(tmp.path());
    let err = read_prefusion_norms_from_index(&output, cfg.num_hidden_layers, cfg.hidden_size * 2)
        .expect_err("a model of another hidden size must refuse the record");
    assert!(err.contains("hidden_dim"), "{err}");

    let mut index = read_index(&output);
    index["prefusion_norms"]["hidden_dim"] = Value::from(cfg.hidden_size * 2);
    write_index(&output, &index);
    assert_refused(&cfg, &output, "disagrees with the model's hidden_size");
}

#[test]
fn reader_refuses_a_missing_entry() {
    let tmp = tempfile::tempdir().unwrap();
    let (cfg, _, output) = convert_tiny(tmp.path());
    let mut index = read_index(&output);
    let entries = entries_mut(&mut index);
    let removed = entries.pop().unwrap();
    write_index(&output, &index);
    let layer = removed["layer"].as_u64().unwrap();
    let norm = removed["norm"].as_str().unwrap();
    assert_refused(&cfg, &output, &format!("no entry for layer {layer} {norm}"));
}

#[test]
fn reader_refuses_a_duplicated_entry() {
    let tmp = tempfile::tempdir().unwrap();
    let (cfg, _, output) = convert_tiny(tmp.path());
    let mut index = read_index(&output);
    let entries = entries_mut(&mut index);
    let first = entries[0].clone();
    entries.push(first);
    write_index(&output, &index);
    assert_refused(&cfg, &output, "duplicate entry for layer 0 input_layernorm");
}

#[test]
fn reader_refuses_an_entry_past_the_last_layer() {
    let tmp = tempfile::tempdir().unwrap();
    let (cfg, _, output) = convert_tiny(tmp.path());
    let mut index = read_index(&output);
    entries_mut(&mut index)[0]["layer"] = Value::from(cfg.num_hidden_layers);
    write_index(&output, &index);
    assert_refused(&cfg, &output, "past the model's");
}

#[test]
fn reader_refuses_a_tensor_of_the_wrong_length() {
    let tmp = tempfile::tempdir().unwrap();
    let (cfg, _, output) = convert_tiny(tmp.path());
    let path = tensor_file(&output, 0, PrefusionNormKind::InputLayernorm);
    let original = fs::read(&path).unwrap();
    fs::remove_file(&path).unwrap();
    write_f32_vector_file(&path, &vec![0.25_f32; cfg.hidden_size + 1]).unwrap();
    assert_refused(&cfg, &output, "expected one dimension");

    fs::write(&path, &original).unwrap();
    assert!(read_norms(&cfg, &output).unwrap().is_some());
    let mut index = read_index(&output);
    let name = PrefusionNormKind::InputLayernorm.tensor_name(0);
    for tensor in index["tensors"].as_array_mut().unwrap() {
        if tensor["name"] == name.as_str() {
            tensor["shape"] = serde_json::json!([cfg.hidden_size + 1]);
        }
    }
    write_index(&output, &index);
    assert_refused(&cfg, &output, "expected an unquantized");
}

#[test]
fn reader_refuses_a_non_finite_value() {
    let tmp = tempfile::tempdir().unwrap();
    let (cfg, _, output) = convert_tiny(tmp.path());
    let path = tensor_file(&output, 1, PrefusionNormKind::PostAttentionLayernorm);
    let mut values = vec![0.5_f32; cfg.hidden_size];
    values[3] = f32::NAN;
    fs::remove_file(&path).unwrap();
    write_f32_vector_file(&path, &values).unwrap();
    assert_refused(&cfg, &output, "non-finite");

    values[3] = f32::INFINITY;
    fs::remove_file(&path).unwrap();
    write_f32_vector_file(&path, &values).unwrap();
    assert_refused(&cfg, &output, "non-finite");
}

#[test]
fn reader_refuses_another_scale_or_dtype() {
    let tmp = tempfile::tempdir().unwrap();
    let (cfg, _, output) = convert_tiny(tmp.path());
    let original = read_index(&output);

    let mut index = original.clone();
    index["prefusion_norms"]["scale"] = Value::from("weight");
    write_index(&output, &index);
    assert_refused(&cfg, &output, "scale");

    let mut index = original;
    index["prefusion_norms"]["dtype"] = Value::from("f16");
    write_index(&output, &index);
    assert_refused(&cfg, &output, "dtype");
}
