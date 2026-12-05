use super::*;
use crate::quarot::rmsnorm_fusion::qwen35_per_layer_fusion_plan;
use lattice_arch::qwen35_config::Qwen35Config;

fn ramp(len: usize, start: f32) -> Vec<f32> {
    (0..len).map(|i| start + 0.125 * i as f32).collect()
}

#[test]
fn for_module_names_the_norm_the_fusion_plan_fuses_into_each_projection() {
    let cfg = Qwen35Config::qwen35_0_8b();
    assert!(
        (0..cfg.num_hidden_layers).any(|i| cfg.is_full_attention(i))
            && (0..cfg.num_hidden_layers).any(|i| !cfg.is_full_attention(i)),
        "the config must carry both layer types"
    );
    let plan = qwen35_per_layer_fusion_plan(&cfg).unwrap();
    let mut checked = 0usize;
    for target in &plan {
        let norm = target
            .norm_tensor
            .rsplit('.')
            .nth(1)
            .expect("norm tensor name ends with <norm>.weight");
        for weight in &target.downstream_weights {
            let module = weight
                .rsplit('.')
                .nth(1)
                .expect("weight name ends with <module>.weight");
            let kind = PrefusionNormKind::for_module(module)
                .unwrap_or_else(|| panic!("{module} is fused but has no pre-fusion norm"));
            assert_eq!(
                kind.as_str(),
                norm,
                "{weight} is fed by {}",
                target.norm_tensor
            );
            checked += 1;
        }
    }
    assert!(checked > 0);
    for module in ["o_proj", "out_proj", "down_proj", "lm_head", "conv1d"] {
        assert_eq!(PrefusionNormKind::for_module(module), None, "{module}");
    }
}

#[test]
fn new_accepts_matching_weights_and_returns_them_by_layer_and_norm() {
    let norms = PrefusionNorms::new(
        4,
        vec![ramp(4, 0.0), ramp(4, 1.0)],
        vec![ramp(4, 2.0), ramp(4, 3.0)],
    )
    .unwrap();
    assert_eq!(norms.hidden_dim(), 4);
    assert_eq!(norms.num_layers(), 2);
    assert_eq!(
        norms.weight(1, PrefusionNormKind::InputLayernorm).unwrap(),
        ramp(4, 1.0).as_slice()
    );
    assert_eq!(
        norms
            .weight(0, PrefusionNormKind::PostAttentionLayernorm)
            .unwrap(),
        ramp(4, 2.0).as_slice()
    );
    assert_eq!(norms.weight(2, PrefusionNormKind::InputLayernorm), None);
    norms.validate_for_model(2, 4).unwrap();
    assert!(norms.validate_for_model(3, 4).is_err());
    assert!(norms.validate_for_model(2, 8).is_err());
}

#[test]
fn new_refuses_mismatched_layer_counts_wrong_lengths_and_non_finite_values() {
    let err = PrefusionNorms::new(4, vec![ramp(4, 0.0)], vec![]).unwrap_err();
    assert!(err.to_string().contains("each layer needs both"), "{err}");

    let err = PrefusionNorms::new(4, vec![ramp(5, 0.0)], vec![ramp(4, 0.0)]).unwrap_err();
    assert!(err.to_string().contains("has length 5"), "{err}");

    let mut bad = ramp(4, 0.0);
    bad[2] = f32::NAN;
    let err = PrefusionNorms::new(4, vec![ramp(4, 0.0)], vec![bad]).unwrap_err();
    assert!(err.to_string().contains("non-finite"), "{err}");

    let err = PrefusionNorms::new(0, vec![], vec![]).unwrap_err();
    assert!(err.to_string().contains("nonzero"), "{err}");
}

#[test]
fn scale_a_columns_multiplies_each_column_by_one_plus_gamma() {
    let mut a = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    scale_a_columns(&mut a, 2, 3, &[0.5, -1.0, 0.0]).unwrap();
    assert_eq!(a, vec![1.5, 0.0, 3.0, 6.0, 0.0, 6.0]);
    assert!(scale_a_columns(&mut a, 2, 3, &[0.0, 0.0]).is_err());
    assert!(scale_a_columns(&mut a, 3, 3, &[0.0, 0.0, 0.0]).is_err());
}

#[test]
fn f32_vector_file_round_trips_and_refuses_other_lengths_and_magic() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("v.f32");
    let data = vec![0.0_f32, -1.5, 3.25, f32::MIN_POSITIVE];
    let written = write_f32_vector_file(&path, &data).unwrap();
    assert_eq!(written, f32_vector_file_byte_count(data.len()));
    assert_eq!(fs::metadata(&path).unwrap().len(), written);
    assert_eq!(read_f32_vector_file(&path, 4).unwrap(), data);

    let err = read_f32_vector_file(&path, 5).unwrap_err();
    assert!(err.contains("expected one dimension of 5"), "{err}");

    let mut bytes = fs::read(&path).unwrap();
    bytes.push(0);
    fs::write(&path, &bytes).unwrap();
    let err = read_f32_vector_file(&path, 4).unwrap_err();
    assert!(err.contains("bytes, expected"), "{err}");

    bytes.pop();
    bytes[0] = b'X';
    fs::write(&path, &bytes).unwrap();
    let err = read_f32_vector_file(&path, 4).unwrap_err();
    assert!(err.contains("KF32 magic"), "{err}");
}

fn record_value(hidden_dim: usize) -> serde_json::Value {
    let norms = PrefusionNorms::new(
        hidden_dim,
        vec![ramp(hidden_dim, 0.0), ramp(hidden_dim, 1.0)],
        vec![ramp(hidden_dim, 2.0), ramp(hidden_dim, 3.0)],
    )
    .unwrap();
    serde_json::to_value(PrefusionNormsRecord::for_norms(&norms)).unwrap()
}

#[test]
fn record_round_trips_and_maps_every_layer_to_its_tensor_names() {
    let value = record_value(4);
    let record = PrefusionNormsRecord::from_manifest_value(&value).unwrap();
    let names = record.tensor_names_by_layer(2, 4).unwrap();
    assert_eq!(
        names,
        vec![
            [
                "quarot.prefusion.layers.0.input_layernorm.weight",
                "quarot.prefusion.layers.0.post_attention_layernorm.weight"
            ],
            [
                "quarot.prefusion.layers.1.input_layernorm.weight",
                "quarot.prefusion.layers.1.post_attention_layernorm.weight"
            ],
        ]
    );
    assert_eq!(serde_json::to_value(&record).unwrap(), value);
}

#[test]
fn record_refuses_an_unknown_version_before_its_schema() {
    let mut value = record_value(4);
    value["version"] = serde_json::Value::from(2);
    value["field_from_a_later_version"] = serde_json::Value::from(true);
    let err = PrefusionNormsRecord::from_manifest_value(&value).unwrap_err();
    assert!(err.contains("unknown version 2"), "{err}");

    value.as_object_mut().unwrap().remove("version");
    let err = PrefusionNormsRecord::from_manifest_value(&value).unwrap_err();
    assert!(err.contains("no integer version"), "{err}");
}

#[test]
fn record_refuses_an_unknown_norm_name() {
    let mut value = record_value(4);
    value["entries"][0]["norm"] = serde_json::Value::from("final_norm");
    let err = PrefusionNormsRecord::from_manifest_value(&value).unwrap_err();
    assert!(err.contains("malformed prefusion_norms record"), "{err}");
}

#[test]
fn record_refuses_missing_duplicate_and_out_of_range_entries() {
    let record = PrefusionNormsRecord::from_manifest_value(&record_value(4)).unwrap();

    let err = record.tensor_names_by_layer(3, 4).unwrap_err();
    assert!(
        err.contains("no entry for layer 2 input_layernorm"),
        "{err}"
    );

    let err = record.tensor_names_by_layer(1, 4).unwrap_err();
    assert!(err.contains("past the model's 1 layers"), "{err}");

    let err = record.tensor_names_by_layer(2, 8).unwrap_err();
    assert!(err.contains("hidden_dim 4 disagrees"), "{err}");

    let mut duplicated = record.clone();
    let first = duplicated.entries[0].clone();
    duplicated.entries.push(first);
    let err = duplicated.tensor_names_by_layer(2, 4).unwrap_err();
    assert!(
        err.contains("duplicate entry for layer 0 input_layernorm"),
        "{err}"
    );
}
