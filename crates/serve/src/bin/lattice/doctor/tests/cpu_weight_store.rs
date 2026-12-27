use super::*;
use lattice_model_qwen35::model::qwen35::CpuWeightStore::{Bf16, F32};

fn report(dir: &Path, store: Option<CpuWeightStore>) -> DoctorReport {
    build_report_in_store(dir, None, None, Some(1u64 << 40), store).unwrap()
}

/// Every required tensor stored as BF16, except one matrix stored as F16.
fn bf16_fixture(cfg: &Qwen35Config) -> Vec<(String, String, u64, u64)> {
    let mut tensors = required_tensor_fixture(cfg);
    for tensor in &mut tensors {
        tensor.1 = "BF16".to_string();
    }
    let f16_matrix = tensors
        .iter()
        .position(|(name, ..)| bf16_store_holds_as_bits(name))
        .expect("the fixture holds matrices");
    tensors[f16_matrix].1 = "F16".to_string();
    tensors
}

fn write_fixture(dir: &Path, tensors: &[(String, String, u64, u64)]) {
    let refs: Vec<(&str, &str, u64, u64)> = tensors
        .iter()
        .map(|(n, d, s, e)| (n.as_str(), d.as_str(), *s, *e))
        .collect();
    write_fake_safetensors(&dir.join("model.safetensors"), &refs);
}

#[test]
fn bf16_store_counts_bf16_matrices_at_their_on_disk_size() {
    let dir = tempdir("st-bf16-store");
    let cfg = Qwen35Config::qwen35_0_8b();
    let tensors = bf16_fixture(&cfg);
    write_fixture(&dir, &tensors);
    let total = tensors.len() as u64;
    let held_as_bits = tensors
        .iter()
        .filter(|(name, dtype, ..)| dtype == "BF16" && bf16_store_holds_as_bits(name))
        .count() as u64;
    assert!(held_as_bits > 0 && held_as_bits < total - 1);

    // Every tensor is 64 bytes on disk and every dtype here is two bytes wide: the f32
    // store doubles all of them, the bf16 store doubles all but the BF16 matrices.
    let f32_store = inspect_safetensors_dir_in_store(&dir, &cfg, CpuWeightStore::F32).unwrap();
    assert_eq!(f32_store.total_bytes, total * 128);
    let bf16_store = inspect_safetensors_dir_in_store(&dir, &cfg, CpuWeightStore::Bf16).unwrap();
    assert_eq!(
        bf16_store.total_bytes,
        (total - held_as_bits) * 128 + held_as_bits * 64
    );
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn bf16_store_report_names_the_store_and_lowers_the_weight_estimate() {
    let dir = tempdir("report-bf16-store");
    let cfg = Qwen35Config::qwen35_0_8b();
    write_fixture(&dir, &bf16_fixture(&cfg));
    write_config_json(&dir, &cfg);
    fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
    let f32_store = report(&dir, Some(F32));
    let bf16_store = report(&dir, Some(Bf16));
    assert!(f32_store.is_ready(), "{:?}", f32_store.blocking_reasons);
    assert!(bf16_store.is_ready(), "{:?}", bf16_store.blocking_reasons);
    assert!(bf16_store.weight_bytes < f32_store.weight_bytes);
    assert_eq!(f32_store.kv_bytes_per_token, 24_576);
    assert_eq!(bf16_store.kv_bytes_per_token, 24_576);
    assert!(bf16_store.max_context_len >= f32_store.max_context_len);
    assert_eq!(bf16_store.cpu_weight_store, CpuWeightStore::Bf16);
    let line = "CPU weight store: bf16";
    assert!(bf16_store.to_string().contains(line));
    assert!(!f32_store.to_string().contains(line));
    assert_eq!(report(&dir, None).weight_bytes, f32_store.weight_bytes);
    assert_eq!(
        resolve_cpu_weight_store(&dir, None, None).unwrap(),
        (F32, "default")
    );

    fs::write(dir.join("decider_config.json"), b"{}").unwrap();
    for (flag, expected, origin) in [
        (None, &bf16_store, "default for a decider checkpoint"),
        (Some(F32), &f32_store, "from --cpu-weight-store"),
        (Some(Bf16), &bf16_store, "from --cpu-weight-store"),
    ] {
        let actual = report(&dir, flag);
        assert_eq!(actual.cpu_weight_store, expected.cpu_weight_store);
        assert_eq!(actual.weight_bytes, expected.weight_bytes);
        assert_eq!(actual.max_context_len, expected.max_context_len);
        assert_eq!(
            actual.to_string().contains(line),
            actual.cpu_weight_store == Bf16
        );
        assert_eq!(
            resolve_cpu_weight_store(&dir, flag, None).unwrap(),
            (actual.cpu_weight_store, origin)
        );
    }
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn only_an_omitted_decider_store_needs_an_early_config_read() {
    let dir = tempdir("store-without-config");
    assert_eq!(resolve_cpu_weight_store(&dir, None, None).unwrap().0, F32);
    fs::write(dir.join("decider_config.json"), b"{}").unwrap();
    assert!(resolve_cpu_weight_store(&dir, None, None).is_err());
    for explicit in [F32, Bf16] {
        let (store, _) = resolve_cpu_weight_store(&dir, Some(explicit), None).unwrap();
        assert_eq!(store, explicit);
    }
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn decider_default_is_independent_of_matrix_dtype() {
    let dir = tempdir("report-decider-f32-matrices");
    write_complete_safetensors_fixture(&dir, &Qwen35Config::qwen35_0_8b());
    fs::write(dir.join("decider_config.json"), b"{}").unwrap();
    let default = report(&dir, None);
    assert_eq!(default.cpu_weight_store, Bf16);
    assert_eq!(default.weight_bytes, report(&dir, Some(F32)).weight_bytes);
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn q4_ignores_the_decider_marker_and_store_override() {
    let dir = tempdir("report-q4-store");
    write_expanded_q4_fixture(&dir, &Qwen35Config::qwen35_0_8b());
    fs::write(dir.join("decider_config.json"), b"{}").unwrap();
    for store in [None, Some(Bf16)] {
        let q4 = report(&dir, store);
        assert_eq!(q4.placement, Placement::Metal);
        assert_eq!(q4.cpu_weight_store, F32);
        assert!(!q4.to_string().contains("CPU weight store"));
    }
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn bf16_store_is_a_blocking_reason_for_a_mixture_of_experts_checkpoint() {
    let dir = tempdir("report-bf16-moe");
    let cfg = Qwen35Config::qwen35_0_8b();
    write_fixture(&dir, &required_tensor_fixture(&cfg));
    write_config_json(&dir, &cfg);
    let path = dir.join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    config["text_config"]["num_experts"] = serde_json::json!(4);
    config["text_config"]["num_experts_per_tok"] = serde_json::json!(2);
    fs::write(&path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
    let refusal = "not measured for mixture-of-experts";

    fs::write(dir.join("decider_config.json"), b"{}").unwrap();
    assert_eq!(
        resolve_cpu_weight_store(&dir, None, None).unwrap(),
        (F32, "default")
    );
    for flag in [None, Some(F32), Some(Bf16)] {
        let actual = report(&dir, flag);
        assert_eq!(actual.cpu_weight_store, flag.unwrap_or(F32));
        let reasons = actual.blocking_reasons;
        assert_eq!(
            reasons.iter().any(|r| r.contains(refusal)),
            flag == Some(Bf16),
            "{reasons:?}"
        );
    }
    fs::remove_dir_all(&dir).ok();
}
