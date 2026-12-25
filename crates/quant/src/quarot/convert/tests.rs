use super::*;
use crate::quarot::lm_head::{
    QWEN35_EMBED_TOKENS_NAME, QWEN35_FINAL_NORM_NAME, QWEN35_LM_HEAD_NAME,
};
use lattice_arch::qwen35_config::{LayerType, compute_layer_types};
use lattice_weights::q4_weights::q4_f32_to_f16;
use serde_json::Value;
use std::path::PathBuf;

// ------------------------------------------------------------------
// Tiny test config + SafeTensors writer (local to this module to
// avoid cross-module visibility juggling; mirrors the helper in
// `io.rs` tests).
// ------------------------------------------------------------------

/// Tiny Qwen3.5 cfg with power-of-2 hidden=8, 2 layers (one GDN +
/// one GQA), vocab=4. Tuned for tractable f64 matmul tests.
fn tiny_cfg(tied: bool) -> Qwen35Config {
    let mut cfg = Qwen35Config::qwen35_0_8b();
    cfg.hidden_size = 8;
    cfg.num_hidden_layers = 2;
    cfg.vocab_size = 4;
    cfg.intermediate_size = 16;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 4;
    cfg.linear_num_key_heads = 1;
    cfg.linear_key_head_dim = 2;
    cfg.linear_value_head_dim = 2;
    cfg.linear_num_value_heads = Some(1);
    cfg.linear_conv_kernel_dim = 4;
    cfg.full_attention_interval = 2;
    cfg.layer_types = compute_layer_types(cfg.num_hidden_layers, cfg.full_attention_interval);
    cfg.layer_mask = vec![true; cfg.num_hidden_layers];
    cfg.tie_word_embeddings = tied;
    cfg.rms_norm_eps = 1e-6;
    // head_dim (4) * partial_rotary_factor must derive an even rope_dim >= 2
    // (Qwen35Config parse guard, #401); 4 * 0.5 = 2.
    cfg.partial_rotary_factor = 0.5;
    cfg.rope_theta = 1_000_000.0;
    cfg.max_position_embeddings = 1024;
    cfg.eos_token_id = 3;
    cfg
}

/// Build a config.json string that parses back to a tiny test cfg.
/// HF style: top-level `tie_word_embeddings` + nested `text_config`.
/// MoE-specific fields (`num_experts`, etc.) are propagated when set
/// so the converter's `is_moe()` reject path can be exercised.
fn tiny_config_json(cfg: &Qwen35Config) -> String {
    let layer_types: Vec<Value> = cfg
        .layer_types
        .iter()
        .map(|t| match t {
            LayerType::FullAttention => Value::String("full_attention".into()),
            LayerType::LinearAttention => Value::String("linear_attention".into()),
        })
        .collect();
    let mut text_config = serde_json::Map::new();
    text_config.insert("hidden_size".into(), Value::from(cfg.hidden_size));
    text_config.insert(
        "num_hidden_layers".into(),
        Value::from(cfg.num_hidden_layers),
    );
    text_config.insert("vocab_size".into(), Value::from(cfg.vocab_size));
    text_config.insert(
        "intermediate_size".into(),
        Value::from(cfg.intermediate_size),
    );
    text_config.insert("rms_norm_eps".into(), Value::from(cfg.rms_norm_eps));
    text_config.insert(
        "num_attention_heads".into(),
        Value::from(cfg.num_attention_heads),
    );
    text_config.insert(
        "num_key_value_heads".into(),
        Value::from(cfg.num_key_value_heads),
    );
    text_config.insert("head_dim".into(), Value::from(cfg.head_dim));
    text_config.insert("rope_theta".into(), Value::from(cfg.rope_theta));
    text_config.insert(
        "partial_rotary_factor".into(),
        Value::from(cfg.partial_rotary_factor),
    );
    text_config.insert(
        "linear_num_key_heads".into(),
        Value::from(cfg.linear_num_key_heads),
    );
    if let Some(v) = cfg.linear_num_value_heads {
        text_config.insert("linear_num_value_heads".into(), Value::from(v));
    }
    text_config.insert(
        "linear_key_head_dim".into(),
        Value::from(cfg.linear_key_head_dim),
    );
    text_config.insert(
        "linear_value_head_dim".into(),
        Value::from(cfg.linear_value_head_dim),
    );
    text_config.insert(
        "linear_conv_kernel_dim".into(),
        Value::from(cfg.linear_conv_kernel_dim),
    );
    text_config.insert(
        "tie_word_embeddings".into(),
        Value::from(cfg.tie_word_embeddings),
    );
    text_config.insert(
        "full_attention_interval".into(),
        Value::from(cfg.full_attention_interval),
    );
    text_config.insert("layer_types".into(), Value::Array(layer_types));
    text_config.insert("eos_token_id".into(), Value::from(cfg.eos_token_id));
    text_config.insert(
        "max_position_embeddings".into(),
        Value::from(cfg.max_position_embeddings),
    );
    // MoE knobs only when present.
    if let Some(v) = cfg.num_experts {
        text_config.insert("num_experts".into(), Value::from(v));
    }
    if let Some(v) = cfg.num_experts_per_tok {
        text_config.insert("num_experts_per_tok".into(), Value::from(v));
    }
    if let Some(v) = cfg.moe_intermediate_size {
        text_config.insert("moe_intermediate_size".into(), Value::from(v));
    }
    if let Some(v) = cfg.shared_expert_intermediate_size {
        text_config.insert("shared_expert_intermediate_size".into(), Value::from(v));
    }

    serde_json::to_string_pretty(&serde_json::json!({
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "text_config": Value::Object(text_config),
    }))
    .unwrap()
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Minimal SafeTensors writer for the converter's input fixture.
/// All tensors are stored as F32 (so `read_tensor_f64` round-trips
/// without lossy conversions and the per-tensor matrix-equivalence
/// gate stays within f64 noise).
fn write_test_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, &[f64])]) {
    let mut header = serde_json::Map::new();
    let mut payload: Vec<u8> = Vec::new();
    for (name, shape, values) in tensors {
        assert_eq!(values.len(), shape.iter().product::<usize>());
        let start = payload.len();
        for &v in *values {
            payload.extend_from_slice(&(v as f32).to_le_bytes());
        }
        let end = payload.len();
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".into(), Value::String("F32".into()));
        entry.insert(
            "shape".into(),
            Value::Array(shape.iter().map(|d| Value::from(*d as u64)).collect()),
        );
        entry.insert(
            "data_offsets".into(),
            Value::Array(vec![Value::from(start as u64), Value::from(end as u64)]),
        );
        header.insert((*name).to_string(), Value::Object(entry));
    }
    let header_str = serde_json::to_string(&Value::Object(header)).unwrap();
    let mut file = fs::File::create(path).unwrap();
    file.write_all(&(header_str.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header_str.as_bytes()).unwrap();
    file.write_all(&payload).unwrap();
}

fn synth_data(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (state >> 11) as u32;
            (bits as f64 / u32::MAX as f64) - 0.5
        })
        .collect()
}

const TIED_LM_HEAD_PERTURBED_INDEX: usize = 0;
const TIED_LM_HEAD_PERTURBATION: f64 = 1.0 / 32_768.0;

/// Write every required tensor for `cfg` to a single safetensors file.
fn write_required_tensors_for(
    cfg: &Qwen35Config,
    path: &Path,
    seed: u64,
    include_tied_lm_head: bool,
) {
    let hidden = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    let intermediate = cfg.intermediate_size;
    let head_dim = cfg.head_dim;
    let full_q_dim = cfg.full_q_dim();
    let full_kv_dim = cfg.full_kv_dim();
    let linear_qkv_dim = cfg.linear_qkv_dim();
    let linear_output_dim = cfg.linear_output_dim();
    let linear_num_heads = cfg.linear_num_key_heads;
    let kernel = cfg.linear_conv_kernel_dim;

    // Build a vector of (name, shape, data) tuples then borrow-call the writer.
    let mut entries: Vec<(String, Vec<usize>, Vec<f64>)> = Vec::new();
    let mut s = seed;
    let mut next = |n: usize| -> Vec<f64> {
        s = s.wrapping_add(1);
        synth_data(n, s)
    };

    let mut embed_tokens = next(vocab * hidden);
    let mut final_norm = next(hidden);
    let tied_lm_head = if cfg.tie_word_embeddings && include_tied_lm_head {
        embed_tokens[TIED_LM_HEAD_PERTURBED_INDEX] = 0.25;
        final_norm[TIED_LM_HEAD_PERTURBED_INDEX] = 0.0;
        let mut lm_head = embed_tokens.clone();
        lm_head[TIED_LM_HEAD_PERTURBED_INDEX] += TIED_LM_HEAD_PERTURBATION;
        Some(lm_head)
    } else {
        None
    };
    entries.push((
        "model.language_model.embed_tokens.weight".to_string(),
        vec![vocab, hidden],
        embed_tokens,
    ));
    entries.push((
        "model.language_model.norm.weight".to_string(),
        vec![hidden],
        final_norm,
    ));
    if let Some(lm_head) = tied_lm_head {
        entries.push(("lm_head.weight".to_string(), vec![vocab, hidden], lm_head));
    } else if !cfg.tie_word_embeddings {
        entries.push((
            "lm_head.weight".to_string(),
            vec![vocab, hidden],
            next(vocab * hidden),
        ));
    }

    for i in 0..cfg.num_hidden_layers {
        let prefix = format!("model.language_model.layers.{i}");
        entries.push((
            format!("{prefix}.input_layernorm.weight"),
            vec![hidden],
            next(hidden),
        ));
        entries.push((
            format!("{prefix}.post_attention_layernorm.weight"),
            vec![hidden],
            next(hidden),
        ));

        if cfg.is_full_attention(i) {
            entries.push((
                format!("{prefix}.self_attn.q_proj.weight"),
                vec![2 * full_q_dim, hidden],
                next(2 * full_q_dim * hidden),
            ));
            entries.push((
                format!("{prefix}.self_attn.k_proj.weight"),
                vec![full_kv_dim, hidden],
                next(full_kv_dim * hidden),
            ));
            entries.push((
                format!("{prefix}.self_attn.v_proj.weight"),
                vec![full_kv_dim, hidden],
                next(full_kv_dim * hidden),
            ));
            entries.push((
                format!("{prefix}.self_attn.o_proj.weight"),
                vec![hidden, full_q_dim],
                next(hidden * full_q_dim),
            ));
            entries.push((
                format!("{prefix}.self_attn.q_norm.weight"),
                vec![head_dim],
                next(head_dim),
            ));
            entries.push((
                format!("{prefix}.self_attn.k_norm.weight"),
                vec![head_dim],
                next(head_dim),
            ));
        } else {
            entries.push((
                format!("{prefix}.linear_attn.in_proj_qkv.weight"),
                vec![linear_qkv_dim, hidden],
                next(linear_qkv_dim * hidden),
            ));
            entries.push((
                format!("{prefix}.linear_attn.in_proj_z.weight"),
                vec![linear_output_dim, hidden],
                next(linear_output_dim * hidden),
            ));
            entries.push((
                format!("{prefix}.linear_attn.in_proj_b.weight"),
                vec![linear_num_heads, hidden],
                next(linear_num_heads * hidden),
            ));
            entries.push((
                format!("{prefix}.linear_attn.in_proj_a.weight"),
                vec![linear_num_heads, hidden],
                next(linear_num_heads * hidden),
            ));
            entries.push((
                format!("{prefix}.linear_attn.A_log"),
                vec![linear_num_heads],
                next(linear_num_heads),
            ));
            entries.push((
                format!("{prefix}.linear_attn.dt_bias"),
                vec![linear_num_heads],
                next(linear_num_heads),
            ));
            entries.push((
                format!("{prefix}.linear_attn.conv1d.weight"),
                vec![linear_qkv_dim, 1, kernel],
                next(linear_qkv_dim * kernel),
            ));
            entries.push((
                format!("{prefix}.linear_attn.norm.weight"),
                vec![linear_output_dim],
                next(linear_output_dim),
            ));
            entries.push((
                format!("{prefix}.linear_attn.out_proj.weight"),
                vec![hidden, linear_output_dim],
                next(hidden * linear_output_dim),
            ));
        }

        entries.push((
            format!("{prefix}.mlp.gate_proj.weight"),
            vec![intermediate, hidden],
            next(intermediate * hidden),
        ));
        entries.push((
            format!("{prefix}.mlp.up_proj.weight"),
            vec![intermediate, hidden],
            next(intermediate * hidden),
        ));
        entries.push((
            format!("{prefix}.mlp.down_proj.weight"),
            vec![hidden, intermediate],
            next(hidden * intermediate),
        ));
    }

    let borrowed: Vec<(&str, Vec<usize>, &[f64])> = entries
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.clone(), d.as_slice()))
        .collect();
    write_test_safetensors(path, &borrowed);
}

fn write_input_dir(cfg: &Qwen35Config, dir: &Path, seed: u64) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), tiny_config_json(cfg)).unwrap();
    write_required_tensors_for(cfg, &dir.join("model.safetensors"), seed, false);
}

// ------------------------------------------------------------------
// Happy path
// ------------------------------------------------------------------

#[test]
fn convert_quarot_qwen35_tied_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 1);

    let report = convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            rotation_seed: 0xC0FFEE,
            tolerance: 1e-5,
            num_probe_tokens: 2,
            dry_run: false,
        },
    )
    .unwrap();

    assert!(report.was_tied);
    assert!(report.planned_quantized > 0);
    assert!(report.kept_f16 > 0);
    assert!(report.total_bytes_out > 0);
    assert!(report.forward_equivalence.max_abs_error <= 1e-5);

    assert!(output.join("config.json").exists());
    assert!(output.join("quantize_index.json").exists());

    // The materialized lm_head is rotated, so its .q4 file must be on disk
    // even though the tied input had no lm_head.weight tensor.
    let lm_head_q4 = output.join("lm_head_weight.q4");
    assert!(
        lm_head_q4.exists(),
        "lm_head .q4 should exist: {lm_head_q4:?}"
    );

    // Reload config and verify the untie flip survived JSON serialization.
    let out_cfg_str = fs::read_to_string(output.join("config.json")).unwrap();
    let out_cfg = Qwen35Config::from_config_json_str(&out_cfg_str).unwrap();
    assert!(
        !out_cfg.tie_word_embeddings,
        "output config must be untied after tied-input conversion"
    );

    // Index json contains every working-set tensor and the rotation seed.
    let idx_str = fs::read_to_string(output.join("quantize_index.json")).unwrap();
    let idx: serde_json::Value = serde_json::from_str(&idx_str).unwrap();
    let tensors = idx
        .get("tensors")
        .and_then(|v| v.as_array())
        .expect("quantize_index.json must have a `tensors` array");
    assert_eq!(tensors.len(), report.planned_quantized + report.kept_f16);
    assert!(
        idx.get("quarot_seed")
            .and_then(serde_json::Value::as_u64)
            .is_some(),
        "quantize_index.json must carry quarot_seed (ADR-051 contract)"
    );
}

#[test]
fn convert_quarot_qwen35_untied_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg(false);
    write_input_dir(&cfg, &input, 2);

    let report = convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            rotation_seed: 0xFEED_FACE,
            tolerance: 1e-5,
            num_probe_tokens: 2,
            dry_run: false,
        },
    )
    .unwrap();

    assert!(!report.was_tied);
    assert!(report.planned_quantized > 0);
    assert!(output.join("config.json").exists());
    let out_cfg_str = fs::read_to_string(output.join("config.json")).unwrap();
    let out_cfg = Qwen35Config::from_config_json_str(&out_cfg_str).unwrap();
    assert!(!out_cfg.tie_word_embeddings);
}

#[test]
fn converter_rejects_probe_budget_before_tensor_materialization() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg(true);
    fs::create_dir_all(&input).unwrap();
    fs::write(input.join("config.json"), tiny_config_json(&cfg)).unwrap();

    let tracking = pre_admission_allocation_tracking::start_at_converter_boundary();
    let result = convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            num_probe_tokens: 2_000_000,
            dry_run: true,
            ..Default::default()
        },
    );
    let observation = tracking.finish();

    assert!(
        observation.rejection_seen,
        "the converter call must reach budget rejection"
    );
    assert_eq!(
        observation.before_rejection_allocation_calls, 0,
        "the converter allocated between config preflight and budget rejection"
    );
    assert!(
        observation.after_rejection_allocation_calls > 0,
        "the diagnostic allocation after budget rejection must be observed"
    );
    let error = result
        .expect_err("the over-budget conversion must fail admission")
        .to_string();
    assert!(
        error.contains("retained chain-logit budget"),
        "unexpected error: {error}"
    );
}

fn assert_config_rejected_before_tensor_materialization(
    opts: ConversionOptions,
    expected_error: &str,
) {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 0x0A11_CE55);

    let tracking = pre_admission_allocation_tracking::start_at_converter_boundary();
    let result = convert_quarot_qwen35(&input, &output, &opts);
    let observation = tracking.finish();

    assert!(
        observation.rejection_seen,
        "the converter call must reach config admission rejection"
    );
    assert_eq!(
        observation.before_rejection_allocation_calls, 0,
        "config admission allocated before rejection"
    );
    assert!(
        observation.after_rejection_allocation_calls > 0,
        "the diagnostic allocation after config rejection must be observed"
    );
    assert!(
        !observation.reader_boundary_seen,
        "config admission rejection must precede reader access"
    );
    assert!(
        !observation.materialized_working_set_boundary_seen,
        "config admission rejection must precede tensor materialization"
    );
    let error = result
        .expect_err("invalid forward-equivalence config must fail admission")
        .to_string();
    assert!(error.contains(expected_error), "unexpected error: {error}");
}

#[test]
fn converter_rejects_zero_probe_count_before_tensor_materialization() {
    assert_config_rejected_before_tensor_materialization(
        ConversionOptions {
            num_probe_tokens: 0,
            dry_run: true,
            ..Default::default()
        },
        "num_probe_tokens must be > 0",
    );
}

#[test]
fn converter_rejects_zero_tolerance_before_tensor_materialization() {
    assert_config_rejected_before_tensor_materialization(
        ConversionOptions {
            tolerance: 0.0,
            dry_run: true,
            ..Default::default()
        },
        "tolerance must be a positive finite value",
    );
}

#[test]
fn converter_rejects_nan_tolerance_before_tensor_materialization() {
    assert_config_rejected_before_tensor_materialization(
        ConversionOptions {
            tolerance: f64::NAN,
            dry_run: true,
            ..Default::default()
        },
        "tolerance must be a positive finite value",
    );
}

#[test]
fn converter_does_not_clone_materialized_working_set() {
    // Spans tied-head materialization through
    // `prepare_forward_equivalence_qwen35_after_admission` — the step that
    // replaced the historical full-working-set clone — so a reintroduced
    // clone at that former site is observed, not skipped.
    const REQUIRED_MATERIALIZATION_AND_PREPARE_ALLOCATION_CALLS: usize = 152;

    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 0xA110_CA7E);

    let tracking = pre_admission_allocation_tracking::start_at_materialized_working_set_boundary();
    convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            num_probe_tokens: 2,
            dry_run: true,
            ..Default::default()
        },
    )
    .unwrap();
    let observation = tracking.finish();

    assert!(
        observation.materialized_working_set_boundary_seen,
        "the converter must reach the materialized working-set boundary"
    );
    assert!(
        observation.materialized_working_set_boundary_completed,
        "the converter must close the materialized working-set boundary"
    );
    assert_eq!(
        observation.materialized_working_set_allocation_calls,
        REQUIRED_MATERIALIZATION_AND_PREPARE_ALLOCATION_CALLS,
        "tied-head materialization and forward-equivalence preparation performed \
             unexpected owned allocations (a reintroduced working-set clone would show up here)"
    );
}

#[test]
fn prepared_equivalence_streams_original_tensors_and_refuses_corruption() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let cfg = tiny_cfg(true);
    fs::create_dir_all(&input).unwrap();
    fs::write(input.join("config.json"), tiny_config_json(&cfg)).unwrap();
    write_required_tensors_for(&cfg, &input.join("model.safetensors"), 0x1074, true);

    let reader = QuarotTensorReader::open(&input).unwrap();
    assert!(
        reader.has_tensor(QWEN35_LM_HEAD_NAME),
        "the tied fixture must contain a competing on-disk lm_head"
    );
    let (disk_embed, _) = reader.read_tensor_f64(QWEN35_EMBED_TOKENS_NAME).unwrap();
    let (disk_lm_head, _) = reader.read_tensor_f64(QWEN35_LM_HEAD_NAME).unwrap();
    let (disk_final_norm, _) = reader.read_tensor_f64(QWEN35_FINAL_NORM_NAME).unwrap();
    let differing_indices = disk_lm_head
        .iter()
        .zip(&disk_embed)
        .enumerate()
        .filter_map(|(index, (lm_head, embed))| (lm_head != embed).then_some(index))
        .collect::<Vec<_>>();
    assert_eq!(
        differing_indices,
        vec![TIED_LM_HEAD_PERTURBED_INDEX],
        "the competing lm_head must differ at exactly one element"
    );
    let source_delta = (disk_lm_head[TIED_LM_HEAD_PERTURBED_INDEX]
        - disk_embed[TIED_LM_HEAD_PERTURBED_INDEX])
        .abs();
    assert_eq!(source_delta, TIED_LM_HEAD_PERTURBATION);
    let tolerance = 1e-5;
    let transformed_delta = source_delta
        * (1.0 + disk_final_norm[TIED_LM_HEAD_PERTURBED_INDEX]).abs()
        / (cfg.hidden_size as f64).sqrt();
    assert!(
        transformed_delta > tolerance && transformed_delta < 1.1 * tolerance,
        "controlled post-fusion/rotation delta {transformed_delta} must sit just above \
             tolerance {tolerance}"
    );
    let required_names = qwen_required_tensor_names(&cfg);
    let mut working_set = load_tensors_f64(&reader, &required_names).unwrap();
    materialize_lm_head_for_qwen35(&mut working_set, &cfg).unwrap();

    let rotation = RandomizedHadamard::new(0xA11C_E5E5, cfg.hidden_size).unwrap();
    let forward_cfg = ForwardEquivalenceConfig {
        num_probe_tokens: 2,
        tolerance,
        ..Default::default()
    };
    let passing_snapshot =
        prepare_forward_equivalence_qwen35(&working_set, &cfg, &rotation, &forward_cfg).unwrap();
    let refusing_snapshot =
        prepare_forward_equivalence_qwen35(&working_set, &cfg, &rotation, &forward_cfg).unwrap();

    let mut fusion_plan = qwen35_per_layer_fusion_plan(&cfg).unwrap();
    fusion_plan.push(qwen35_final_norm_fusion_target());
    let rotation_plan = crate::quarot::plan::qwen35_residual_stream_linear_layers();
    fuse_rmsnorms(&mut working_set, &fusion_plan).unwrap();
    absorb_rotations(&mut working_set, &rotation_plan, &rotation).unwrap();

    let report =
        assert_prepared_forward_equivalence_qwen35(passing_snapshot, &reader, &working_set)
            .unwrap();
    assert!(report.max_abs_error <= forward_cfg.tolerance);

    let chain_skipped = "model.language_model.layers.1.self_attn.k_proj.weight";
    working_set
        .get_mut(chain_skipped)
        .expect("full-attention k_proj must exist")
        .data[0] += 0.25;

    let err = assert_prepared_forward_equivalence_qwen35(refusing_snapshot, &reader, &working_set)
        .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("per-tensor"), "unexpected error: {msg}");
}

// ------------------------------------------------------------------
// Dry-run + refuse-on-fail + early-error contract
// ------------------------------------------------------------------

#[test]
fn convert_quarot_qwen35_dry_run_writes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 3);

    let report = convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            rotation_seed: 0xDEADBEEF,
            tolerance: 1e-5,
            num_probe_tokens: 2,
            dry_run: true,
        },
    )
    .unwrap();

    // Dry-run now computes real byte counts and tensor counts (so the
    // Studio can show a meaningful compression ratio). The counts must be
    // positive and identical to what a real write would produce.
    assert!(
        report.planned_quantized > 0,
        "dry-run must report planned_quantized > 0"
    );
    assert!(report.kept_f16 > 0, "dry-run must report kept_f16 > 0");
    assert!(
        report.total_bytes_out > 0,
        "dry-run must report total_bytes_out > 0"
    );
    assert!(report.forward_equivalence.max_abs_error <= 1e-5);
    assert!(
        !output.exists(),
        "dry-run must not create the output directory"
    );
}

/// Refuse-on-fail: tolerance set absurdly tight forces the gate to
/// refuse. The converter must propagate the gate's `Err` and leave
/// the output directory empty (or absent).
#[test]
fn convert_quarot_qwen35_refuses_when_tolerance_unmet() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 4);

    let err = convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            rotation_seed: 0xAB12_34CD,
            tolerance: 0.0_f64.next_up(), // smallest positive — chain probe noise exceeds this
            num_probe_tokens: 2,
            dry_run: false,
        },
    )
    .unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("forward-equivalence refused") || msg.contains("exceeds tolerance"),
        "unexpected error: {msg}"
    );
    assert!(
        !output.exists(),
        "refused conversion must not create the output directory"
    );
}

#[test]
fn convert_quarot_qwen35_errors_when_config_missing() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    fs::create_dir_all(&input).unwrap();
    // No config.json written.

    let err = convert_quarot_qwen35(&input, &output, &ConversionOptions::default()).unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("config.json"), "unexpected error: {msg}");
}

#[test]
fn convert_quarot_qwen35_rejects_non_power_of_two_hidden() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let mut cfg = tiny_cfg(true);
    cfg.hidden_size = 10; // not power of 2
    fs::create_dir_all(&input).unwrap();
    fs::write(input.join("config.json"), tiny_config_json(&cfg)).unwrap();
    // No safetensors needed; reject happens before tensor load.

    let err = convert_quarot_qwen35(&input, &output, &ConversionOptions::default()).unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("hidden_size=10") && msg.contains("power of 2"),
        "unexpected error: {msg}"
    );
    assert!(!output.exists());
}

#[test]
fn convert_quarot_qwen35_rejects_hostile_hidden_size() {
    // 1 << 60 IS a power of two, so it passes the power-of-two check above.
    //
    // The guard exists because `RandomizedHadamard::new` sizes an allocation
    // directly from `hidden_size`, and that allocation aborts on capacity overflow
    // rather than returning an `Err` — an abort is not catchable, so the value has
    // to be rejected before it gets there.
    //
    // What this test demonstrates is narrower than that motivation, and the
    // distinction is worth stating: no tensor files are written here, so with the
    // guard removed the conversion fails at safetensors loading rather than at the
    // allocation. The assertion therefore pins the guard's *ordering* — the
    // hidden_size rejection precedes tensor load — and not the abort-avoidance
    // itself, which would need a fixture carrying a full valid checkpoint.
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let mut cfg = tiny_cfg(true);
    cfg.hidden_size = 1 << 60;
    fs::create_dir_all(&input).unwrap();
    fs::write(input.join("config.json"), tiny_config_json(&cfg)).unwrap();
    // No safetensors needed; reject happens before tensor load.

    let err = convert_quarot_qwen35(&input, &output, &ConversionOptions::default()).unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("hidden_size") && msg.contains("exceeds"),
        "unexpected error: {msg}"
    );
    assert!(!output.exists());
}

#[test]
fn convert_quarot_qwen35_rejects_moe_config() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    // Power-of-2 hidden so the MoE reject path is the one we actually
    // hit (not the power-of-2 pre-check).
    let mut moe_cfg = tiny_cfg(true);
    moe_cfg.num_experts = Some(2);
    moe_cfg.num_experts_per_tok = Some(1);
    moe_cfg.moe_intermediate_size = Some(moe_cfg.intermediate_size);
    fs::create_dir_all(&input).unwrap();
    fs::write(input.join("config.json"), tiny_config_json(&moe_cfg)).unwrap();

    let err = convert_quarot_qwen35(&input, &output, &ConversionOptions::default()).unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("MoE"), "unexpected error: {msg}");
    assert!(
        !output.exists(),
        "MoE-rejected conversion must not create output dir"
    );
}

// ------------------------------------------------------------------
// Dry-run / real-write byte-count parity
// ------------------------------------------------------------------

/// Correctness gate: dry_run=true and dry_run=false on the same model
/// must produce identical total_bytes_out values (and both > 0).
/// Also verifies that dry-run wrote no output files.
#[test]
fn dry_run_bytes_out_matches_real_write() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output_dry = tmp.path().join("output_dry");
    let output_real = tmp.path().join("output_real");
    let cfg = tiny_cfg(false); // untied — no lm_head materialization side-effect
    write_input_dir(&cfg, &input, 99);

    let opts = ConversionOptions {
        rotation_seed: 0xABCD_5678,
        tolerance: 1e-5,
        num_probe_tokens: 2,
        dry_run: false,
    };

    let dry_report = convert_quarot_qwen35(
        &input,
        &output_dry,
        &ConversionOptions {
            dry_run: true,
            ..opts.clone()
        },
    )
    .unwrap();

    let real_report = convert_quarot_qwen35(&input, &output_real, &opts).unwrap();

    // Primary correctness assertion: byte counts are equal.
    assert_eq!(
        dry_report.total_bytes_out, real_report.total_bytes_out,
        "dry-run total_bytes_out ({}) must equal real-write total_bytes_out ({})",
        dry_report.total_bytes_out, real_report.total_bytes_out,
    );
    // Both must be positive — a zero here means accounting is broken.
    assert!(
        dry_report.total_bytes_out > 0,
        "total_bytes_out must be > 0; got 0 (accounting is broken)"
    );
    // Tensor counts must also match.
    assert_eq!(
        dry_report.planned_quantized, real_report.planned_quantized,
        "planned_quantized mismatch between dry and real"
    );
    assert_eq!(
        dry_report.kept_f16, real_report.kept_f16,
        "kept_f16 mismatch between dry and real"
    );
    // Dry-run must not have created an output directory.
    assert!(
        !output_dry.exists(),
        "dry-run must not create the output directory"
    );

    // Non-circular guard: the reported total must equal the SUM of the
    // actual on-disk tensor file sizes. A dry==real check alone is circular
    // (both sides apply the same formula); this catches drift between the
    // byte formula and what write_f16_file / save_new_q4_file actually write.
    let mut on_disk: u64 = 0;
    for dent in std::fs::read_dir(&output_real).unwrap() {
        let path = dent.unwrap().path();
        if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("q4") | Some("f16") | Some("f32")
        ) {
            on_disk += std::fs::metadata(&path).unwrap().len();
        }
    }
    assert_eq!(
        real_report.total_bytes_out, on_disk,
        "reported total_bytes_out ({}) must equal summed on-disk .q4/.f16/.f32 file sizes ({})",
        real_report.total_bytes_out, on_disk,
    );
}

/// Repeat the byte-count parity check with the tied model (triggers
/// lm_head materialization, which adds one extra planned tensor).
#[test]
fn dry_run_bytes_out_matches_real_write_tied() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output_dry = tmp.path().join("output_dry");
    let output_real = tmp.path().join("output_real");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 100);

    let opts = ConversionOptions {
        rotation_seed: 0xFACE_CAFE,
        tolerance: 1e-5,
        num_probe_tokens: 2,
        dry_run: false,
    };

    let dry_report = convert_quarot_qwen35(
        &input,
        &output_dry,
        &ConversionOptions {
            dry_run: true,
            ..opts.clone()
        },
    )
    .unwrap();

    let real_report = convert_quarot_qwen35(&input, &output_real, &opts).unwrap();

    assert_eq!(
        dry_report.total_bytes_out, real_report.total_bytes_out,
        "tied: dry-run total_bytes_out ({}) must equal real-write total_bytes_out ({})",
        dry_report.total_bytes_out, real_report.total_bytes_out,
    );
    assert!(dry_report.total_bytes_out > 0);
    assert!(
        !output_dry.exists(),
        "dry-run must not create the output directory"
    );
}

// ------------------------------------------------------------------
// Output format spot-checks
// ------------------------------------------------------------------

#[test]
fn q4_tensor_stem_replaces_dots_and_slashes() {
    assert_eq!(
        q4_tensor_stem("model.layers.0.mlp.gate_proj.weight"),
        "model_layers_0_mlp_gate_proj_weight"
    );
    assert_eq!(q4_tensor_stem("lm_head.weight"), "lm_head_weight");
    assert_eq!(q4_tensor_stem("a/b\\c"), "a_b_c");
}

/// f16 file readable: header is `KHF1\1\ndim\dims\numel\payload`.
#[test]
fn f16_file_has_khf1_header_and_correct_size() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("test.f16");
    let data = vec![1.5_f64, -2.5, 0.25, -0.125];
    let shape = vec![2_usize, 2];
    let bytes_written =
        write_f16_file(&p, "fixture.safetensors", "fixture.weight", &data, &shape).unwrap();
    let raw = fs::read(&p).unwrap();
    assert_eq!(&raw[0..4], b"KHF1");
    assert_eq!(u32::from_le_bytes(raw[4..8].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 2);
    assert_eq!(u64::from_le_bytes(raw[12..20].try_into().unwrap()), 2);
    assert_eq!(u64::from_le_bytes(raw[20..28].try_into().unwrap()), 2);
    assert_eq!(u64::from_le_bytes(raw[28..36].try_into().unwrap()), 4);
    // Payload: 4 × 2 bytes = 8.
    assert_eq!(raw.len(), 36 + 8);
    assert_eq!(bytes_written, raw.len());
}

/// Mutation-sensitive lattice#801 output gate: accepting every encoded
/// bit pattern makes each case create a KHF1 file and return Ok.
#[test]
fn f16_writer_rejects_non_finite_or_overflowed_encoding_before_create() {
    let tmp = tempfile::tempdir().unwrap();
    for (label, value) in [
        ("nan", f64::NAN),
        ("positive-infinity", f64::INFINITY),
        ("negative-infinity", f64::NEG_INFINITY),
        ("f32-overflow", f64::MAX),
        ("f16-overflow", 100_000.0_f64),
    ] {
        let path = tmp.path().join(format!("{label}.f16"));
        let err = write_f16_file(
            &path,
            "fixture.safetensors",
            "fixture.weight",
            &[value],
            &[1],
        )
        .unwrap_err();
        let message = err.to_string();
        assert!(
            matches!(err, InferenceError::InvalidInput(_)),
            "{label}: got {err:?}"
        );
        assert!(message.contains("non-finite value"), "{label}: got {err}");
        assert!(message.contains("fixture.safetensors"));
        assert!(message.contains("fixture.weight"));
        assert!(
            !path.exists(),
            "{label}: invalid f16 encoding must be rejected before file creation"
        );
    }
}

/// Smoke check on the canonical encoder underlying `write_f16_file`.
/// Includes an f16-subnormal regression, since fixed: the old local
/// helper flushed every value below f16's smallest
/// normal to zero, silently corrupting small-magnitude weights in
/// kept tensors (e.g., `A_log`, `dt_bias`, GDN `linear_attn.norm`).
#[test]
fn q4_f32_to_f16_canonical_and_subnormal_values() {
    assert_eq!(q4_f32_to_f16(0.0), 0x0000);
    assert_eq!(q4_f32_to_f16(-0.0), 0x8000);
    assert_eq!(q4_f32_to_f16(1.0), 0x3c00);
    assert_eq!(q4_f32_to_f16(-1.0), 0xbc00);
    assert_eq!(q4_f32_to_f16(f32::INFINITY), 0x7c00);
    assert_eq!(q4_f32_to_f16(f32::NEG_INFINITY), 0xfc00);
    // f16 smallest positive normal is 2^-14 ≈ 6.103515625e-5; values
    // below that but above the f16 subnormal floor (2^-24) must NOT
    // flush to zero — they should encode as f16 subnormals.
    let h = q4_f32_to_f16(1e-7_f32);
    assert_ne!(
        h, 0,
        "1e-7 (an f16 subnormal range value) must not flush to zero"
    );
    // f32 subnormals (well below f16's subnormal range) DO round to zero
    // because there's no f16 representation for them.
    assert_eq!(q4_f32_to_f16(1e-40_f32), 0);
}

/// f32_to_bf16_bits helper smoke check (used by the test fixture
/// writer; not exercised by the converter itself).
#[test]
fn f32_to_bf16_bits_canonical_values() {
    assert_eq!(f32_to_bf16_bits(0.0), 0);
    assert_eq!(f32_to_bf16_bits(1.0), 0x3f80);
    assert_eq!(f32_to_bf16_bits(-1.0), 0xbf80);
}

// ------------------------------------------------------------------
// Path-layout refuses
// ------------------------------------------------------------------

/// When input and output paths resolve to the same canonical
/// path, the converter must refuse before any write would corrupt
/// the source `config.json`.
#[test]
fn convert_quarot_qwen35_rejects_same_input_output_dir() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 50);
    let config_before = fs::read(input.join("config.json")).unwrap();

    let err = convert_quarot_qwen35(
        &input,
        &input, // same path
        &ConversionOptions::default(),
    )
    .unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("same path"), "unexpected error: {msg}");
    // Source config must be byte-identical after the rejection.
    let config_after = fs::read(input.join("config.json")).unwrap();
    assert_eq!(
        config_before, config_after,
        "rejected conversion must not have mutated the source config.json"
    );
}

/// Sibling case: even when the two paths differ literally (e.g.,
/// trailing slash, symlink), canonicalization must still catch the
/// equivalence.
#[test]
fn convert_quarot_qwen35_rejects_same_input_output_dir_via_trailing_slash() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 51);
    let same_with_slash = tmp.path().join("input/.");

    let err =
        convert_quarot_qwen35(&input, &same_with_slash, &ConversionOptions::default()).unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("same path"), "unexpected error: {msg}");
}

/// A pre-existing non-empty output directory must trigger
/// refusal before any conversion work, so a previously-written `.q4`
/// artifact cannot survive a gate failure and be picked up by the
/// runtime loader.
#[test]
fn convert_quarot_qwen35_rejects_non_empty_output_dir() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 52);
    fs::create_dir_all(&output).unwrap();
    let stale_path = output.join("stale_artifact.q4");
    fs::write(&stale_path, b"old-q4-bytes").unwrap();

    let err = convert_quarot_qwen35(&input, &output, &ConversionOptions::default()).unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("not empty"), "unexpected error: {msg}");
    // The stale artifact must still be on disk (untouched), because
    // we never started writing — the operator owns cleanup.
    assert!(stale_path.exists(), "stale file must not be deleted");
    let bytes = fs::read(&stale_path).unwrap();
    assert_eq!(&bytes[..], b"old-q4-bytes");
}

/// Dry-run must NOT enforce the write-mode same-dir refuse. A CI
/// probe that points `--output-dir` at the same place as
/// `--model-dir` is harmless because dry-run writes nothing, and
/// the gate value is still useful as a fast pipeline sanity pass.
#[test]
fn convert_quarot_qwen35_dry_run_ignores_same_output_dir() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 60);

    // Snapshot every byte under input to assert dry-run touches nothing.
    let listing_before = list_dir_recursive(&input);

    let report = convert_quarot_qwen35(
        &input,
        &input, // intentionally the same path
        &ConversionOptions {
            rotation_seed: 0xDEAD_C0DE,
            tolerance: 1e-5,
            num_probe_tokens: 2,
            dry_run: true,
        },
    )
    .unwrap();
    // Dry-run computes real byte counts; no files written.
    assert!(
        report.planned_quantized > 0,
        "dry-run must compute planned_quantized > 0"
    );
    assert!(
        report.total_bytes_out > 0,
        "dry-run must compute total_bytes_out > 0"
    );

    let listing_after = list_dir_recursive(&input);
    assert_eq!(
        listing_before, listing_after,
        "dry-run must not mutate the directory it shares with input"
    );
}

/// Dry-run with a non-empty pre-existing output_dir is also fine —
/// no write happens, and the stale artifacts must survive the
/// dry-run untouched.
#[test]
fn convert_quarot_qwen35_dry_run_ignores_non_empty_output_dir() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 61);
    fs::create_dir_all(&output).unwrap();
    let stale = output.join("stale.q4");
    fs::write(&stale, b"old-bytes").unwrap();

    let report = convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            rotation_seed: 0xBEEF_FACE,
            tolerance: 1e-5,
            num_probe_tokens: 2,
            dry_run: true,
        },
    )
    .unwrap();
    // Dry-run computes real byte counts; no files written.
    assert!(
        report.planned_quantized > 0,
        "dry-run must compute planned_quantized > 0"
    );
    assert!(report.kept_f16 > 0, "dry-run must compute kept_f16 > 0");
    assert!(
        report.total_bytes_out > 0,
        "dry-run must compute total_bytes_out > 0"
    );

    // Stale file must survive bit-for-bit; no new files in output.
    assert!(stale.exists(), "stale file must not be deleted in dry-run");
    assert_eq!(fs::read(&stale).unwrap(), b"old-bytes");
    let listing: Vec<_> = fs::read_dir(&output)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(listing.len(), 1, "dry-run must not add files: {listing:?}");
}

/// Recursive directory listing helper for "filesystem unchanged"
/// assertions in dry-run tests. Returns (relative path, byte length)
/// pairs sorted by path so two listings compare equal iff the
/// filesystem state matches.
fn list_dir_recursive(root: &Path) -> Vec<(PathBuf, u64)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, u64)>) {
        for entry in fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let metadata = entry.metadata().unwrap();
            if metadata.is_dir() {
                walk(root, &path, out);
            } else {
                let rel = path.strip_prefix(root).unwrap().to_path_buf();
                out.push((rel, metadata.len()));
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out.sort();
    out
}

/// Empty pre-existing output dir is fine — the converter populates it.
#[test]
fn convert_quarot_qwen35_accepts_empty_pre_existing_output_dir() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 53);
    fs::create_dir_all(&output).unwrap(); // empty

    let report = convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            rotation_seed: 0xABCD_EF01,
            tolerance: 1e-5,
            num_probe_tokens: 2,
            dry_run: false,
        },
    )
    .unwrap();
    assert!(report.planned_quantized > 0);
    assert!(output.join("config.json").exists());
}

#[test]
fn conversion_refuses_existing_files_after_layout_check() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    write_input_dir(&tiny_cfg(true), &input, 53);
    let opts = ConversionOptions {
        rotation_seed: 0xABCD_EF01,
        num_probe_tokens: 2,
        ..Default::default()
    };
    convert_quarot_qwen35(&input, &output, &opts).unwrap();
    let files = list_dir_recursive(&output);

    for suffix in [".q4", ".f16", ".f32", "quantize_index.json", "config.json"] {
        let (name, _) = files
            .iter()
            .find(|(name, _)| name.to_string_lossy().ends_with(suffix))
            .unwrap();
        let dir = tempfile::tempdir_in(tmp.path()).unwrap();
        validate_output_dir_layout(&input, dir.path()).unwrap();
        let path = dir.path().join(name);
        let marker: &[u8] = b"existing file";
        fs::write(&path, marker).unwrap();

        let err = convert_after_layout_check(&input, dir.path(), &opts).unwrap_err();
        assert!(
            err.to_string().contains(&path.display().to_string()),
            "{err}"
        );
        assert_eq!(fs::read(&path).unwrap(), marker, "{}", path.display());
    }
}

// ------------------------------------------------------------------
// MTP weight quantization tests
// ------------------------------------------------------------------

/// Build a `tiny_cfg` that includes one MTP layer and a `config.json`
/// that round-trips `mtp_num_hidden_layers = 1`.
fn tiny_cfg_with_mtp(tied: bool) -> Qwen35Config {
    let mut cfg = tiny_cfg(tied);
    cfg.mtp_num_hidden_layers = 1;
    cfg
}

/// Build a `config.json` string that includes `mtp_num_hidden_layers`.
fn tiny_config_json_with_mtp(cfg: &Qwen35Config) -> String {
    // Start from the base JSON, then inject `mtp_num_hidden_layers` into
    // `text_config` via a JSON round-trip.
    let base = tiny_config_json(cfg);
    let mut root: serde_json::Value = serde_json::from_str(&base).unwrap();
    root.get_mut("text_config")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .insert(
            "mtp_num_hidden_layers".into(),
            serde_json::Value::from(cfg.mtp_num_hidden_layers),
        );
    serde_json::to_string_pretty(&root).unwrap()
}

/// Write the minimal MTP tensors (matching the real Qwen3.5-0.8B shapes
/// scaled down to the tiny test config's `hidden_size=8`) into `path`.
///
/// Shapes are derived from the loader expectations in
/// `load_mtp_q4_weights` (`forward/metal_qwen35/inner/weights.rs`):
///   - fc.weight:              [hidden, 2*hidden]   → fc projects concat(embed, hidden)
///   - q_proj.weight:          [num_heads*head_dim*4, hidden]  — use 4*hidden rows
///   - k_proj.weight:          [num_kv_heads*head_dim, hidden] — use hidden rows
///   - v_proj.weight:          [num_kv_heads*head_dim, hidden] — use hidden rows
///   - o_proj.weight:          [hidden, num_heads*head_dim]    — use hidden rows
///   - gate/up_proj.weight:    [intermediate, hidden]
///   - down_proj.weight:       [hidden, intermediate]
///   - {input,post}_layernorm: [hidden]
///   - {q,k}_norm.weight:      [head_dim]
///   - {norm,pre_fc_norm_*}:   [hidden]
///
/// All values are synthetic (same LCG used by `synth_data`).
fn write_mtp_tensors_into(path: &Path, cfg: &Qwen35Config, mut seed: u64) {
    let hidden = cfg.hidden_size;
    let intermediate = cfg.intermediate_size;
    let head_dim = cfg.head_dim;

    // The existing tensors in `path` must be extended, not replaced.
    // SafeTensors are write-once files, so we need to append our MTP
    // tensors via `write_test_safetensors` on a new temp file, then
    // concatenate both sets into a single file.
    //
    // Simpler approach: read the existing file bytes, rewrite the combined
    // header+data. But that requires re-parsing SafeTensors.
    //
    // Easiest: write a SEPARATE second safetensors file, then merge both
    // sets of entries into one call to `write_test_safetensors`.
    // Since `write_required_tensors_for` already created the base file,
    // we parse it to extract its (name, shape, data) triples, append MTP
    // entries, and re-write to `path`.
    //
    // To avoid reimplementing the SafeTensors parser here we instead
    // write a NEW single safetensors file containing both main + MTP
    // tensors from scratch using known shapes. This matches what the
    // real model file looks like.

    let mut next = |n: usize| -> Vec<f64> {
        seed = seed.wrapping_add(1);
        synth_data(n, seed)
    };

    // Rebuild the main model tensors (same as `write_required_tensors_for`
    // but we need them to construct the combined file). We generate the
    // same tensors that `write_required_tensors_for` would, but since
    // the seed was already consumed we generate fresh synth data here.
    // The forward-equivalence test reads from the SAME file so the values
    // don't need to match the ones used in `write_required_tensors_for`
    // — we're building a combined file from scratch for the MTP test.
    let vocab = cfg.vocab_size;
    let full_q_dim = cfg.full_q_dim();
    let full_kv_dim = cfg.full_kv_dim();
    let linear_qkv_dim = cfg.linear_qkv_dim();
    let linear_output_dim = cfg.linear_output_dim();
    let linear_num_heads = cfg.linear_num_key_heads;
    let kernel = cfg.linear_conv_kernel_dim;

    let mut entries: Vec<(String, Vec<usize>, Vec<f64>)> = Vec::new();

    entries.push((
        "model.language_model.embed_tokens.weight".into(),
        vec![vocab, hidden],
        next(vocab * hidden),
    ));
    entries.push((
        "model.language_model.norm.weight".into(),
        vec![hidden],
        next(hidden),
    ));
    if !cfg.tie_word_embeddings {
        entries.push((
            "lm_head.weight".into(),
            vec![vocab, hidden],
            next(vocab * hidden),
        ));
    }

    for i in 0..cfg.num_hidden_layers {
        let prefix = format!("model.language_model.layers.{i}");
        entries.push((
            format!("{prefix}.input_layernorm.weight"),
            vec![hidden],
            next(hidden),
        ));
        entries.push((
            format!("{prefix}.post_attention_layernorm.weight"),
            vec![hidden],
            next(hidden),
        ));

        if cfg.is_full_attention(i) {
            entries.push((
                format!("{prefix}.self_attn.q_proj.weight"),
                vec![2 * full_q_dim, hidden],
                next(2 * full_q_dim * hidden),
            ));
            entries.push((
                format!("{prefix}.self_attn.k_proj.weight"),
                vec![full_kv_dim, hidden],
                next(full_kv_dim * hidden),
            ));
            entries.push((
                format!("{prefix}.self_attn.v_proj.weight"),
                vec![full_kv_dim, hidden],
                next(full_kv_dim * hidden),
            ));
            entries.push((
                format!("{prefix}.self_attn.o_proj.weight"),
                vec![hidden, full_q_dim],
                next(hidden * full_q_dim),
            ));
            entries.push((
                format!("{prefix}.self_attn.q_norm.weight"),
                vec![head_dim],
                next(head_dim),
            ));
            entries.push((
                format!("{prefix}.self_attn.k_norm.weight"),
                vec![head_dim],
                next(head_dim),
            ));
        } else {
            entries.push((
                format!("{prefix}.linear_attn.in_proj_qkv.weight"),
                vec![linear_qkv_dim, hidden],
                next(linear_qkv_dim * hidden),
            ));
            entries.push((
                format!("{prefix}.linear_attn.in_proj_z.weight"),
                vec![linear_output_dim, hidden],
                next(linear_output_dim * hidden),
            ));
            entries.push((
                format!("{prefix}.linear_attn.in_proj_b.weight"),
                vec![linear_num_heads, hidden],
                next(linear_num_heads * hidden),
            ));
            entries.push((
                format!("{prefix}.linear_attn.in_proj_a.weight"),
                vec![linear_num_heads, hidden],
                next(linear_num_heads * hidden),
            ));
            entries.push((
                format!("{prefix}.linear_attn.A_log"),
                vec![linear_num_heads],
                next(linear_num_heads),
            ));
            entries.push((
                format!("{prefix}.linear_attn.dt_bias"),
                vec![linear_num_heads],
                next(linear_num_heads),
            ));
            entries.push((
                format!("{prefix}.linear_attn.conv1d.weight"),
                vec![linear_qkv_dim, 1, kernel],
                next(linear_qkv_dim * kernel),
            ));
            entries.push((
                format!("{prefix}.linear_attn.norm.weight"),
                vec![linear_output_dim],
                next(linear_output_dim),
            ));
            entries.push((
                format!("{prefix}.linear_attn.out_proj.weight"),
                vec![hidden, linear_output_dim],
                next(hidden * linear_output_dim),
            ));
        }

        entries.push((
            format!("{prefix}.mlp.gate_proj.weight"),
            vec![intermediate, hidden],
            next(intermediate * hidden),
        ));
        entries.push((
            format!("{prefix}.mlp.up_proj.weight"),
            vec![intermediate, hidden],
            next(intermediate * hidden),
        ));
        entries.push((
            format!("{prefix}.mlp.down_proj.weight"),
            vec![hidden, intermediate],
            next(hidden * intermediate),
        ));
    }

    // --- MTP tensors (shapes match the real Qwen3.5-0.8B MTP head scaled
    // to the tiny config's hidden=8, intermediate=16, head_dim=4) ---
    // fc.weight: [hidden, 2*hidden] — projects concat(embed_hidden, main_hidden)
    entries.push((
        "mtp.fc.weight".into(),
        vec![hidden, 2 * hidden],
        next(hidden * 2 * hidden),
    ));
    // Attention: use simple shapes that are 2-D and divisible by block size 32.
    // For the tiny test hidden=8 we'd get very small matrices; pad up to 32 elements.
    // Use hidden=8 as-is — quantize_f64_to_q4 pads the last block with zeros.
    entries.push((
        "mtp.layers.0.self_attn.q_proj.weight".into(),
        vec![4 * hidden, hidden],
        next(4 * hidden * hidden),
    ));
    entries.push((
        "mtp.layers.0.self_attn.k_proj.weight".into(),
        vec![hidden, hidden],
        next(hidden * hidden),
    ));
    entries.push((
        "mtp.layers.0.self_attn.v_proj.weight".into(),
        vec![hidden, hidden],
        next(hidden * hidden),
    ));
    entries.push((
        "mtp.layers.0.self_attn.o_proj.weight".into(),
        vec![hidden, 2 * hidden],
        next(hidden * 2 * hidden),
    ));
    entries.push((
        "mtp.layers.0.mlp.gate_proj.weight".into(),
        vec![intermediate, hidden],
        next(intermediate * hidden),
    ));
    entries.push((
        "mtp.layers.0.mlp.up_proj.weight".into(),
        vec![intermediate, hidden],
        next(intermediate * hidden),
    ));
    entries.push((
        "mtp.layers.0.mlp.down_proj.weight".into(),
        vec![hidden, intermediate],
        next(hidden * intermediate),
    ));
    // f16 tensors (norms + small vectors)
    entries.push((
        "mtp.layers.0.input_layernorm.weight".into(),
        vec![hidden],
        next(hidden),
    ));
    entries.push((
        "mtp.layers.0.post_attention_layernorm.weight".into(),
        vec![hidden],
        next(hidden),
    ));
    entries.push((
        "mtp.layers.0.self_attn.q_norm.weight".into(),
        vec![head_dim],
        next(head_dim),
    ));
    entries.push((
        "mtp.layers.0.self_attn.k_norm.weight".into(),
        vec![head_dim],
        next(head_dim),
    ));
    entries.push(("mtp.norm.weight".into(), vec![hidden], next(hidden)));
    entries.push((
        "mtp.pre_fc_norm_embedding.weight".into(),
        vec![hidden],
        next(hidden),
    ));
    entries.push((
        "mtp.pre_fc_norm_hidden.weight".into(),
        vec![hidden],
        next(hidden),
    ));

    let borrowed: Vec<(&str, Vec<usize>, &[f64])> = entries
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.clone(), d.as_slice()))
        .collect();
    write_test_safetensors(path, &borrowed);
}

/// Write an input dir whose safetensors contains BOTH main model tensors
/// and MTP tensors, with config.json that sets mtp_num_hidden_layers=1.
fn write_input_dir_with_mtp(cfg: &Qwen35Config, dir: &Path, seed: u64) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), tiny_config_json_with_mtp(cfg)).unwrap();
    // Write combined main+MTP safetensors in one shot.
    write_mtp_tensors_into(&dir.join("model.safetensors"), cfg, seed);
}

/// QuaRot converter emits MTP files in O-space (no rotation absorption).
/// The runtime applies R^T to inputs and R to outputs at inference time
/// (counter-rotate strategy, ADR-044 §MTP extension).
#[test]
fn convert_quarot_qwen35_emits_mtp_files_for_quarot() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg_with_mtp(true);
    write_input_dir_with_mtp(&cfg, &input, 70);

    let rotation_seed: u64 = 0xC0DE_BABE;
    let _report = convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            rotation_seed,
            tolerance: 1e-5,
            num_probe_tokens: 2,
            dry_run: false,
        },
    )
    .unwrap();

    // ADR-051 Phase 1: ALL 15 MTP tensors emitted as .f16 (no Q4). The runtime
    // applies counter-rotation on unquantized weights; Phase 2 will rotate and
    // quantize MTP tensors offline. Cross-check no MTP .q4 file leaked.
    let expected_f16 = [
        "mtp_fc_weight.f16",
        "mtp_layers_0_self_attn_q_proj_weight.f16",
        "mtp_layers_0_self_attn_k_proj_weight.f16",
        "mtp_layers_0_self_attn_v_proj_weight.f16",
        "mtp_layers_0_self_attn_o_proj_weight.f16",
        "mtp_layers_0_mlp_gate_proj_weight.f16",
        "mtp_layers_0_mlp_up_proj_weight.f16",
        "mtp_layers_0_mlp_down_proj_weight.f16",
        "mtp_layers_0_input_layernorm_weight.f16",
        "mtp_layers_0_post_attention_layernorm_weight.f16",
        "mtp_layers_0_self_attn_q_norm_weight.f16",
        "mtp_layers_0_self_attn_k_norm_weight.f16",
        "mtp_norm_weight.f16",
        "mtp_pre_fc_norm_embedding_weight.f16",
        "mtp_pre_fc_norm_hidden_weight.f16",
    ];
    for name in &expected_f16 {
        assert!(
            output.join(name).exists(),
            "MTP f16 file must be emitted: {name}"
        );
    }
    // No .q4 MTP file may be emitted in Phase 1.
    for name in &expected_f16 {
        let q4_variant = name.replace(".f16", ".q4");
        assert!(
            !output.join(&q4_variant).exists(),
            "MTP Q4 file must NOT be emitted in Phase 1: {q4_variant}"
        );
    }

    // quantize_index.json must carry quarot_seed (ADR-051 contract).
    let idx_str = fs::read_to_string(output.join("quantize_index.json")).unwrap();
    let idx_val: serde_json::Value = serde_json::from_str(&idx_str).unwrap();
    assert_eq!(
        idx_val
            .get("quarot_seed")
            .and_then(serde_json::Value::as_u64),
        Some(rotation_seed),
        "quantize_index.json must carry quarot_seed (ADR-051 contract)"
    );

    // Output config must retain mtp_num_hidden_layers=1 and carry quarot_rotation_seed
    // as a backwards-compatible diagnostic mirror of the index seed.
    let out_cfg_str = fs::read_to_string(output.join("config.json")).unwrap();
    let out_val: serde_json::Value = serde_json::from_str(&out_cfg_str).unwrap();
    assert_eq!(
        out_val
            .get("text_config")
            .and_then(|tc| tc.get("mtp_num_hidden_layers"))
            .and_then(serde_json::Value::as_u64),
        Some(1),
        "output config text_config.mtp_num_hidden_layers must be 1"
    );
    assert_eq!(
        out_val
            .get("quarot_rotation_seed")
            .and_then(serde_json::Value::as_u64),
        Some(rotation_seed),
        "output config must carry quarot_rotation_seed at top level"
    );
    assert_eq!(
        out_val
            .get("text_config")
            .and_then(|tc| tc.get("quarot_rotation_seed"))
            .and_then(serde_json::Value::as_u64),
        Some(rotation_seed),
        "output config text_config must carry quarot_rotation_seed"
    );
}

/// Counter-rotation equivalence gate: verify that apply_inverse followed by
/// apply recovers the original vector (round-trip) for the hidden dimension
/// used by the tiny test config.
#[test]
fn quarot_mtp_counter_rotation_roundtrip() {
    use crate::quarot::hadamard::RandomizedHadamard;

    let hidden = 8usize; // tiny_cfg hidden_size
    let seed: u64 = 0xDEAD_C0DE;
    let rot = RandomizedHadamard::new(seed, hidden).unwrap();

    // Simulate R-space vector (what the QuaRot runtime would produce).
    let original: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.31 + 0.7).cos()).collect();
    let mut data = original.clone();

    // apply_inverse (R^T): R-space → O-space
    rot.apply_inverse(&mut data).unwrap();
    // apply (R): O-space → R-space
    rot.apply(&mut data).unwrap();

    for (i, (got, expected)) in data.iter().zip(original.iter()).enumerate() {
        assert!(
            (got - expected).abs() < 1e-4,
            "roundtrip failed at index {i}: got={got}, expected={expected}"
        );
    }
}

/// Verify inject_quarot_seed writes the seed into both text_config and top level.
#[test]
fn inject_quarot_seed_roundtrips_in_config_json() {
    let json = r#"{"text_config": {"hidden_size": 8}, "some_key": 1}"#;
    let seed: u64 = 0xCAFE_BABE;
    let output = inject_quarot_seed(json, seed).unwrap();
    let val: serde_json::Value = serde_json::from_str(&output).unwrap();
    assert_eq!(
        val.get("quarot_rotation_seed")
            .and_then(serde_json::Value::as_u64),
        Some(seed),
        "quarot_rotation_seed must be at top level"
    );
    assert_eq!(
        val.get("text_config")
            .and_then(|tc| tc.get("quarot_rotation_seed"))
            .and_then(serde_json::Value::as_u64),
        Some(seed),
        "quarot_rotation_seed must be inside text_config"
    );
}

/// When config has `mtp_num_hidden_layers > 0` but the checkpoint
/// does NOT contain MTP tensors, the converter must succeed silently
/// (skip MTP) without writing any `mtp.*` files.
#[test]
fn convert_quarot_qwen35_skips_mtp_when_tensors_missing() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    // Use a config that says mtp_num_hidden_layers=1 but only write
    // main-model tensors (no MTP) to the safetensors file.
    let cfg = tiny_cfg_with_mtp(true);
    fs::create_dir_all(&input).unwrap();
    fs::write(input.join("config.json"), tiny_config_json_with_mtp(&cfg)).unwrap();
    // Write only the main model tensors — no MTP tensors in the file.
    write_required_tensors_for(&cfg, &input.join("model.safetensors"), 71, false);

    let report = convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            rotation_seed: 0xDEAD_BABE,
            tolerance: 1e-5,
            num_probe_tokens: 2,
            dry_run: false,
        },
    )
    .unwrap();

    // No mtp.* files should exist in the output directory.
    let entries: Vec<_> = fs::read_dir(&output)
        .unwrap()
        .filter_map(std::result::Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    for name in &entries {
        assert!(
            !name.starts_with("mtp"),
            "unexpected MTP file written when tensors were absent: {name}"
        );
    }

    // Main model must still have been converted successfully.
    assert!(report.planned_quantized > 0);
    assert!(output.join("config.json").exists());
}

/// When config has `mtp_num_hidden_layers == 0`, the converter must NOT
/// write any MTP files — the zero-config gate skips MTP regardless of
/// whether the checkpoint contains mtp.* tensors.
#[test]
fn convert_quarot_qwen35_skips_mtp_when_config_has_zero_layers() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    // Force mtp_num_hidden_layers = 0 explicitly (tiny_cfg inherits 1
    // from qwen35_0_8b; override it here).
    let mut cfg = tiny_cfg(true);
    cfg.mtp_num_hidden_layers = 0;
    assert_eq!(cfg.mtp_num_hidden_layers, 0);
    // write_required_tensors_for only writes main model tensors (no MTP).
    // We write a plain config.json (no mtp_num_hidden_layers key so it
    // defaults to 0 on deserialize) alongside the main safetensors.
    fs::create_dir_all(&input).unwrap();
    fs::write(input.join("config.json"), tiny_config_json(&cfg)).unwrap();
    write_required_tensors_for(&cfg, &input.join("model.safetensors"), 72, false);

    let report = convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            rotation_seed: 0xCAFE_F00D,
            tolerance: 1e-5,
            num_probe_tokens: 2,
            dry_run: false,
        },
    )
    .unwrap();

    let entries: Vec<_> = fs::read_dir(&output)
        .unwrap()
        .filter_map(std::result::Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    for name in &entries {
        assert!(
            !name.starts_with("mtp"),
            "unexpected MTP file written for zero-MTP-layer config: {name}"
        );
    }
    assert!(report.planned_quantized > 0);
}

// ------------------------------------------------------------------
// read_quarot_seed_from_index (#504 remaining slice 2: fail-closed
// integrity for `quantize_index.json`).
// ------------------------------------------------------------------

#[test]
fn read_quarot_seed_from_index_absent_file_is_none() {
    let tmp = tempfile::tempdir().unwrap();
    assert_eq!(
        read_quarot_seed_from_index(
            tmp.path(),
            &crate::quarot::plan::qwen35_rotation_target(&Qwen35Config::qwen35_0_8b()),
            None
        ),
        Ok(None),
        "missing quantize_index.json must yield Ok(None), not an error"
    );
}

#[test]
fn read_quarot_seed_from_index_object_form_without_seed_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    fs::write(tmp.path().join("quantize_index.json"), r#"{"tensors":[]}"#).unwrap();
    let cfg = Qwen35Config::qwen35_0_8b();
    assert_eq!(
        cfg.quarot_rotation_seed, None,
        "control: this fixture's config must declare no legacy seed, or the \
             refusal under test is not the one being exercised"
    );
    let err = read_quarot_seed_from_index(
        tmp.path(),
        &crate::quarot::plan::qwen35_rotation_target(&cfg),
        cfg.quarot_rotation_seed,
    )
    .expect_err(
        "object-form manifest with no seed in either channel must be refused, not \
             read as an unrotated artifact",
    );
    assert!(
        err.contains("no recoverable rotation seed"),
        "refusal must name the missing seed, got: {err}"
    );
}

/// The legacy `config.json` channel keeps an object-form manifest with no
/// `quarot_seed` loadable. `.or(cfg.quarot_rotation_seed)` in the caller
/// supplies the seed, so counter-rotation still runs and the refusal above
/// must not reach this case — refusing it would break exactly the fallback
/// the legacy field exists to serve.
#[test]
fn read_quarot_seed_from_index_object_form_without_seed_defers_to_legacy_config() {
    let tmp = tempfile::tempdir().unwrap();
    fs::write(tmp.path().join("quantize_index.json"), r#"{"tensors":[]}"#).unwrap();
    let mut cfg = Qwen35Config::qwen35_0_8b();
    cfg.quarot_rotation_seed = Some(12_648_430);
    assert_eq!(
        read_quarot_seed_from_index(
            tmp.path(),
            &crate::quarot::plan::qwen35_rotation_target(&cfg),
            cfg.quarot_rotation_seed
        ),
        Ok(None),
        "with a legacy config seed present the manifest read must succeed and \
             return None, leaving the caller's `.or` to supply the seed"
    );
}

/// A bare array is the `quantize_q4` shape, where an absent seed is the
/// only representable state and genuinely means unrotated. The object-form
/// refusal must not widen to it even when the config is silent too.
#[test]
fn read_quarot_seed_from_index_bare_array_without_any_seed_still_loads() {
    let tmp = tempfile::tempdir().unwrap();
    fs::write(tmp.path().join("quantize_index.json"), r#"[]"#).unwrap();
    let cfg = Qwen35Config::qwen35_0_8b();
    assert_eq!(cfg.quarot_rotation_seed, None, "control: no legacy seed");
    assert_eq!(
        read_quarot_seed_from_index(
            tmp.path(),
            &crate::quarot::plan::qwen35_rotation_target(&cfg),
            cfg.quarot_rotation_seed
        ),
        Ok(None),
        "bare-array manifest with no seed anywhere must stay loadable"
    );
}

#[test]
fn read_quarot_seed_from_index_bare_array_is_none() {
    // `quantize_q4` (plain, non-rotated Q4 checkpoints) writes
    // `quantize_index.json` as a bare top-level tensor array, not the
    // `{quarot_seed, tensors}` object `quantize_quarot` produces. This
    // must be recognized as "no seed", not rejected as malformed —
    // reverting the array-shape check makes serde misparse the first
    // array element as the `quarot_seed: Option<u64>` field and error.
    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("quantize_index.json"),
        r#"[{"name":"foo","file":"foo.q4","quantized":true,"shape":[2,2],"numel":4}]"#,
    )
    .unwrap();
    assert_eq!(
        read_quarot_seed_from_index(
            tmp.path(),
            &crate::quarot::plan::qwen35_rotation_target(&Qwen35Config::qwen35_0_8b()),
            None
        ),
        Ok(None),
        "bare tensor-array quantize_index.json (plain quantize_q4 shape) must yield Ok(None)"
    );
}

#[test]
fn read_quarot_seed_from_index_finds_seed() {
    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("quantize_index.json"),
        r#"{"quarot_seed":13258600446175248384,"tensors":[]}"#,
    )
    .unwrap();
    assert_eq!(
        read_quarot_seed_from_index(
            tmp.path(),
            &crate::quarot::plan::qwen35_rotation_target(&Qwen35Config::qwen35_0_8b()),
            None
        ),
        Ok(Some(13_258_600_446_175_248_384_u64)),
        "index with quarot_seed key must round-trip the u64 exactly"
    );
}

#[test]
fn read_quarot_seed_from_index_rejects_malformed_json() {
    // #504 remaining slice 2: a *present* file that fails to parse must
    // be a hard error, not a silent None — the pre-fix behavior treated
    // corruption/truncation identically to "legitimately absent",
    // which would silently apply the wrong (or no) QuaRot rotation to
    // a checkpoint that actually needed one.
    let tmp = tempfile::tempdir().unwrap();
    fs::write(tmp.path().join("quantize_index.json"), "not json").unwrap();
    let err = read_quarot_seed_from_index(
        tmp.path(),
        &crate::quarot::plan::qwen35_rotation_target(&Qwen35Config::qwen35_0_8b()),
        None,
    )
    .expect_err("malformed quantize_index.json must be rejected, not silently None");
    assert!(
        err.contains("malformed quantize_index.json"),
        "error must name the malformed-index failure; got: {err}"
    );
}

#[test]
fn read_quarot_seed_from_index_rejects_incomplete_object_form_entry() {
    // Regression test: unifying shape-normalization with `doctor`'s
    // tolerant parser would incorrectly *accept* an object-form
    // manifest whose tensor entries omit `quantized`/`shape`/`numel`
    // (doctor's historical leniency, appropriate for a tensor
    // inventory listing but not for the seed loader). The seed
    // loader's object-form schema has always required every
    // `IndexEntry` field; a partially formed entry here means
    // "corrupted or in-progress write", not "no seed", and must be
    // rejected.
    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("quantize_index.json"),
        r#"{"quarot_seed":42,"tensors":[{"name":"foo","file":"foo.q4"}]}"#,
    )
    .unwrap();
    let err = read_quarot_seed_from_index(
        tmp.path(),
        &crate::quarot::plan::qwen35_rotation_target(&Qwen35Config::qwen35_0_8b()),
        None,
    )
    .expect_err(
        "object-form manifest with an incomplete tensor entry must be rejected, \
             not silently accepted",
    );
    assert!(
        err.contains("malformed quantize_index.json"),
        "error must name the malformed-index failure; got: {err}"
    );
}

#[test]
fn read_quarot_seed_from_index_bare_array_with_malformed_entries_is_none() {
    // Regression test, opposite direction: unifying shape-normalization
    // with `doctor`'s parser would incorrectly *reject* a bare-array
    // manifest whose entries are missing required fields, because that
    // parser validates array entries the same way `doctor` does. The
    // seed loader has never validated array-shape entries at all — a
    // bare array can never carry a rotation seed regardless of how
    // malformed its entries are, so it must stay `Ok(None)`.
    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("quantize_index.json"),
        r#"[{"name":"foo"}, "not even an object", 42]"#,
    )
    .unwrap();
    assert_eq!(
        read_quarot_seed_from_index(
            tmp.path(),
            &crate::quarot::plan::qwen35_rotation_target(&Qwen35Config::qwen35_0_8b()),
            None
        ),
        Ok(None),
        "a bare array with malformed entries still carries no rotation seed \
             and must yield Ok(None), not an error"
    );
}

#[test]
fn read_quarot_seed_from_index_rejects_wrong_schema_shape() {
    // `tensors` present but wrong type (string instead of an array) —
    // valid JSON, but does not match the `QuantizeIndex` schema.
    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("quantize_index.json"),
        r#"{"quarot_seed":42,"tensors":"not-an-array"}"#,
    )
    .unwrap();
    assert!(
        read_quarot_seed_from_index(
            tmp.path(),
            &crate::quarot::plan::qwen35_rotation_target(&Qwen35Config::qwen35_0_8b()),
            None
        )
        .is_err(),
        "schema-shape mismatch (tensors not an array) must be rejected"
    );
}

#[test]
fn read_quarot_seed_from_index_rejects_truncated_file() {
    // A file that exists but was cut off mid-write (e.g. a crash
    // during `fs::write`) is invalid JSON and must fail closed.
    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("quantize_index.json"),
        r#"{"quarot_seed":42,"tensors":[{"name":"foo","file":"foo.q4","quant"#,
    )
    .unwrap();
    assert!(
        read_quarot_seed_from_index(
            tmp.path(),
            &crate::quarot::plan::qwen35_rotation_target(&Qwen35Config::qwen35_0_8b()),
            None
        )
        .is_err(),
        "truncated quantize_index.json must be rejected"
    );
}

#[test]
fn read_quarot_seed_from_index_rejects_oversized_file() {
    // Bounded-read discipline (#504 remaining slice 1 pattern applied
    // here): a file far larger than any real index should ever be
    // must be rejected before it is fully read into memory.
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("quantize_index.json");
    // One byte over the cap; write sparsely via set_len to avoid
    // actually allocating/writing 16 MiB+1 in the test.
    let f = fs::File::create(&path).unwrap();
    f.set_len(crate::q4_manifest::MAX_QUANTIZE_INDEX_LEN + 1)
        .unwrap();
    drop(f);
    let err = read_quarot_seed_from_index(
        tmp.path(),
        &crate::quarot::plan::qwen35_rotation_target(&Qwen35Config::qwen35_0_8b()),
        None,
    )
    .expect_err("oversized quantize_index.json must be rejected");
    assert!(
        err.contains("too large"),
        "error must name the size-cap failure; got: {err}"
    );
}

// ------------------------------------------------------------------
// `QuantizeIndex::online`: the
// single serialized-manifest schema for `OnlineArtifactDescriptor`.
// ------------------------------------------------------------------

#[test]
fn quantize_index_online_field_round_trips_through_json() {
    let cfg = Qwen35Config::qwen35_0_8b();
    let r3 = crate::quarot::plan::OnlineRotationSpec::attention_output_r3(
        &crate::quarot::plan::qwen35_rotation_target(&cfg),
        42,
        8,
    )
    .unwrap();
    let names: Vec<String> = (0..cfg.num_hidden_layers)
        .filter(|&i| cfg.is_full_attention(i))
        .map(|i| {
            format!(
                "{}.self_attn.o_proj.weight",
                lattice_arch::qwen35_tensors::qwen_layer_tensor_prefix(i)
            )
        })
        .collect();
    let descriptor = OnlineArtifactDescriptor {
        version: crate::quarot::io::ArtifactVersion::V1Online,
        online_rotations: vec![r3],
        asymmetric_tensor_names: names,
    };
    let index = QuantizeIndex {
        quarot_seed: Some(7),
        tensors: vec![],
        online: Some(descriptor.clone()),
        artifact_version: Some(crate::quarot::io::ArtifactVersion::V1Online),
        promotion: PromotionRecord::default(),
        prefusion_norms: None,
    };
    let json = serde_json::to_string(&index).unwrap();
    let round_tripped: QuantizeIndex = serde_json::from_str(&json).unwrap();
    assert_eq!(round_tripped.quarot_seed, Some(7));
    assert_eq!(round_tripped.online, Some(descriptor));
    assert_eq!(
        round_tripped.artifact_version,
        Some(crate::quarot::io::ArtifactVersion::V1Online)
    );
}

/// A well-formed, structurally
/// *valid* `V1Online` manifest must be rejected at load — not accepted,
/// and not silently treated as V0 (which is what
/// `read_quarot_seed_from_index` did before this fix: it validated the
/// descriptor, then discarded it and returned only `quarot_seed`).
#[test]
fn quantize_index_v1_online_manifest_is_rejected_at_load_not_silently_accepted() {
    let cfg = Qwen35Config::qwen35_0_8b();
    let r3 = crate::quarot::plan::OnlineRotationSpec::attention_output_r3(
        &crate::quarot::plan::qwen35_rotation_target(&cfg),
        42,
        8,
    )
    .unwrap();
    let names: Vec<String> = (0..cfg.num_hidden_layers)
        .filter(|&i| cfg.is_full_attention(i))
        .map(|i| {
            format!(
                "{}.self_attn.o_proj.weight",
                lattice_arch::qwen35_tensors::qwen_layer_tensor_prefix(i)
            )
        })
        .collect();
    let descriptor = OnlineArtifactDescriptor {
        version: crate::quarot::io::ArtifactVersion::V1Online,
        online_rotations: vec![r3],
        asymmetric_tensor_names: names,
    };
    let index = QuantizeIndex {
        quarot_seed: Some(7),
        tensors: vec![],
        online: Some(descriptor),
        artifact_version: Some(crate::quarot::io::ArtifactVersion::V1Online),
        promotion: PromotionRecord::default(),
        prefusion_norms: None,
    };
    let json = serde_json::to_string(&index).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    fs::write(tmp.path().join("quantize_index.json"), &json).unwrap();
    let err = read_quarot_seed_from_index(
        tmp.path(),
        &crate::quarot::plan::qwen35_rotation_target(&cfg),
        cfg.quarot_rotation_seed,
    )
    .expect_err("a well-formed V1Online manifest must be rejected at load, not accepted as V0");
    assert!(
        err.contains("does not yet execute V1 online rotation recipes"),
        "got: {err}"
    );
}

#[test]
fn quantize_index_without_online_field_parses_identically_to_v0() {
    // Fixture matches `read_quarot_seed_from_index_finds_seed` above —
    // a real V0 manifest with no `online` key at all. Byte-compatibility
    // requirement: adding the field to the struct must not change how
    // an existing V0 manifest parses.
    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("quantize_index.json"),
        r#"{"quarot_seed":13258600446175248384,"tensors":[]}"#,
    )
    .unwrap();
    assert_eq!(
        read_quarot_seed_from_index(
            tmp.path(),
            &crate::quarot::plan::qwen35_rotation_target(&Qwen35Config::qwen35_0_8b()),
            None
        ),
        Ok(Some(13_258_600_446_175_248_384_u64)),
        "a V0 manifest with no online field must parse exactly as before"
    );
}

#[test]
fn quantize_index_with_invalid_online_descriptor_is_rejected_at_load() {
    // An `online` descriptor whose asymmetric_tensor_names is empty is
    // self-contradictory for a V1Online artifact with a real rotation.
    // Since V1Online is rejected unconditionally (before
    // `OnlineArtifactDescriptor::validate` runs — see the reject-first
    // ordering in `read_quarot_seed_from_index`'s doc comment), the
    // loader surfaces the same "not yet supported" refusal it gives any
    // other V1Online manifest, not a `validate`-specific message; the
    // manifest is still rejected either way.
    let cfg = Qwen35Config::qwen35_0_8b();
    let r3 = crate::quarot::plan::OnlineRotationSpec::attention_output_r3(
        &crate::quarot::plan::qwen35_rotation_target(&cfg),
        42,
        8,
    )
    .unwrap();
    let invalid_descriptor = OnlineArtifactDescriptor {
        version: crate::quarot::io::ArtifactVersion::V1Online,
        online_rotations: vec![r3],
        asymmetric_tensor_names: vec![],
    };
    let index = QuantizeIndex {
        quarot_seed: Some(7),
        tensors: vec![],
        online: Some(invalid_descriptor),
        artifact_version: Some(crate::quarot::io::ArtifactVersion::V1Online),
        promotion: PromotionRecord::default(),
        prefusion_norms: None,
    };
    let json = serde_json::to_string(&index).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    fs::write(tmp.path().join("quantize_index.json"), &json).unwrap();
    let err = read_quarot_seed_from_index(
        tmp.path(),
        &crate::quarot::plan::qwen35_rotation_target(&cfg),
        cfg.quarot_rotation_seed,
    )
    .expect_err("a manifest carrying an invalid online descriptor must be rejected");
    assert!(
        err.contains("does not yet execute V1 online rotation recipes"),
        "got: {err}"
    );
}

/// The reject-first ordering: a manifest declaring `artifact_version: v1-online-r3r4`
/// with a large, attacker-shaped `layer_scope` must be rejected without
/// running `OnlineArtifactDescriptor::validate`'s quadratic
/// layer/tensor-name scans. This does not (and cannot, without an
/// unbounded-time harness) prove the O(n^2) work is skipped by timing;
/// it instead drives the exact adversarial shape the review described
/// (many declared layers, a matching V1 manifest) through the real load
/// path and asserts the version-reject branch — not `validate` — is the
/// one that fires, by checking the error message is the unconditional
/// "not yet supported" refusal rather than any `validate`-produced
/// message (e.g. divisibility/coverage errors an out-of-range
/// `layer_scope` would otherwise trip).
#[test]
fn quantize_index_v1_online_large_layer_scope_is_rejected_without_running_validate() {
    let cfg = Qwen35Config::qwen35_0_8b();
    // An out-of-range, unsorted layer_scope that `OnlineRotationSpec`'s
    // own field validation would refuse for reasons unrelated to size —
    // if `validate` ran, it would fail loudly with THIS spec's own
    // complaint, not the generic V1-unsupported refusal.
    let adversarial_layers: Vec<usize> = (0..cfg.num_hidden_layers * 4).collect();
    let r3 = crate::quarot::plan::OnlineRotationSpec {
        id: crate::quarot::plan::RotationId::AttentionOutputR3,
        side: crate::quarot::plan::AbsorptionSide::InputSide,
        seed: 42,
        block_size: 8,
        layer_scope: Some(adversarial_layers),
    };
    let descriptor = OnlineArtifactDescriptor {
        version: crate::quarot::io::ArtifactVersion::V1Online,
        online_rotations: vec![r3],
        asymmetric_tensor_names: vec![],
    };
    let index = QuantizeIndex {
        quarot_seed: Some(7),
        tensors: vec![],
        online: Some(descriptor),
        artifact_version: Some(crate::quarot::io::ArtifactVersion::V1Online),
        promotion: PromotionRecord::default(),
        prefusion_norms: None,
    };
    let json = serde_json::to_string(&index).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    fs::write(tmp.path().join("quantize_index.json"), &json).unwrap();
    let err = read_quarot_seed_from_index(
        tmp.path(),
        &crate::quarot::plan::qwen35_rotation_target(&cfg),
        cfg.quarot_rotation_seed,
    )
    .expect_err("an adversarially-shaped V1Online manifest must still be rejected");
    assert!(
        err.contains("does not yet execute V1 online rotation recipes"),
        "expected the unconditional version-reject message (proving \
             `validate`'s per-spec scan did not run and produce its own \
             error instead), got: {err}"
    );
}

/// Version detection must key on the top-level `artifact_version`
/// field, not on `online`'s presence — a manifest that declares
/// `artifact_version: "v1-online-r3r4"` but omits the `online` key
/// entirely (truncated write, corrupted copy, or a hand edit that
/// strips only the rotation recipe) must be rejected fail-closed, not
/// silently loaded as V0. Loading it as V0 would return the seed and
/// skip the R3/R4 recipe this artifact's Q4 weights require, producing
/// incorrect inference.
#[test]
fn quantize_index_v1_version_without_online_key_is_rejected_fail_closed() {
    let cfg = Qwen35Config::qwen35_0_8b();
    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("quantize_index.json"),
        r#"{"quarot_seed":7,"tensors":[],"artifact_version":"v1-online-r3r4"}"#,
    )
    .unwrap();
    let err = read_quarot_seed_from_index(
        tmp.path(),
        &crate::quarot::plan::qwen35_rotation_target(&cfg),
        cfg.quarot_rotation_seed,
    )
    .expect_err(
        "a manifest declaring artifact_version v1-online-r3r4 with no online \
             key must be rejected, not silently loaded as V0",
    );
    assert!(
        err.contains("rotation descriptor is missing or null"),
        "got: {err}"
    );
}

/// Same bypass as above, via `"online": null` instead of an omitted
/// key — both are the same `Option::None` after deserialization, and
/// both must be rejected the same way.
#[test]
fn quantize_index_v1_version_with_null_online_is_rejected_fail_closed() {
    let cfg = Qwen35Config::qwen35_0_8b();
    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("quantize_index.json"),
        r#"{"quarot_seed":7,"tensors":[],"online":null,"artifact_version":"v1-online-r3r4"}"#,
    )
    .unwrap();
    let err = read_quarot_seed_from_index(
        tmp.path(),
        &crate::quarot::plan::qwen35_rotation_target(&cfg),
        cfg.quarot_rotation_seed,
    )
    .expect_err(
        "a manifest declaring artifact_version v1-online-r3r4 with online \
             explicitly null must be rejected, not silently loaded as V0",
    );
    assert!(
        err.contains("rotation descriptor is missing or null"),
        "got: {err}"
    );
}

// ------------------------------------------------------------------
// Promotion marker (#1103): the converter's forward-equivalence gate
// is not the ADR-044 PPL acceptance gate. `convert_quarot_qwen35` must
// never write an artifact that reads as quality-validated before the
// PPL gate has actually been recorded against it.
// ------------------------------------------------------------------

/// The defect class #1103 describes: a complete artifact + exit 0
/// reads as "validated" when the PPL quality gate never ran. This test
/// pins the fix — a fresh, successful conversion must write an
/// explicit `unpromoted` marker, not silence.
///
/// Mutation check performed by hand while writing this test: changing
/// the `promotion: PromotionRecord::unpromoted()` field in
/// `convert_quarot_qwen35`'s `index_record` construction to
/// `PromotionRecord { state: PromotionState::Promoted, reason:
/// "stub".into(), ppl_gate: None }` (simulating the original defect —
/// a converter that marks itself validated without ever running the
/// quality gate) makes this test fail on the
/// `record.state == PromotionState::Unpromoted` assertion. Restoring
/// the real field makes it pass again.
#[test]
fn convert_quarot_qwen35_writes_unpromoted_promotion_marker() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 1);

    convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            rotation_seed: 0xC0FFEE,
            tolerance: 1e-5,
            num_probe_tokens: 2,
            dry_run: false,
        },
    )
    .unwrap();

    let record = read_promotion_record(&output).unwrap();
    assert_eq!(
        record.state,
        PromotionState::Unpromoted,
        "a fresh conversion must not claim promoted/rejected before the PPL \
             acceptance gate has been recorded against it"
    );
    assert!(
        record.ppl_gate.is_none(),
        "no PPL gate has run yet; ppl_gate must be absent"
    );
    assert!(
        record.reason.contains("PPL acceptance gate"),
        "reason must explain WHY the artifact is unpromoted, got: {}",
        record.reason
    );

    // Also visible directly in the raw JSON, for a reader who doesn't
    // go through the typed helper.
    let idx_str = fs::read_to_string(output.join("quantize_index.json")).unwrap();
    let idx: Value = serde_json::from_str(&idx_str).unwrap();
    assert_eq!(
        idx.get("promotion").and_then(|p| p.get("state")),
        Some(&Value::String("unpromoted".to_string())),
        "quantize_index.json must carry a top-level, human-readable promotion.state"
    );
}

/// Dry-run performs no writes at all (existing contract), so it must
/// not be mistaken for having recorded a promotion state either —
/// there is no `quantize_index.json` to read.
#[test]
fn convert_quarot_qwen35_dry_run_writes_no_promotion_marker() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg(true);
    write_input_dir(&cfg, &input, 1);

    convert_quarot_qwen35(
        &input,
        &output,
        &ConversionOptions {
            rotation_seed: 0xC0FFEE,
            tolerance: 1e-5,
            num_probe_tokens: 2,
            dry_run: true,
        },
    )
    .unwrap();

    assert!(
        !output.join("quantize_index.json").exists(),
        "dry-run must not write any files, including the promotion marker"
    );
}

fn object_form_manifest_json(promoted_state: Option<&str>) -> String {
    let mut obj = serde_json::json!({
        "quarot_seed": 42,
        "tensors": [],
    });
    if let Some(state) = promoted_state {
        obj["promotion"] = serde_json::json!({"state": state, "reason": "test fixture"});
    }
    serde_json::to_string(&obj).unwrap()
}

#[test]
fn record_ppl_gate_result_promotes_on_pass() {
    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("quantize_index.json"),
        object_form_manifest_json(None),
    )
    .unwrap();

    let record = record_ppl_gate_result(tmp.path(), 25.0, 24.5, 0.5).unwrap();
    assert_eq!(record.state, PromotionState::Promoted);
    let gate = record.ppl_gate.clone().expect("ppl_gate must be recorded");
    assert_eq!(gate.unrotated_ppl, 25.0);
    assert_eq!(gate.quarot_ppl, 24.5);
    assert!((gate.delta - (-0.5)).abs() < 1e-12);
    assert_eq!(gate.delta_threshold, 0.5);

    // Persisted, not just returned.
    let reread = read_promotion_record(tmp.path()).unwrap();
    assert_eq!(reread, record);
}

#[test]
fn record_ppl_gate_result_rejects_on_fail() {
    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("quantize_index.json"),
        object_form_manifest_json(None),
    )
    .unwrap();

    // delta == threshold is a fail (strict `<` to pass, per ADR-044).
    let record = record_ppl_gate_result(tmp.path(), 25.0, 25.5, 0.5).unwrap();
    assert_eq!(record.state, PromotionState::Rejected);

    let reread = read_promotion_record(tmp.path()).unwrap();
    assert_eq!(reread.state, PromotionState::Rejected);
}

#[test]
fn record_ppl_gate_result_preserves_index_on_non_finite_values() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("quantize_index.json");
    fs::write(&path, object_form_manifest_json(None)).unwrap();
    let prior = record_ppl_gate_result(tmp.path(), 25.0, 24.5, 0.5).unwrap();
    let bytes = fs::read(&path).unwrap();

    let refuse = |plain, rotated, threshold| {
        let err = record_ppl_gate_result(tmp.path(), plain, rotated, threshold).unwrap_err();
        assert!(err.to_string().contains("must be finite"), "{err}");
        assert_eq!(fs::read(&path).unwrap(), bytes);
        assert_eq!(read_promotion_record(tmp.path()).unwrap(), prior);
    };
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        refuse(value, 25.0, 0.5);
        refuse(25.0, value, 0.5);
        refuse(25.0, 25.0, value);
    }
    refuse(-f64::MAX, f64::MAX, 0.5);
    refuse(f64::MAX, -f64::MAX, 0.5);
}

#[test]
fn record_ppl_gate_result_overwrites_prior_state() {
    // A re-recorded measurement (e.g. re-running the gate after a
    // model fix) must overwrite the previous marker, not accumulate.
    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("quantize_index.json"),
        object_form_manifest_json(Some("rejected")),
    )
    .unwrap();

    let record = record_ppl_gate_result(tmp.path(), 25.0, 24.0, 0.5).unwrap();
    assert_eq!(record.state, PromotionState::Promoted);
    let reread = read_promotion_record(tmp.path()).unwrap();
    assert_eq!(reread.state, PromotionState::Promoted);
}

#[test]
fn record_ppl_gate_result_rejects_bare_array_manifest() {
    // `quantize_q4`'s manifest shape — a bare tensor array, no
    // `promotion` concept at all. Recording against it is a caller
    // bug (wrong directory), not a legitimate no-op.
    let tmp = tempfile::tempdir().unwrap();
    fs::write(tmp.path().join("quantize_index.json"), r#"[]"#).unwrap();

    let err = record_ppl_gate_result(tmp.path(), 25.0, 24.0, 0.5)
        .expect_err("a bare-array manifest must be rejected, not silently accepted");
    assert!(err.to_string().contains("bare-array"), "got: {err}");
}

#[test]
fn record_ppl_gate_result_errs_on_missing_manifest() {
    let tmp = tempfile::tempdir().unwrap();
    let err = record_ppl_gate_result(tmp.path(), 25.0, 24.0, 0.5)
        .expect_err("recording against a directory with no manifest must fail closed");
    assert!(err.to_string().contains("failed to read"), "got: {err}");
}

#[test]
fn read_promotion_record_defaults_to_unpromoted_for_legacy_manifest() {
    // A manifest written before #1103 (no `promotion` field at all)
    // must read as Unpromoted, not error and not silently claim
    // Promoted.
    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("quantize_index.json"),
        r#"{"quarot_seed":7,"tensors":[]}"#,
    )
    .unwrap();

    let record = read_promotion_record(tmp.path()).unwrap();
    assert_eq!(record.state, PromotionState::Unpromoted);
    assert!(record.reason.contains("predates"));
}

#[test]
fn read_promotion_record_rejects_bare_array_manifest() {
    let tmp = tempfile::tempdir().unwrap();
    fs::write(tmp.path().join("quantize_index.json"), r#"[]"#).unwrap();
    let err = read_promotion_record(tmp.path())
        .expect_err("a bare-array manifest has no promotion field and must be rejected");
    assert!(err.to_string().contains("bare-array"), "got: {err}");
}

const ORIGINAL_FINAL_NORM_FILE: &str = "quarot_original_final_norm_weight.f16";

fn replace_fixture_final_norm(path: &Path, scale: &[f64], omit: Option<&str>) {
    let bytes = fs::read(path).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
    let payload = &bytes[8 + header_len..];
    let mut entries = Vec::new();
    for (name, tensor) in header.as_object().unwrap() {
        if name == "__metadata__" || omit == Some(name.as_str()) {
            continue;
        }
        assert_eq!(tensor["dtype"], "F32");
        let mut shape: Vec<usize> = tensor["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| usize::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        let start = usize::try_from(tensor["data_offsets"][0].as_u64().unwrap()).unwrap();
        let end = usize::try_from(tensor["data_offsets"][1].as_u64().unwrap()).unwrap();
        let mut values: Vec<f64> = if name == "model.language_model.norm.weight" {
            assert_eq!(shape, [scale.len()]);
            scale.to_vec()
        } else {
            payload[start..end]
                .chunks_exact(4)
                .map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap())))
                .collect()
        };
        let mtp_shape = match name.as_str() {
            "mtp.layers.0.self_attn.q_proj.weight" => Some(vec![16, 8]),
            "mtp.layers.0.self_attn.k_proj.weight" | "mtp.layers.0.self_attn.v_proj.weight" => {
                Some(vec![4, 8])
            }
            "mtp.layers.0.self_attn.o_proj.weight" => Some(vec![8, 8]),
            _ => None,
        };
        if let Some(expected_shape) = mtp_shape {
            // The existing converter-only fixture pads these projections beyond its config.
            // This fixture must also be accepted by the production MTP loader.
            assert_eq!(scale.len(), 8);
            values.truncate(expected_shape.iter().product());
            shape = expected_shape;
        }
        entries.push((name.clone(), shape, values));
    }
    assert!(
        entries
            .iter()
            .any(|(name, _, _)| name == "model.language_model.norm.weight")
    );
    let borrowed: Vec<(&str, Vec<usize>, &[f64])> = entries
        .iter()
        .map(|(name, shape, values)| (name.as_str(), shape.clone(), values.as_slice()))
        .collect();
    write_test_safetensors(path, &borrowed);
}

fn write_original_final_norm_source(input: &Path) -> Qwen35Config {
    let cfg = tiny_cfg_with_mtp(true);
    write_input_dir_with_mtp(&cfg, input, 70);
    let scale: Vec<f64> = (0..cfg.hidden_size)
        .map(|i| [0.0, 1.0001, -0.5001, -1.0001][i % 4])
        .collect();
    replace_fixture_final_norm(&input.join("model.safetensors"), &scale, None);
    cfg
}

fn convert_original_final_norm_fixture(input: &Path, output: &Path) -> Result<(), InferenceError> {
    convert_quarot_qwen35(
        input,
        output,
        &ConversionOptions {
            rotation_seed: 0xC0DE_BABE,
            tolerance: 1e-5,
            num_probe_tokens: 2,
            dry_run: false,
        },
    )
    .map(|_| ())
}

fn assert_original_final_norm_artifact(output: &Path, hidden: usize) {
    let bytes = fs::read(output.join(ORIGINAL_FINAL_NORM_FILE))
        .expect("complete MTP conversion must emit the preserved final-norm file");
    let mut expected = b"KHF1".to_vec();
    expected.extend_from_slice(&1u32.to_le_bytes());
    expected.extend_from_slice(&1u32.to_le_bytes());
    expected.extend_from_slice(&(hidden as u64).to_le_bytes());
    expected.extend_from_slice(&(hidden as u64).to_le_bytes());
    for i in 0..hidden {
        expected.extend_from_slice(&[0x0000u16, 0x3c00, 0xb800, 0xbc00][i % 4].to_le_bytes());
    }
    assert_eq!(
        bytes, expected,
        "preserved scale must be unshifted source values rounded to f16"
    );
    let index: Value =
        serde_json::from_slice(&fs::read(output.join("quantize_index.json")).unwrap()).unwrap();
    let matches: Vec<_> = index["tensors"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|entry| entry["file"] == ORIGINAL_FINAL_NORM_FILE)
        .collect();
    assert_eq!(
        matches.len(),
        1,
        "preserved scale needs exactly one ordinary index entry"
    );
    let entry = matches[0].as_object().unwrap();
    assert_eq!(entry.len(), 5);
    for key in ["name", "file", "quantized", "shape", "numel"] {
        assert!(
            entry.contains_key(key),
            "missing ordinary index field {key}"
        );
    }
    assert!(!entry["name"].as_str().unwrap().is_empty());
    assert_eq!(entry["quantized"], false);
    assert_eq!(entry["shape"], serde_json::json!([hidden]));
    assert_eq!(entry["numel"], serde_json::json!(hidden));
}

fn assert_no_original_final_norm_artifact(output: &Path) {
    assert!(!output.join(ORIGINAL_FINAL_NORM_FILE).exists());
    let index_path = output.join("quantize_index.json");
    if index_path.exists() {
        let index: Value = serde_json::from_slice(&fs::read(index_path).unwrap()).unwrap();
        assert!(
            index["tensors"]
                .as_array()
                .unwrap()
                .iter()
                .all(|entry| entry["file"] != ORIGINAL_FINAL_NORM_FILE)
        );
    }
}

#[test]
fn original_final_norm_conversion_preserves_source_half_bits_and_index() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = write_original_final_norm_source(&input);
    convert_original_final_norm_fixture(&input, &output).unwrap();
    assert_original_final_norm_artifact(&output, cfg.hidden_size);
}

#[test]
fn original_final_norm_conversion_rejects_late_f16_overflow_without_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = write_original_final_norm_source(&input);
    let mut scale = vec![0.0; cfg.hidden_size];
    *scale.last_mut().unwrap() = 100_000.0;
    replace_fixture_final_norm(&input.join("model.safetensors"), &scale, None);
    let error = convert_original_final_norm_fixture(&input, &output)
        .expect_err("a finite source scale overflowing f16 must refuse conversion")
        .to_string();
    assert!(
        error.contains("model.language_model.norm.weight"),
        "writer refusal must name source tensor: {error}"
    );
    assert_no_original_final_norm_artifact(&output);
}

#[test]
fn original_final_norm_partial_mtp_source_emits_no_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = write_original_final_norm_source(&input);
    replace_fixture_final_norm(
        &input.join("model.safetensors"),
        &vec![0.0; cfg.hidden_size],
        Some("mtp.layers.0.self_attn.k_proj.weight"),
    );
    convert_original_final_norm_fixture(&input, &output).unwrap();
    assert!(output.join("mtp_fc_weight.f16").is_file());
    assert!(
        !output
            .join("mtp_layers_0_self_attn_k_proj_weight.f16")
            .exists()
    );
    assert_no_original_final_norm_artifact(&output);
}

#[test]
fn original_final_norm_missing_mtp_source_emits_no_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let cfg = tiny_cfg_with_mtp(true);
    fs::create_dir(&input).unwrap();
    fs::write(input.join("config.json"), tiny_config_json_with_mtp(&cfg)).unwrap();
    write_required_tensors_for(&cfg, &input.join("model.safetensors"), 71, false);
    convert_original_final_norm_fixture(&input, &output).unwrap();
    assert!(output.join("config.json").is_file());
    assert_no_original_final_norm_artifact(&output);
}

#[test]
fn original_final_norm_disabled_mtp_emits_no_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    let output = tmp.path().join("output");
    let mut cfg = write_original_final_norm_source(&input);
    cfg.mtp_num_hidden_layers = 0;
    fs::write(input.join("config.json"), tiny_config_json_with_mtp(&cfg)).unwrap();
    convert_original_final_norm_fixture(&input, &output).unwrap();
    assert!(output.join("config.json").is_file());
    assert_no_original_final_norm_artifact(&output);
}

#[test]
#[ignore = "requires a fresh absolute LATTICE_QUAROT_MTP_FIXTURE_ROOT for cross-crate loading"]
fn original_final_norm_export_roundtrip_fixture() {
    let root = PathBuf::from(
        std::env::var_os("LATTICE_QUAROT_MTP_FIXTURE_ROOT")
            .expect("LATTICE_QUAROT_MTP_FIXTURE_ROOT must name a fresh absolute directory"),
    );
    assert!(root.is_absolute());
    fs::create_dir(&root).expect("fixture root must not already exist");
    let input = root.join("input");
    let output = root.join("output");
    let cfg = write_original_final_norm_source(&input);
    convert_original_final_norm_fixture(&input, &output).unwrap();
    assert_original_final_norm_artifact(&output, cfg.hidden_size);
    fs::write(
        root.join("fixture.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema": "quarot-mtp-final-norm-fixture-v1",
            "source": "input/model.safetensors",
            "artifact": "output",
            "source_tensor": "model.language_model.norm.weight",
            "hidden_size": cfg.hidden_size,
            "source_pattern": [0.0, 1.0001, -0.5001, -1.0001],
            "expected_half_bits": [0, 15360, 47104, 48128]
        }))
        .unwrap(),
    )
    .unwrap();
    eprintln!("converted MTP final-norm fixture: {}", root.display());
}

mod original_final_norm_compatibility;
mod prefusion_norms;

#[test]
fn dry_run_and_writer_reject_invalid_mtp_f16_values() {
    for value in [100_000.0_f32, f32::NAN] {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("input");
        let written = tmp.path().join("written");
        let preview = tmp.path().join("preview");
        write_input_dir_with_mtp(&tiny_cfg_with_mtp(true), &input, 70);
        let path = input.join("model.safetensors");
        let mut data = fs::read(&path).unwrap();
        let header_end = 8 + u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&data[8..header_end]).unwrap();
        let fc = &header["mtp.fc.weight"];
        assert_eq!(fc["dtype"], "F32");
        let start = header_end + fc["data_offsets"][0].as_u64().unwrap() as usize;
        data[start..start + 4].copy_from_slice(&value.to_le_bytes());
        fs::write(path, data).unwrap();
        let convert = |output: &Path, dry_run| {
            convert_quarot_qwen35(
                &input,
                output,
                &ConversionOptions {
                    rotation_seed: 0xC0DE_BABE,
                    tolerance: 1e-5,
                    num_probe_tokens: 2,
                    dry_run,
                },
            )
        };
        let dry = convert(&preview, true);
        assert!(!preview.exists());
        let err = convert(&written, false).unwrap_err().to_string();
        assert!(err.contains("mtp.fc.weight"), "{err}");
        assert!(!written.join("mtp_fc_weight.f16").exists());
        assert_eq!(dry.unwrap_err().to_string(), err);
    }
}
