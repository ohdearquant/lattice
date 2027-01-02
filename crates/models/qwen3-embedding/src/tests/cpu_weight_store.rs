//! The bf16 CPU weight store against the f32 store, on one checkpoint loaded both ways.

use super::*;
use serde_json::json;

const HIDDEN: usize = 32;
const TEXTS: [&str; 3] = [
    "a b c a b c a b c a b c a b c",
    "c a b",
    "b c a b c a b c a",
];

/// A two-layer checkpoint whose tensors are all declared `dtype` (`BF16` or `F32`). Every value
/// is a bf16 value, so the two declarations hold the same numbers.
fn checkpoint(dtype: &str) -> tempfile::TempDir {
    checkpoint_with_head_dim(dtype, 16)
}

fn checkpoint_with_head_dim(dtype: &str, head_dim: usize) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec(&json!({
            "vocab_size": 8,
            "hidden_size": HIDDEN,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": head_dim,
            "intermediate_size": 48,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("inference_config.json"),
        br#"{"eos_token_id":3,"rope_table_max_seq_len":64,"gpu_max_seq_len":64}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("vocab.txt"),
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\nc\n",
    )
    .unwrap();

    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut seed = 0usize;
    let mut add = |name: &str, shape: &[usize], norm: bool| {
        seed += 1;
        let start = payload.len();
        for index in 0..shape.iter().product::<usize>() {
            let centered = ((index * 17 + seed * 13) % 97) as f32 - 48.0;
            let value = if norm {
                1.0 + centered * 0.002
            } else {
                centered * 0.004
            };
            let bits = value.to_bits() >> 16;
            if dtype == "BF16" {
                payload.extend_from_slice(&(bits as u16).to_le_bytes());
            } else {
                payload.extend_from_slice(&f32::from_bits(bits << 16).to_le_bytes());
            }
        }
        header.insert(
            name.into(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    };
    add("embed_tokens.weight", &[8, HIDDEN], false);
    add("norm.weight", &[HIDDEN], true);
    for layer in 0..2 {
        for (suffix, shape, norm) in [
            ("self_attn.q_proj.weight", vec![2 * head_dim, HIDDEN], false),
            ("self_attn.k_proj.weight", vec![head_dim, HIDDEN], false),
            ("self_attn.v_proj.weight", vec![head_dim, HIDDEN], false),
            ("self_attn.o_proj.weight", vec![HIDDEN, 2 * head_dim], false),
            ("self_attn.q_norm.weight", vec![head_dim], true),
            ("self_attn.k_norm.weight", vec![head_dim], true),
            ("input_layernorm.weight", vec![HIDDEN], true),
            ("mlp.gate_proj.weight", vec![48, HIDDEN], false),
            ("mlp.up_proj.weight", vec![48, HIDDEN], false),
            ("mlp.down_proj.weight", vec![HIDDEN, 48], false),
            ("post_attention_layernorm.weight", vec![HIDDEN], true),
        ] {
            add(&format!("layers.{layer}.{suffix}"), &shape, norm);
        }
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&payload);
    std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
    dir
}

fn load(dir: &Path, store: CpuWeightStore) -> QwenModel {
    QwenModel::load_directory(dir, false, false, store).unwrap()
}

#[test]
fn bf16_store_matches_the_f32_store_and_halves_the_projection_bytes() {
    let dir = checkpoint("BF16");
    let f32_model = load(dir.path(), CpuWeightStore::F32);
    let bf16_model = load(dir.path(), CpuWeightStore::Bf16);

    let ModelWeights::Bf16(store) = &*bf16_model.weights else {
        panic!("a bf16 load keeps its store");
    };
    assert_eq!(store.projections.len(), 2);
    for p in &store.projections {
        assert!(p.qkv.is_bf16() && p.o.is_bf16() && p.gate_up.is_bf16() && p.down.is_bf16());
    }
    let c = f32_model.config();
    let per_layer = (c.q_dim() + 2 * c.kv_dim()) * c.hidden_size
        + c.hidden_size * c.q_dim()
        + 2 * c.intermediate_size * c.hidden_size
        + c.hidden_size * c.intermediate_size;
    let f32_bytes = per_layer * c.num_hidden_layers * std::mem::size_of::<f32>();
    assert_eq!(2 * store.projection_bytes(), f32_bytes);

    let mut identical = true;
    for text in TEXTS {
        let a = f32_model.encode(text).unwrap();
        let b = bf16_model.encode(text).unwrap();
        assert_eq!(a.len(), b.len());
        assert!(a.iter().chain(&b).all(|v| v.is_finite()), "{text}");
        let diff = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(diff <= 1e-5, "{text}: max abs diff {diff}");
        identical &= a == b;
    }
    eprintln!("bf16 store embeddings bit-identical to the f32 store: {identical}");
}

#[test]
fn weights_lends_f32_views_only_under_the_f32_store() {
    let dir = checkpoint("BF16");
    let f32_model = load(dir.path(), CpuWeightStore::F32);
    assert_eq!(f32_model.weights().unwrap().layers.len(), 2);

    let bf16_model = load(dir.path(), CpuWeightStore::Bf16);
    match bf16_model.weights() {
        Err(InferenceError::InvalidInput(message)) => {
            assert!(message.contains("CpuWeightStore::F32"), "{message}");
        }
        other => panic!(
            "expected the f32-store refusal, got {:?}",
            other.map(|w| w.layers.len())
        ),
    }
}

#[test]
fn the_load_report_counts_how_each_tensor_is_held() {
    let dir = checkpoint("BF16");
    assert_eq!(
        load(dir.path(), CpuWeightStore::Bf16)
            .cpu_weight_load_report()
            .to_string(),
        "cpu weight store bf16: 9 BF16 held as f32, 15 BF16 held as bf16"
    );
    assert_eq!(
        load(dir.path(), CpuWeightStore::F32)
            .cpu_weight_load_report()
            .to_string(),
        "cpu weight store f32: 23 BF16 held as f32, 1 BF16 held as bf16"
    );

    let f32_dir = checkpoint("F32");
    let bf16_on_f32 = load(f32_dir.path(), CpuWeightStore::Bf16);
    assert_eq!(
        bf16_on_f32.cpu_weight_load_report().to_string(),
        "cpu weight store bf16: 24 F32 held as f32; the checkpoint stores no matrix as BF16, so \
         every matrix stays f32"
    );
    let f32_on_f32 = load(f32_dir.path(), CpuWeightStore::F32);
    for text in TEXTS {
        assert_eq!(
            bf16_on_f32.encode(text).unwrap(),
            f32_on_f32.encode(text).unwrap()
        );
    }
}

#[test]
fn the_bf16_store_refuses_a_build_that_runs_the_layers_on_metal() {
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    let _guard = gpu_test_lock();

    let dir = checkpoint("BF16");
    let result = QwenModel::from_directory_with_cpu_weight_store(dir.path(), CpuWeightStore::Bf16);
    let metal_build = cfg!(all(target_os = "macos", feature = "metal-gpu"));
    if metal_build && !lattice_model_io::env_switch_enabled("LATTICE_NO_GPU") {
        match result {
            Err(InferenceError::InvalidInput(message)) => assert!(
                message.contains("LATTICE_NO_GPU") && message.contains("CpuWeightStore::F32"),
                "{message}"
            ),
            other => panic!(
                "expected the Metal refusal, got {:?}",
                other.map(|m| m.has_gpu())
            ),
        }
    } else {
        let model = result.unwrap();
        assert!(!model.has_gpu());
        assert!(matches!(&*model.weights, ModelWeights::Bf16(_)));
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[test]
fn failed_metal_command_falls_back_before_caching() {
    use ::metal::MTLCommandBufferStatus::{Error, Scheduled};

    let _guard = gpu_test_lock();
    let dir = checkpoint_with_head_dim("F32", 128);
    let model = QwenModel::from_directory(dir.path()).unwrap();
    let Some(metal) = model
        .metal
        .as_ref()
        .filter(|m| m.pass.run(|pass| pass.executes_all_layers()))
    else {
        assert!(
            std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
            "full Metal pass required"
        );
        eprintln!("[METAL_TEST_SKIP] context=qwen_command_status reason=no_full_metal_pass");
        return;
    };
    let text = TEXTS[1];
    let encode = || model.encode_identified_uncached(text).unwrap();
    assert_eq!(encode().1, QwenEmbeddingBackend::Metal);
    let cpu = load(dir.path(), CpuWeightStore::F32).encode(text).unwrap();

    // Substitute only the observed status after a successful, real dispatch.
    for status in [Error, Scheduled] {
        metal.pass.run(|pass| pass.next_status = Some(status));
        let (output, backend) = encode();
        assert!(metal.pass.run(|pass| pass.next_status.is_none()));
        assert_eq!(backend, QwenEmbeddingBackend::Cpu, "status {status:?}");
        assert_eq!(output, cpu);
    }
    assert_eq!(model.cache_size(), 0);
    metal.pass.run(|pass| pass.next_status = Some(Error));
    assert_eq!(model.encode(text).unwrap(), cpu);
    assert!(metal.pass.run(|pass| pass.next_status.is_none()));
    assert_eq!(model.cache_size(), 1);
    let before = CACHE_TEST_SERIAL_HITS.with(std::cell::Cell::get);
    assert_eq!(model.encode(text).unwrap(), cpu);
    assert_eq!(
        CACHE_TEST_SERIAL_HITS.with(std::cell::Cell::get),
        before + 1
    );
    assert_eq!(encode().1, QwenEmbeddingBackend::Metal);
}
