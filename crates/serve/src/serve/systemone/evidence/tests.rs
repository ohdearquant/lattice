use super::super::tests::TWO_CHOICES;
use super::*;
use crate::serve::lora::{AdapterControlResult, LoraSelection};
use crate::serving_runtime::ServingRuntime;
use crate::serving_worker::AdapterCommand;
use lattice_inference::forward::metal_qwen35::ChatMessage;
use lattice_inference::generation::GenerateConfig;
use lattice_inference::measurement::gpu_test_lock;
use std::fs;

const CONFIG: &str = r#"{
        "temperature": 1.03,
        "temperature_schema_first": 1.03,
        "neutralize_none": false,
        "version": "0.8b-v1",
        "base": "Qwen/Qwen3.5-0.8B-Base",
        "max_options": 255,
        "max_state_tokens": 32768,
        "schema_first": false,
        "schema_first_trained": true,
        "isolated_levels": true,
        "recipe": "scripts/train.sh full (single run)",
        "release_date": "2026-09-19"
    }"#;

fn tiny(dir: &Path, last: u16) {
    use serde_json::json;
    let config = json!({
        "model_type": "qwen3_5_text", "num_hidden_layers": 1, "hidden_size": 64,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "intermediate_size": 128, "max_position_embeddings": 512, "vocab_size": 1024,
        "tie_word_embeddings": true, "layer_types": ["full_attention"],
        "full_attention_interval": 1, "partial_rotary_factor": 0.25,
        "linear_num_key_heads": 4, "linear_num_value_heads": 4,
        "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
        "eos_token_id": 1023
    });
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    fs::write(dir.join("decider_config.json"), CONFIG).unwrap();
    let mut vocab = serde_json::Map::new();
    let mut merges = Vec::new();
    for c in "Ċ(ABCDEFGHIJKLMNOPQRSTUVWXYZ".chars() {
        vocab.insert(c.to_string(), json!(vocab.len()));
    }
    for a in 'A'..='Z' {
        for b in 'A'..='Z' {
            vocab.insert(format!("{a}{b}"), json!(vocab.len()));
            merges.push(format!("{a} {b}"));
        }
    }
    let tokenizer = json!({
        "version":"1.0", "truncation":null, "padding":null, "added_tokens":[],
        "normalizer":null, "post_processor":null,
        "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},
        "model":{"type":"BPE","vocab":vocab,"merges":merges}
    });
    fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    let mut header = json!({});
    let mut bytes = Vec::new();
    for (key, shape) in [
        ("embed_tokens", vec![1024, 64]),
        ("norm", vec![64]),
        ("layers.0.input_layernorm", vec![64]),
        ("layers.0.post_attention_layernorm", vec![64]),
        ("layers.0.mlp.gate_proj", vec![128, 64]),
        ("layers.0.mlp.up_proj", vec![128, 64]),
        ("layers.0.mlp.down_proj", vec![64, 128]),
        ("layers.0.self_attn.q_proj", vec![128, 64]),
        ("layers.0.self_attn.k_proj", vec![32, 64]),
        ("layers.0.self_attn.v_proj", vec![32, 64]),
        ("layers.0.self_attn.o_proj", vec![64, 64]),
        ("layers.0.self_attn.q_norm", vec![16]),
        ("layers.0.self_attn.k_norm", vec![16]),
    ] {
        let start = bytes.len();
        bytes.resize(start + shape.iter().product::<usize>() * 2, 0u8);
        header[format!("model.{key}.weight")] = json!({
            "shape": shape, "dtype":"BF16", "data_offsets":[start, bytes.len()]
        });
    }
    let offset = bytes.len() - 2;
    bytes[offset..].copy_from_slice(&last.to_le_bytes());
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.extend(bytes);
    fs::write(dir.join("model.safetensors"), file).unwrap();
}

fn staged(dir: &Path) -> (LoadRecord, Vec<f32>) {
    let mut inputs = Inputs::default();
    let tokenizer =
        BpeTokenizer::from_tokenizer_json_recording(&dir.join("tokenizer.json"), &mut |b| {
            inputs.tokenizer(b)
        })
        .unwrap()
        .with_max_seq_len(usize::MAX);
    let text = fs::read_to_string(dir.join("decider_config.json")).unwrap();
    let config = parse_decider_config(&text).unwrap();
    let labels = resolve_labels(&tokenizer, config.max_options).unwrap();
    use crate::serving_provider::providers::qwen::worker::{record_upload, stage_safetensors};
    let model = stage_safetensors(dir, 512, Some(&mut inputs)).unwrap();
    record_upload(&mut inputs, &model).unwrap();
    let scores = model
        .score_option_letters_batched(&[2, 3, 4], &labels.ids[..3])
        .unwrap();
    let load = inputs
        .finish(text.as_bytes(), &labels, 512, 512, &Index::default())
        .unwrap();
    (load, scores.logits)
}

#[test]
fn incomplete_upload_invalidates_prior_observation() {
    let mut inputs = Inputs::default();
    for (seen, expected) in [(1, Some(0)), (1, Some(2)), (0, Some(0)), (1, None)] {
        inputs
            .upload(|observe| {
                observe(&[1.0]);
                Some(1)
            })
            .unwrap();
        assert!(inputs.weights.is_some());
        let result = inputs.upload(|observe| {
            for _ in 0..seen {
                observe(&[1.0]);
            }
            expected
        });
        assert!(result.is_err(), "seen {seen}, expected {expected:?}");
        assert!(inputs.weights.is_none());
    }
}

#[test]
fn equal_scores_keep_distinct_owned_weights() {
    let a = tempfile::tempdir().unwrap();
    let b = tempfile::tempdir().unwrap();
    tiny(a.path(), 0);
    tiny(b.path(), 0x3f80);
    let (first, x) = staged(a.path());
    let (again, _) = staged(a.path());
    let (other, y) = staged(b.path());
    assert_eq!(first.tensors, 13);
    assert_eq!(first.decider_config_sha256, digest(CONFIG.as_bytes()));
    assert_eq!(first.decider_config_sha256, other.decider_config_sha256);
    assert_eq!(first.settings_sha256, other.settings_sha256);
    assert_eq!(first.weights_sha256, again.weights_sha256);
    assert_ne!(first.load_id, again.load_id);
    assert_ne!(first.load_id, other.load_id);
    assert_eq!(x, vec![0.0; 3]);
    assert_eq!(x, y);
    assert_ne!(
        first.weights_sha256, other.weights_sha256,
        "distinct upload bytes"
    );
    let n = fs::read(a.path().join("model.safetensors")).unwrap();
    let start = 8 + u64::from_le_bytes(n[..8].try_into().unwrap()) as usize;
    let mut expected = vec![0; (n.len() - start) * 2];
    assert_eq!(first.weights_sha256, digest(&expected));
    let last = expected.len() - 4;
    expected[last..].copy_from_slice(&1_f32.to_le_bytes());
    assert_eq!(other.weights_sha256, digest(&expected));
}

#[test]
fn recorder_reads_the_published_selection_and_logit_bits() {
    let index = Index::default();
    let mut recording = Recording {
        index: Arc::clone(&index),
        load_id: [1; 16],
        request_sha256: [2; 32],
        draft_revision: "r2".into(),
        rows: Vec::with_capacity(2),
    };
    let selected = [LoraSelection {
        id: 17,
        scale: 0.375,
    }];
    index.write().unwrap().applied = selected.to_vec();
    let values = [1.0, -0.0, f32::from_bits(1), -1.25];
    recording.row(0, &values);
    index.write().unwrap().applied.clear();
    recording.row(1, &values);
    let a = &recording.rows[0];
    let b = &recording.rows[1];
    assert_eq!(a.applied, selection(&selected));
    assert!(b.applied.is_empty());
    assert_eq!(b.call_row, 1);
    let json = serde_json::to_value(a).unwrap();
    assert_eq!(json["draft_revision"], "r2");
    assert_eq!(json["applied"][0]["scale_bits"], 0.375_f32.to_bits());
    assert_eq!(
        a.logits_sha256,
        digest(
            &values
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        )
    );
    assert_eq!(a.logits_sha256, b.logits_sha256);
    assert_ne!(a.logits_sha256, digest(&[0; 16]));
    assert_ne!(
        selection(&[LoraSelection {
            id: 17,
            scale: f32::from_bits(0.375_f32.to_bits() + 1)
        }]),
        a.applied
    );
    let mut data = Sha256::new();
    let crossing: Vec<f32> = (0..2051).map(|i| i as f32 - 32.5).collect();
    floats(&mut data, &crossing);
    let actual: Hash = data.finalize().into();
    assert_eq!(
        actual,
        digest(
            &crossing
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        )
    );
}

#[test]
#[ignore = "requires the local 0.8B decider and a Metal device"]
fn base_scores_refuse_adapter_claims_after_generation() {
    let _gpu = gpu_test_lock();
    let path = std::env::var_os("LATTICE_MODEL_DIR").expect("local decider directory");
    let dir = Path::new(&path);
    let request = digest(TWO_CHOICES.as_bytes());
    let mut worker = Worker::load(dir, 1024, true).unwrap();
    let load = worker.load_record().unwrap();
    assert!(load.applied.is_empty());
    assert_eq!(load.tensors, 320);
    let load_id = load.load_id;
    assert!(worker.score(TWO_CHOICES, [0; 32], "r1").is_err());
    assert!(worker.score(TWO_CHOICES, request, " ").is_err());
    let first = worker.score(TWO_CHOICES, request, "r1").unwrap();
    let rows = first.check(&[]).unwrap();
    assert_eq!(rows.len(), 2);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!((row.request_row, row.call_row), (i, 0));
        assert_eq!((row.load_id, row.request_sha256), (load_id, request));
        assert_eq!(row.draft_revision.as_ref(), "r1");
        assert!(row.applied.is_empty());
    }

    let rank = 4;
    let command = AdapterCommand::Load {
        name: "zero".into(),
        path: "zero.safetensors".into(),
        descriptor: Box::new(lattice_fann::lora::LoraDescriptor {
            rank,
            alpha: 8.0,
            target_modules: vec!["down_proj".into()],
            dtype: "f32".into(),
        }),
        layers: vec![lattice_lora::LoraLayerData {
            layer_idx: 0,
            module: "down_proj".into(),
            rank,
            d_in: 3584,
            d_out: 1024,
            a: vec![0.0; rank * 3584],
            b: vec![0.0; rank * 1024],
        }],
    };
    let AdapterControlResult::Loaded(adapter) = worker.runtime.control(command).unwrap() else {
        panic!("adapter load required");
    };
    let selected = [LoraSelection {
        id: adapter.id,
        scale: 0.375,
    }];
    let mut cfg = GenerateConfig::default();
    cfg.max_new_tokens = 1;
    cfg.temperature = 0.0;
    cfg.enable_thinking = false;
    let output = worker
        .runtime
        .generate(
            &[ChatMessage::user("Blue".to_owned())],
            &cfg,
            &selected,
            false,
            false,
            &mut |_, _| true,
            &mut || false,
        )
        .unwrap();
    assert!(output.prompt_tokens > 0);
    assert!(!output.token_ids.is_empty());
    assert_eq!(applied(&worker.index), selection(&selected));

    let second = worker.score(TWO_CHOICES, request, "r2").unwrap();
    assert!(applied(&worker.index).is_empty());
    let restored = second.check(&[]).unwrap();
    assert_eq!(restored.len(), rows.len());
    for (a, b) in rows.iter().zip(restored) {
        assert_eq!(a.logits_sha256, b.logits_sha256);
        assert_eq!(a.load_id, b.load_id);
        assert_eq!(b.draft_revision.as_ref(), "r2");
        assert!(b.applied.is_empty());
    }
    assert_eq!(first.response, second.response);
    assert!(
        second.check(&selected).is_err(),
        "restored base accepted an adapter label"
    );
    assert!(
        first.check(&selected).is_err(),
        "initial base accepted an adapter label"
    );
    let mut mixed = second;
    mixed.rows[1].applied = selection(&selected);
    assert!(mixed.check(&[]).is_err());
    mixed.rows[0].applied = selection(&selected);
    assert!(mixed.check(&selected).is_ok());
    let changed = [LoraSelection {
        id: adapter.id,
        scale: 0.5,
    }];
    assert!(mixed.check(&changed).is_err());
    drop(worker);

    let mut off = Worker::load(dir, 1024, false).unwrap();
    assert!(off.load_record().is_none());
    let plain = off.score(TWO_CHOICES, request, "r2").unwrap();
    assert!(plain.check(&[]).is_err());
    assert_eq!(plain.response, first.response);
}

#[test]
fn every_staged_weight_byte_matches_the_original_sha256() {
    fn reference(bytes: &[u8]) -> Hash {
        use sha2::{Digest, Sha256};
        Sha256::digest(bytes).into()
    }

    fn observed(values: &[f32]) -> Hash {
        let mut inputs = Inputs::default();
        inputs
            .upload(|visit| {
                visit(&values[..1025]);
                visit(&values[1025..1026]);
                visit(&values[1026..]);
                Some(3)
            })
            .unwrap();
        let (hash, count, _) = inputs.weights.unwrap();
        assert_eq!(count, 3);
        hash
    }

    let mut words: Vec<_> = (0..1027).map(|i| i as f32 - 19.25).collect();
    words[1024] = -0.0;
    words[1025] = f32::from_bits(1);
    words[1026] = 0.0;
    let mut bytes: Vec<_> = words.iter().copied().flat_map(f32::to_le_bytes).collect();
    let original = reference(&bytes);
    assert_eq!(observed(&words), original);
    for offset in 0..bytes.len() {
        let i = offset / 4;
        let old = words[i];
        words[i] = f32::from_bits(old.to_bits() ^ (1 << (8 * (offset % 4))));
        bytes[offset] ^= 1;
        let actual = observed(&words);
        assert_eq!(actual, reference(&bytes), "staged byte {offset}");
        assert_ne!(actual, original, "unchanged at staged byte {offset}");
        words[i] = old;
        bytes[offset] ^= 1;
    }
}
