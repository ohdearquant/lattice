use super::*;
use crate::serving_provider::{self, LatticeOpenOptions, SelectedProvider, ServingEntry};
use lattice_model_qwen35::model::qwen35::{CpuWeightStore, Qwen35LoadOptions, Qwen35Model};
use lattice_model_qwen35::qwen35_checkpoint_fixture::write_checkpoint_with_tokenizer;
use serde_json::json;
use std::{fs, path::PathBuf};

pub(super) fn checkpoint() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("model");
    let mut vocab = json!({"<unk>":0, "a":1, "b":2, "c":3, "(":4, "Ċ":5, "<eos>":6});
    let letter = |i: u32| char::from(b'A' + (i % 26) as u8);
    for i in 0..255 {
        let label = if i < 26 {
            letter(i).to_string()
        } else {
            format!("{}{}", letter(i / 26 - 1), letter(i))
        };
        vocab[label] = json!(7 + i);
    }
    let rows = u16::try_from(vocab.as_object().unwrap().len()).unwrap();
    let tokenizer = json!({"model":{"type":"BPE", "vocab":vocab, "merges":[],
        "unk_token":"<unk>", "ignore_merges":true}});
    write_checkpoint_with_tokenizer(&dir, rows, &format!("{tokenizer}\n"), true).unwrap();
    fs::write(dir.join("decider_config.json"), json!({
        "temperature":1.03, "neutralize_none":false, "version":"0.8b-v1",
        "max_options":255, "max_state_tokens":32768, "schema_first":false, "isolated_levels":true
    }).to_string()).unwrap();
    (tmp, dir)
}

pub(super) fn select(dir: &Path) -> SelectedProvider<'static> {
    serving_provider::select(
        serving_provider::inspect_checkpoint(dir),
        ServingEntry::Lattice,
    )
    .unwrap()
}

pub(super) fn open(
    plan: SelectedProvider<'_>,
    cpu_weight_store: impl Into<Option<CpuWeightStore>>,
) -> Result<ServingHandle, String> {
    plan.open_lattice(
        LatticeOpenOptions {
            tokenizer_dir: None,
            max_pending: 2,
            max_resident_adapters: 0,
            max_resident_adapter_bytes: 0,
            preload_vision: false,
            restore_empty_reasoning: false,
            max_context: None,
            cpu_weight_store: cpu_weight_store.into(),
            context_window: 0,
        },
        Arc::new(Semaphore::new(2)),
    )
}

#[test]
fn one_open_shares_a_word_and_keeps_distinct_limits() {
    let (_tmp, dir) = checkpoint();
    let (load, tokenizer) = Qwen35Model::prepare_cpu_service(dir.clone()).unwrap();
    let http = tokenizer.with_max_seq_len(usize::MAX);
    let options = Qwen35LoadOptions::default().with_cpu_weight_store(CpuWeightStore::Bf16);
    let model = load(options).unwrap();
    assert!(model.weight_load_report().held_as(CpuWeightStore::Bf16) > 0);
    let (_, independent) = Qwen35Model::prepare_cpu_service(dir).unwrap();
    let word = http.token_for_id(1).unwrap();
    assert_eq!(word, "a");
    assert!(std::ptr::eq(
        word,
        model.tokenizer().token_for_id(1).unwrap()
    ));
    assert!(!std::ptr::eq(word, independent.token_for_id(1).unwrap()));
    assert_eq!(model.tokenizer().max_seq_len(), 4096);
    assert_eq!(http.max_seq_len(), usize::MAX);
}

#[test]
fn config_and_labels_are_checked_before_weights() {
    let (_tmp, dir) = checkpoint();
    let config = dir.join("decider_config.json");
    let file = dir.join("tokenizer.json");
    let valid = fs::read(&config).unwrap();
    fs::remove_file(&config).unwrap();
    fs::remove_file(&file).unwrap();
    assert!(select(&dir).prepare_decider().unwrap().1.is_none());
    fs::write(&config, "{}").unwrap();
    let error = select(&dir).prepare_decider().err().unwrap();
    assert!(error.to_string().contains("decider config"));
    fs::write(config, valid).unwrap();
    fs::write(
        file,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0},"merges":[],"unk_token":"<unk>"}}"#,
    )
    .unwrap();
    let plan = select(&dir);
    fs::write(dir.join("model.safetensors"), b"broken").unwrap();
    assert!(
        plan.prepare_decider()
            .err()
            .unwrap()
            .to_string()
            .starts_with("label table:")
    );
}

#[test]
fn the_route_raises_only_the_model_limit_for_a_larger_window() {
    let (_tmp, dir) = checkpoint();
    let config = dir.join("config.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
    value["max_position_embeddings"] = json!(8192);
    fs::write(config, value.to_string()).unwrap();
    let (plan, decider) = select(&dir).prepare_decider().unwrap();
    let model = open(plan, CpuWeightStore::F32).unwrap();
    assert_eq!(model.tokenizer().unwrap().max_seq_len(), 8192);
    assert_eq!(decider.unwrap().tokenizer.max_seq_len(), usize::MAX);
}

#[test]
fn only_the_parsed_bytes_can_finish_the_open() {
    let (_tmp, dir) = checkpoint();
    let file = dir.join("tokenizer.json");
    let original = fs::read_to_string(&file).unwrap();
    let trimmed = original.strip_suffix('\n').unwrap();
    // All three edits are still valid JSON with the same vocabulary.
    for change in [
        None,
        Some(format!("{original} ")),
        Some(trimmed.to_owned()),
        Some(format!("{trimmed} ")),
    ] {
        fs::write(&file, &original).unwrap();
        let (plan, decider) = select(&dir).prepare_decider().unwrap();
        assert!(decider.is_some());
        match change {
            None => fs::remove_file(&file).unwrap(),
            Some(text) => fs::write(&file, text).unwrap(),
        }
        let error = open(plan, CpuWeightStore::F32).err().unwrap();
        assert!(error.contains("tokenizer.json"), "{error}");
    }
    fs::write(&file, &original).unwrap();
    let (plan, _) = select(&dir).prepare_decider().unwrap();
    let replacement = dir.join("replacement");
    fs::write(&replacement, original).unwrap();
    fs::rename(replacement, file).unwrap();
    open(plan, CpuWeightStore::F32).unwrap();
}

pub(super) async fn scores(model: &ServingHandle, decider: &DeciderServing) -> Vec<u32> {
    let prepared = prepare_request(
        decider.tokenizer.as_ref(),
        &decider.labels,
        &decider.config,
        TWO_CHOICES,
    )
    .unwrap();
    let rows = prepared
        .prompt
        .rows
        .into_iter()
        .map(|row| ScoreRow {
            ids: row.ids,
            labels: prepared.label_ids[..row.nopts].to_vec(),
        })
        .collect();
    let logits = model
        .submit_score(rows, None)
        .unwrap()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(logits.iter().map(Vec::len).collect::<Vec<_>>(), [3, 2]);
    assert!(logits.iter().flatten().all(|v| v.is_finite()));
    let bits: Vec<_> = logits.into_iter().flatten().map(f32::to_bits).collect();
    assert!(bits.windows(2).any(|pair| pair[0] != pair[1]));
    bits
}

#[tokio::test]
async fn shared_cache_preserves_prompt_limits_scores_and_http_replies() {
    let (_tmp, dir) = checkpoint();
    for store in [CpuWeightStore::F32, CpuWeightStore::Bf16] {
        let old = DeciderServing::load(&dir).unwrap().unwrap();
        let baseline = open(select(&dir), store).unwrap();
        let expected = scores(&baseline, &old).await;
        let (plan, decider) = select(&dir).prepare_decider().unwrap();
        let decider = Arc::new(decider.unwrap());
        let model = open(plan, store).unwrap();
        let cpu = model.tokenizer().unwrap();
        let http = decider.tokenizer.as_ref();
        assert_eq!(
            cpu.max_seq_len(),
            baseline.tokenizer().unwrap().max_seq_len()
        );
        let long = "a".repeat(4097);
        assert_eq!(cpu.tokenize_batch(&[&long])[0].real_length, 4096);
        assert_eq!(http.tokenize_batch(&[&long])[0].real_length, 4097);

        let start = std::sync::Barrier::new(2);
        let read = |t: &dyn Tokenizer| {
            start.wait();
            for _ in 0..32 {
                assert_eq!(t.tokenize_batch(&["abca"])[0].input_ids, [1, 2, 3, 1]);
            }
        };
        std::thread::scope(|s| {
            s.spawn(|| read(cpu));
            read(http);
        });
        let spawn = || {
            let model = model.clone();
            let decider = Arc::clone(&decider);
            tokio::spawn(async move { scores(&model, &decider).await })
        };
        let first = spawn();
        let second = spawn();
        assert_eq!(first.await.unwrap(), expected);
        assert_eq!(second.await.unwrap(), expected);

        let before = post_body(router(baseline, Arc::new(old)), TWO_CHOICES).await;
        let app = router(model, decider);
        assert_eq!(before.0, StatusCode::OK, "{before:?}");
        assert_eq!(post_body(app.clone(), TWO_CHOICES).await, before);
        let (status, body) = post_body(app, &ONE_CHOICE.replace("The sky is clear.", &long)).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert!(body["detail"].as_str().unwrap().contains("context window"));
    }
}
