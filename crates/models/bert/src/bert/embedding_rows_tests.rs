use super::BertModel;
use crate::cross_encoder::CrossEncoderModel;
use lattice_inference_core::InferenceError;
use lattice_weights::test_fixtures::bert_namespace as fixture;

use fixture::{HIDDEN, INTERMEDIATE, LAYERS, Tensor, checkpoint, safetensors_bytes};

const VOCAB: &str =
    "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nblue\ngreen\ncat\ndog\nruns\nsleeps\n";

fn long_text() -> String {
    ["red", "blue", "green", "cat", "dog", "runs", "sleeps"]
        .iter()
        .cycle()
        .take(60)
        .copied()
        .collect::<Vec<_>>()
        .join(" ")
}

fn replace(tensors: &mut [Tensor], name: &str, rows: usize) {
    let tensor = tensors
        .iter_mut()
        .find(|tensor| tensor.name == name)
        .unwrap();
    *tensor = Tensor::new(name, &[rows, HIDDEN], vec![0.01; rows * HIDDEN]);
}

fn config(vocab_size: usize, max_positions: usize) -> serde_json::Value {
    serde_json::json!({
        "vocab_size": vocab_size,
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 2,
        "intermediate_size": INTERMEDIATE,
        "max_position_embeddings": max_positions,
        "type_vocab_size": 2,
        "layer_norm_eps": 1e-5,
    })
}

fn model_directory(
    tensors: &[Tensor],
    vocab: &str,
    config: &serde_json::Value,
) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("vocab.txt"), vocab).unwrap();
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    std::fs::write(
        dir.path().join("model.safetensors"),
        safetensors_bytes(tensors),
    )
    .unwrap();
    dir
}

fn refusal(dir: &tempfile::TempDir, text: &str) -> String {
    match BertModel::from_directory(dir.path()) {
        Err(InferenceError::InvalidInput(message)) => message,
        Err(other) => panic!("expected InvalidInput, got {other}"),
        Ok(model) => {
            let result = model.encode(text);
            panic!("checkpoint loaded; encode returned {result:?}")
        }
    }
}

#[test]
fn bert_loads_and_encodes_when_tables_cover_the_reachable_range() {
    let dir = model_directory(&checkpoint("", true), VOCAB, &config(12, 32));
    let model = BertModel::from_directory(dir.path()).unwrap();
    assert_eq!(model.tokenizer().max_seq_len(), 32);
    let vector = model.encode(&long_text()).unwrap();
    assert_eq!(vector.len(), HIDDEN);
    assert!(vector.iter().all(|value| value.is_finite()));
}

#[test]
fn bert_accepts_extra_position_rows() {
    let dir = model_directory(&checkpoint("", true), VOCAB, &config(12, 16));
    let model = BertModel::from_directory(dir.path()).unwrap();
    assert_eq!(model.tokenizer().max_seq_len(), 16);
    assert_eq!(model.encode(&long_text()).unwrap().len(), HIDDEN);
}

#[test]
fn bert_refuses_position_table_shorter_than_the_encode_range() {
    let dir = model_directory(&checkpoint("", true), VOCAB, &config(12, 64));
    let message = refusal(&dir, &long_text());
    assert!(message.contains("position_embeddings"), "{message}");
    assert!(
        message.contains("32 rows") && message.contains("64 positions"),
        "{message}"
    );
}

#[test]
fn bert_position_range_counts_the_padding_offset() {
    let mut offset_config = config(12, 32);
    offset_config["model_type"] = serde_json::json!("xlm-roberta");
    offset_config["pad_token_id"] = serde_json::json!(1);

    let dir = model_directory(&checkpoint("", true), VOCAB, &offset_config);
    let model = BertModel::from_directory(dir.path()).unwrap();
    assert_eq!(model.config().position_offset, 2);
    assert_eq!(model.encode(&long_text()).unwrap().len(), HIDDEN);

    let mut tensors = checkpoint("", true);
    replace(&mut tensors, "embeddings.position_embeddings.weight", 31);
    let dir = model_directory(&tensors, VOCAB, &offset_config);
    let message = refusal(&dir, &long_text());
    assert!(
        message.contains("31 rows") && message.contains("32 positions"),
        "{message}"
    );
}

fn offset_directory_with_longer_tokenizer() -> tempfile::TempDir {
    let mut cfg = config(12, 16);
    cfg["model_type"] = serde_json::json!("xlm-roberta");
    cfg["pad_token_id"] = serde_json::json!(1);
    let mut tensors = checkpoint("", true);
    replace(&mut tensors, "embeddings.position_embeddings.weight", 16);
    let dir = model_directory(&tensors, VOCAB, &cfg);
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"model_max_length":16}"#,
    )
    .unwrap();
    dir
}

#[test]
fn offset_window_scalar_matches_packed() {
    let dir = offset_directory_with_longer_tokenizer();
    let model = BertModel::from_directory(dir.path()).unwrap();
    let text = "red ".repeat(13);
    assert_eq!(model.config().max_positions(), 14);
    assert_eq!(model.tokenizer().tokenize(&text).real_length, 15);
    let packed = model.encode_batch_packed(&[&text, "blue"]).unwrap();
    let scalar = model.encode(&text).unwrap();
    assert_eq!(packed.len(), 2);
    assert_eq!(packed[0].len(), HIDDEN);
    assert_eq!(scalar.len(), HIDDEN);
    for (&a, &b) in scalar.iter().zip(&packed[0]) {
        approx::assert_abs_diff_eq!(a, b, epsilon = 1e-4);
    }
}

#[test]
fn offset_window_cross_encoder_uses_the_same_prefix_with_and_without_a_hook() {
    let dir = offset_directory_with_longer_tokenizer();
    let model = CrossEncoderModel::from_directory(dir.path()).unwrap();
    let doc = "blue ".repeat(11);
    let longer = format!("{doc}green");
    let tokenizer = model.bert().tokenizer();
    let first = tokenizer.tokenize_pair("red", &doc);
    let second = tokenizer.tokenize_pair("red", &longer);
    let cap = model.bert().config().max_positions();
    assert_eq!(cap, 14);
    assert_eq!((first.real_length, second.real_length), (15, 16));
    assert_eq!(first.input_ids[..cap], second.input_ids[..cap]);
    assert_ne!(first.input_ids[cap], second.input_ids[cap]);
    let score = model.score("red", &doc);
    let hooked = model
        .score_with_hook("red", &longer, &super::NoopLoraHook)
        .unwrap();
    assert!(score.is_finite());
    assert_eq!(score.to_bits(), hooked.to_bits());
}

#[test]
fn bert_refuses_word_table_shorter_than_the_tokenizer_vocabulary() {
    let vocab = format!("{VOCAB}extra\n");
    let dir = model_directory(&checkpoint("", true), &vocab, &config(12, 32));
    let message = refusal(&dir, "extra");
    assert!(message.contains("word_embeddings"), "{message}");
    assert!(
        message.contains("12 rows") && message.contains("13 ids"),
        "{message}"
    );
}

#[test]
fn bert_refuses_an_empty_token_type_table() {
    let mut tensors = checkpoint("", true);
    replace(&mut tensors, "embeddings.token_type_embeddings.weight", 0);
    let dir = model_directory(&tensors, VOCAB, &config(12, 32));
    let message = refusal(&dir, "red cat");
    assert!(message.contains("token_type_embeddings"), "{message}");
}

#[test]
fn cross_encoder_refuses_a_single_row_token_type_table() {
    let mut tensors = checkpoint("", true);
    replace(&mut tensors, "embeddings.token_type_embeddings.weight", 1);
    let dir = model_directory(&tensors, VOCAB, &config(12, 32));
    match CrossEncoderModel::from_directory(dir.path()) {
        Err(InferenceError::UnsupportedModel(message)) => {
            assert!(message.contains("token_type_embeddings"), "{message}");
            assert!(message.contains("found 1"), "{message}");
        }
        Err(other) => panic!("expected UnsupportedModel, got {other}"),
        Ok(model) => {
            let score = model.score("red cat", "blue dog");
            panic!("cross-encoder loaded; score returned {score}")
        }
    }
}
