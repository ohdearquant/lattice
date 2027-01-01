use super::BertModel;
use lattice_tokenizer::common::{
    load_tokenizer_capped_by_config_with_report, load_wordpiece_vocab,
};
use lattice_tokenizer::wordpiece::WordPieceTokenizer;
use lattice_weights::consumed::WeightDigestMode;
use lattice_weights::test_fixtures::bert_namespace::{
    HIDDEN, INTERMEDIATE, LAYERS, checkpoint, safetensors_bytes,
};
use std::path::Path;

const VOCAB: &str =
    "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nblue\ngreen\ncat\ndog\nruns\nsleeps\n";
/// The same tokens with `red` and `blue` swapped, so the two files disagree.
const CONFLICTING_TOKENIZER_JSON: &str = r#"{"model":{"type":"WordPiece","vocab":{"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"[MASK]":4,"blue":5,"red":6,"green":7,"cat":8,"dog":9,"runs":10,"sleeps":11}}}"#;
const TEXT: &str = "red cat";

fn write_model(dir: &Path) {
    std::fs::create_dir(dir).unwrap();
    std::fs::write(dir.join("vocab.txt"), VOCAB).unwrap();
    std::fs::write(dir.join("tokenizer.json"), CONFLICTING_TOKENIZER_JSON).unwrap();
    let config = serde_json::json!({
        "vocab_size": 12,
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 2,
        "intermediate_size": INTERMEDIATE,
        "max_position_embeddings": 32,
        "type_vocab_size": 2,
        "layer_norm_eps": 1e-5,
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    std::fs::write(
        dir.join("model.safetensors"),
        safetensors_bytes(&checkpoint("", true)),
    )
    .unwrap();
}

fn vocab_ids() -> Vec<u32> {
    let input = WordPieceTokenizer::from_str(VOCAB).unwrap().tokenize(TEXT);
    input.input_ids[..input.real_length].to_vec()
}

fn ids(model: &BertModel) -> Vec<u32> {
    let input = model.tokenizer().tokenize(TEXT);
    input.input_ids[..input.real_length].to_vec()
}

#[test]
fn managed_vocab_directory_reads_the_pinned_vocab_not_tokenizer_json() {
    let root = tempfile::tempdir().unwrap();
    for name in ["bge-small-en-v1.5", "all-minilm-l6-v2"] {
        let dir = root.path().join(name);
        write_model(&dir);

        let direct = BertModel::from_directory(&dir).unwrap();
        assert_ne!(ids(&direct), vocab_ids(), "{name}: fixture must conflict");

        let managed = BertModel::from_managed_directory(&dir).unwrap();
        assert_eq!(ids(&managed), vocab_ids(), "{name}");
    }
}

#[test]
fn managed_vocab_directory_report_names_only_the_pinned_vocab() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("bge-small-en-v1.5");
    write_model(&dir);

    let direct =
        BertModel::from_directory_with_digest_mode(&dir, WeightDigestMode::Header, &mut |_| {})
            .unwrap();
    assert_eq!(
        direct.load_report().unwrap().tokenizer_format(),
        "wordpiece-json"
    );

    let managed = BertModel::from_managed_directory_with_digest_mode(
        &dir,
        WeightDigestMode::Header,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(ids(&managed), vocab_ids());
    let report = managed.load_report().unwrap();
    assert_eq!(report.tokenizer_format(), "wordpiece-vocab-txt");
    let names: Vec<&str> = report
        .tokenizer()
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    assert!(
        names.iter().any(|name| name.ends_with("/vocab.txt")),
        "{names:?}"
    );
    assert!(
        !names.iter().any(|name| name.ends_with("/tokenizer.json")),
        "{names:?}"
    );
}

#[test]
fn managed_directory_takes_the_length_cap_from_config_alone() {
    let root = tempfile::tempdir().unwrap();
    for name in ["bge-small-en-v1.5", "multilingual-e5-small"] {
        let dir = root.path().join(name);
        write_model(&dir);
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"model_max_length": 8}"#,
        )
        .unwrap();

        let direct = BertModel::from_directory(&dir).unwrap();
        assert_eq!(direct.tokenizer().max_seq_len(), 8, "{name}");

        let managed = BertModel::from_managed_directory(&dir).unwrap();
        assert_eq!(managed.tokenizer().max_seq_len(), 32, "{name}");

        let reported = BertModel::from_managed_directory_with_digest_mode(
            &dir,
            WeightDigestMode::Header,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(reported.tokenizer().max_seq_len(), 32, "{name}");
        let names: Vec<&str> = reported
            .load_report()
            .unwrap()
            .tokenizer()
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert!(
            !names
                .iter()
                .any(|name| name.ends_with("/tokenizer_config.json")),
            "{name}: {names:?}"
        );
    }
}

#[test]
fn config_capped_tokenizer_without_config_uses_the_default_cap() {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("vocab.txt"), VOCAB).unwrap();
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        r#"{"model_max_length": 8}"#,
    )
    .unwrap();

    assert_eq!(load_wordpiece_vocab(root.path()).unwrap().max_seq_len(), 8);
    for wordpiece_vocab_only in [true, false] {
        let (tokenizer, report) =
            load_tokenizer_capped_by_config_with_report(root.path(), wordpiece_vocab_only).unwrap();
        assert_eq!(tokenizer.max_seq_len(), 512);
        let names: Vec<&str> = report
            .inputs
            .iter()
            .map(|input| input.logical_identifier.as_str())
            .collect();
        assert_eq!(names, ["vocab.txt"]);
    }
}

#[test]
fn config_rewritten_during_load_reports_the_bytes_the_tokenizer_read() {
    let root = tempfile::tempdir().unwrap();
    for managed in [false, true] {
        let dir = root.path().join(format!("bge-small-en-v1.5-{managed}"));
        write_model(&dir);
        let original = std::fs::read(dir.join("config.json")).unwrap();
        let mut config = serde_json::from_slice::<serde_json::Value>(&original).unwrap();
        config["architectures"] = serde_json::json!(["BertModel"]);
        let rewritten = config.to_string();
        assert_ne!(rewritten.as_bytes(), original.as_slice());

        let config_path = dir.join("config.json");
        let mut observe = |request: lattice_weights::consumed::DigestRequest| {
            if request.logical_identifier == "model.safetensors" {
                std::fs::write(&config_path, &rewritten).unwrap();
            }
        };
        let model = if managed {
            BertModel::from_managed_directory_with_digest_mode(
                &dir,
                WeightDigestMode::Full,
                &mut observe,
            )
        } else {
            BertModel::from_directory_with_digest_mode(&dir, WeightDigestMode::Full, &mut observe)
        }
        .unwrap();
        assert_eq!(
            std::fs::read(&config_path).unwrap(),
            rewritten.as_bytes(),
            "managed={managed}: the file must have changed during the load"
        );

        let report = model.load_report().unwrap();
        let (_, tokenizer_read) = report
            .tokenizer()
            .iter()
            .find(|(name, _)| name.ends_with("/config.json"))
            .expect("the tokenizer's length lookup reads config.json");
        assert_eq!(report.config(), tokenizer_read, "managed={managed}");
        assert_eq!(
            report.config().size(),
            original.len() as u64,
            "managed={managed}"
        );
    }
}

/// `tokenizer.json` is a FIFO: its writer is let in only once the load has opened it, so the
/// config is always back after the load began and before its length lookup.
#[cfg(unix)]
#[test]
fn config_that_appears_during_load_is_reported() {
    let root = tempfile::tempdir().unwrap();
    for managed in [false, true] {
        let dir = root.path().join(format!("bge-small-en-v1.5-{managed}"));
        write_model(&dir);
        let load = || {
            let mut requests = Vec::new();
            let mut observe = |request: lattice_weights::consumed::DigestRequest| {
                requests.push(request.logical_identifier.clone());
            };
            let model = if managed {
                BertModel::from_managed_directory_with_digest_mode(
                    &dir,
                    WeightDigestMode::Full,
                    &mut observe,
                )
            } else {
                BertModel::from_directory_with_digest_mode(
                    &dir,
                    WeightDigestMode::Full,
                    &mut observe,
                )
            }
            .unwrap();
            (model, requests)
        };
        let (expected, expected_requests) = load();

        let tokenizer_path = dir.join("tokenizer.json");
        let tokenizer = std::fs::read(&tokenizer_path).unwrap();
        std::fs::remove_file(&tokenizer_path).unwrap();
        let status = std::process::Command::new("mkfifo")
            .arg(&tokenizer_path)
            .status()
            .expect("run mkfifo");
        assert!(status.success(), "mkfifo must succeed to set up this test");
        let (config, aside) = (dir.join("config.json"), dir.join("config.aside"));
        std::fs::rename(&config, &aside).unwrap();
        let writer = std::thread::spawn(move || {
            let mut pipe = std::fs::OpenOptions::new()
                .write(true)
                .open(tokenizer_path)
                .unwrap();
            std::fs::rename(aside, config).unwrap();
            std::io::Write::write_all(&mut pipe, &tokenizer).unwrap();
        });
        let (model, requests) = load();
        writer.join().unwrap();

        assert_eq!(
            model.tokenizer().max_seq_len(),
            expected.tokenizer().max_seq_len(),
            "managed={managed}"
        );
        let expected = expected.load_report().unwrap();
        let report = model
            .load_report()
            .expect("the load read config.json, so it must report it");
        assert_eq!(report.config(), expected.config(), "managed={managed}");
        assert_eq!(
            report.tokenizer(),
            expected.tokenizer(),
            "managed={managed}"
        );
        assert_eq!(requests, expected_requests, "managed={managed}");
    }
}

#[test]
fn other_directories_keep_tokenizer_json_priority() {
    let root = tempfile::tempdir().unwrap();
    for name in ["local-bert", "multilingual-e5-small"] {
        let dir = root.path().join(name);
        write_model(&dir);
        let direct = BertModel::from_directory(&dir).unwrap();
        let managed = BertModel::from_managed_directory(&dir).unwrap();
        assert_eq!(ids(&managed), ids(&direct), "{name}");
        assert_ne!(ids(&managed), vocab_ids(), "{name}");
    }
}
