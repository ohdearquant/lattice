//! Which tokenizer files load without the `declared-patterns` feature.
//!
//! `fixtures/embedding_models.json` holds, for every embedding model `docs/models.md` lists, the
//! `normalizer` and `pre_tokenizer` of its `tokenizer.json`, the repository commit the file was read
//! at and its SHA-256. The `precompiled_charsmap` strings are left out.

use lattice_tokenizer::{
    GemmaBpeTokenizer, SentencePieceTokenizer, Tokenizer, WordPieceTokenizer,
    tokenizer_from_json_str,
};
use serde_json::{Value, json};
use std::path::Path;

/// A character map that turns `A` into `B`, for the files whose own map is left out.
const CHARSMAP: &str = include_str!("fixtures/charsmap_a_to_b.txt");

fn rows() -> Vec<Value> {
    let rows: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/embedding_models.json")).unwrap();
    assert!(!rows.is_empty());
    rows
}

fn text<'a>(row: &'a Value, key: &str) -> &'a str {
    row[key]
        .as_str()
        .unwrap_or_else(|| panic!("{row}: no {key}"))
}

/// Put `CHARSMAP` where a `Precompiled` step has none.
fn fill_charsmaps(value: &mut Value) {
    match value {
        Value::Object(map) => {
            if map.get("type").and_then(Value::as_str) == Some("Precompiled") {
                map.insert("precompiled_charsmap".into(), CHARSMAP.trim().into());
            }
            map.values_mut().for_each(fill_charsmaps);
        }
        Value::Array(items) => items.iter_mut().for_each(fill_charsmaps),
        _ => {}
    }
}

fn load(id: &str, tokenizer_json: &str) -> Result<Box<dyn Tokenizer>, String> {
    if id.contains("embeddinggemma") {
        GemmaBpeTokenizer::from_tokenizer_json_str(tokenizer_json)
            .map(|tokenizer| Box::new(tokenizer) as Box<dyn Tokenizer>)
    } else {
        tokenizer_from_json_str(tokenizer_json, 512)
    }
    .map_err(|error| error.to_string())
}

/// A small `tokenizer.json` of the model type `kind` with these two sections.
fn small_file(kind: &str, normalizer: Value, pre_tokenizer: Value) -> String {
    let (model, decoder) = match kind {
        "WordPiece" => (
            json!({"type": kind, "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4, "a": 5}}),
            json!({"type": "WordPiece", "prefix": "##", "cleanup": true}),
        ),
        "Unigram" | "SentencePieceUnigram" => (
            json!({"type": kind, "unk_id": 0, "byte_fallback": false,
                "vocab": [["<unk>", 0.0], ["\u{2581}", -3.0], ["A", -3.0]]}),
            json!({"type": "Metaspace", "replacement": "\u{2581}", "add_prefix_space": true}),
        ),
        "BPE" => (
            json!({"type": kind, "vocab": {"a": 0, "b": 1}, "merges": []}),
            json!({"type": "ByteLevel"}),
        ),
        "GemmaBPE" => (
            json!({"type": "BPE", "dropout": null, "unk_token": "<unk>",
                "continuing_subword_prefix": null, "end_of_word_suffix": null,
                "fuse_unk": true, "byte_fallback": true, "ignore_merges": false,
                "vocab": {"<unk>": 0, "a": 1}, "merges": []}),
            json!({"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                {"type": "ByteFallback"}, {"type": "Fuse"}]}),
        ),
        other => panic!("unknown tokenizer kind {other}"),
    };
    json!({"version": "1.0", "added_tokens": [], "normalizer": normalizer,
        "pre_tokenizer": pre_tokenizer, "post_processor": null, "decoder": decoder,
        "model": model})
    .to_string()
}

#[test]
fn every_listed_embedding_model_loads_without_declared_patterns() {
    for row in rows() {
        let mut normalizer = row["normalizer"].clone();
        fill_charsmaps(&mut normalizer);
        let id = text(&row, "id");
        let file = small_file(text(&row, "kind"), normalizer, row["pre_tokenizer"].clone());
        load(id, &file).unwrap_or_else(|error| panic!("{id}: {error}"));
    }
}

fn sequence(steps: Value) -> Value {
    json!({"type": "Sequence", "pretokenizers": steps})
}

fn split() -> Value {
    json!({"type":"Split", "pattern":{"Regex":"."}, "behavior":"Isolated", "invert":false})
}

fn refused_step(kind: &str, step: Value, name: &str) {
    let file = small_file(kind, Value::Null, step);
    let Err(error) = load("other", &file) else {
        panic!("{kind} ignored {name}");
    };
    assert!(
        error.contains("pre_tokenizer") && error.contains(name),
        "{error}"
    );
    let direct = match kind {
        "WordPiece" => WordPieceTokenizer::from_tokenizer_json_str(&file).map(|_| ()),
        _ => SentencePieceTokenizer::from_tokenizer_json_str(&file).map(|_| ()),
    };
    assert_eq!(direct.unwrap_err().to_string(), error);
}

fn undeclared_step(kind: &str) {
    let file = small_file(kind, Value::Null, Value::Null);
    load("other", &file).unwrap();
    let mut root: Value = serde_json::from_str(&file).unwrap();
    let removed = root.as_object_mut().unwrap().remove("pre_tokenizer");
    assert_eq!(removed, Some(Value::Null));
    load("other", &root.to_string()).unwrap();
}

#[test]
fn wordpiece_refuses_a_different_pre_tokenizer() {
    undeclared_step("WordPiece");
    refused_step("WordPiece", json!({"type":"Whitespace"}), "Whitespace");
    refused_step("WordPiece", split(), "Split");
    refused_step(
        "WordPiece",
        sequence(json!([{"type":"Whitespace"}, split()])),
        "Sequence[Whitespace, Split]",
    );
    refused_step("WordPiece", json!({}), "<untyped>");
}

#[test]
fn unigram_refuses_an_unknown_step_even_inside_a_sequence() {
    let space = json!({"type":"WhitespaceSplit"});
    let meta =
        json!({"type":"Metaspace","replacement":"\u{2581}","prepend_scheme":"always","split":true});
    for kind in ["Unigram", "SentencePieceUnigram"] {
        undeclared_step(kind);
        load("other", &small_file(kind, Value::Null, meta.clone())).unwrap();
        refused_step(kind, split(), "Split");
        refused_step(kind, json!({"type":"Whitespace"}), "Whitespace");
        refused_step(
            kind,
            sequence(json!([space, meta, split()])),
            "Sequence[WhitespaceSplit, Metaspace, Split]",
        );
        refused_step(
            kind,
            sequence(json!([meta, space])),
            "Sequence[Metaspace, WhitespaceSplit]",
        );
        refused_step(kind, sequence(json!([meta, {"type":"Digits"}])), "Digits");
        refused_step(kind, sequence(json!([])), "Sequence");
        refused_step(kind, sequence(json!("invalid")), "Sequence");
    }
}

#[test]
fn unigram_refuses_other_metaspace_settings() {
    for (key, value, display) in [
        ("replacement", json!("_"), "_"),
        ("add_prefix_space", json!(false), "false"),
        ("prepend_scheme", json!("first"), "first"),
        ("split", json!(false), "false"),
        ("split", json!("true"), r#""true""#),
        ("split", Value::Null, "null"),
    ] {
        let meta = json!({"type":"Metaspace", (key):value});
        let reason = format!("Metaspace{{{key}:{display}}}");
        refused_step("Unigram", meta.clone(), &reason);
        refused_step(
            "Unigram",
            sequence(json!([{"type":"WhitespaceSplit"}, meta])),
            &reason,
        );
    }
}

#[test]
fn wordpiece_rejects_conflicting_normalizers_and_keeps_default_ids() {
    let mut root: Value =
        serde_json::from_str(&small_file("WordPiece", Value::Null, Value::Null)).unwrap();
    root["model"]["vocab"]["apple"] = json!(6);
    root["model"]["vocab"]["Apple"] = json!(7);
    assert_eq!(
        root.as_object_mut().unwrap().remove("normalizer"),
        Some(Value::Null)
    );
    let initial = load("other", &root.to_string())
        .unwrap()
        .embedding_settings();
    for spec in [
        Value::Null,
        json!({"type":"BertNormalizer", "strip_accents":null, "lowercase":true}),
        json!({"type":"BertNormalizer", "clean_text":true, "handle_chinese_chars":true, "strip_accents":true, "lowercase":true}),
    ] {
        root["normalizer"] = spec;
        let tokenizer = load("other", &root.to_string()).unwrap();
        let input = tokenizer.tokenize("Apple apple Á");
        assert_eq!(&input.input_ids[..input.real_length], &[2, 6, 6, 5, 3]);
        assert_eq!(tokenizer.embedding_settings(), initial);
    }
    for (key, value, setting) in [
        ("lowercase", json!(false), "lowercase=false"),
        ("strip_accents", json!(false), "strip_accents=false"),
        ("clean_text", json!(false), "clean_text=false"),
        (
            "handle_chinese_chars",
            json!(false),
            "handle_chinese_chars=false",
        ),
        ("lowercase", json!("true"), r#"lowercase="true""#),
        ("clean_text", Value::Null, "clean_text=null"),
        ("type", json!("UnknownNormalizer"), "UnknownNormalizer"),
        ("type", Value::Null, "<untyped>"),
    ] {
        root["normalizer"] = json!({"type":"BertNormalizer","strip_accents":null});
        root["normalizer"][key] = value;
        let file = root.to_string();
        let Err(error) = load("other", &file) else {
            panic!("WordPiece ignored {setting}")
        };
        assert!(
            error.contains("normalizer") && error.contains(setting),
            "{error}"
        );
        assert_eq!(
            WordPieceTokenizer::from_tokenizer_json_str(&file)
                .unwrap_err()
                .to_string(),
            error
        );
    }
}

#[test]
fn missing_type_does_not_bypass_wordpiece_settings() {
    use lattice_tokenizer::common::{load_tokenizer_with_report, load_wordpiece_vocab};
    use std::fs;

    let dir = std::env::temp_dir().join(format!("lattice-bare-bert-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let vocab = dir.join("vocab.txt");
    fs::write(&vocab, "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\napple\nApple\n").unwrap();
    let json = dir.join("tokenizer.json");
    let load_dir = || load_tokenizer_with_report(&dir).map(|(_, r)| r.format);
    fs::write(&json, r#"{"model":{}}"#).unwrap();
    assert_eq!(load_dir().unwrap(), "wordpiece-vocab-txt");
    fs::write(
        &json,
        r#"{"model":{}, "pre_tokenizer":{"type":"Whitespace"}}"#,
    )
    .unwrap();
    let unsupported_step = load_dir();
    fs::write(
        &json,
        r#"{"model":{}, "normalizer":{"type":"BertNormalizer","lowercase":false}}"#,
    )
    .unwrap();
    let conflict = load_dir();
    let input = load_wordpiece_vocab(&dir).unwrap().tokenize("Apple");
    assert_eq!(&input.input_ids[..input.real_length], &[2, 5, 3]);
    fs::write(dir.join("merges.txt"), "a a\n").unwrap();
    fs::write(dir.join("vocab.json"), r#"{"a":0,"aa":1}"#).unwrap();
    assert_eq!(load_dir().unwrap(), "bpe-vocab-json");
    fs::remove_file(vocab).unwrap();
    fs::remove_file(dir.join("merges.txt")).unwrap();
    fs::write(dir.join("tokenizer.model"), b"\x0a\x07\x0a\x05<unk>").unwrap();
    assert_eq!(load_dir().unwrap(), "sentencepiece-model");
    fs::remove_dir_all(dir).unwrap();

    let error = conflict.unwrap_err().to_string();
    assert!(
        error.contains("lowercase=false") && error.contains("always lowercases"),
        "{error}"
    );
    assert!(
        unsupported_step
            .unwrap_err()
            .to_string()
            .contains("Whitespace")
    );
}

fn read(path: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn between<'a>(page: &'a str, start: &str, end: &str) -> &'a str {
    page.split_once(start)
        .and_then(|(_, rest)| rest.split(end).next())
        .unwrap_or_else(|| panic!("no section {start:?}"))
}

/// The cells of one column, sorted, from the rows that start with a code span.
fn column(section: &str, index: usize) -> Vec<&str> {
    let mut cells: Vec<&str> = section
        .lines()
        .filter_map(|line| line.strip_prefix("| `"))
        .map(|line| line.split('|').nth(index).unwrap().trim().trim_matches('`'))
        .collect();
    cells.sort_unstable();
    cells
}

#[test]
fn the_table_lists_the_models_the_documentation_lists() {
    let page = read("docs/models.md");
    let section = between(&page, "\n## Embeddings\n", "\n## ");
    let rows = rows();
    let mut held: Vec<&str> = rows.iter().map(|row| text(row, "id")).collect();
    held.sort_unstable();
    assert_eq!(held, column(section, 1), "docs/models.md");
    let embed = read("crates/embed/README.md");
    let mut listed = column(between(&embed, "\n## Models\n", "\n## "), 3);
    // A remote model has no local tokenizer file.
    listed.retain(|id| *id != "text-embedding-3-small");
    assert_eq!(held, listed, "crates/embed/README.md");
    // The front page groups sizes of one model in a row, with one vector width for each.
    let front = read("README.md");
    let sizes: usize = between(&front, "\n### Embeddings\n", "\n### ")
        .lines()
        .filter(|line| line.starts_with("| ") && !line.starts_with("| Model"))
        .filter(|line| !line.starts_with("| ---"))
        .map(|line| line.split('|').nth(2).unwrap().split(',').count())
        .sum();
    assert_eq!(held.len(), sizes, "README.md");
}

fn undeclared_files() -> [(&'static str, String); 2] {
    let split = json!({"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": "[0-9]{1,3}|\\s+"}, "behavior": "Isolated",
            "invert": false},
        {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}]});
    let mut replace = json!({"type": "Sequence", "normalizers": [
        {"type": "Precompiled"},
        {"type": "Replace", "pattern": {"Regex": "B{3,}"}, "content": " "}]});
    fill_charsmaps(&mut replace);
    [
        ("[0-9]{1,3}|\\\\s+", small_file("BPE", Value::Null, split)),
        ("B{3,}", small_file("Unigram", replace, Value::Null)),
    ]
}

#[cfg(not(feature = "declared-patterns"))]
#[test]
fn other_patterns_are_refused_with_the_name_of_the_feature() {
    for (pattern, file) in undeclared_files() {
        let Err(error) = load("other", &file) else {
            panic!("{pattern} must be refused");
        };
        assert!(error.contains("`declared-patterns` feature"), "{error}");
        assert!(error.contains(pattern), "{error}");
    }
}

#[cfg(feature = "declared-patterns")]
#[test]
fn other_patterns_load_with_the_feature() {
    for (pattern, file) in undeclared_files() {
        load("other", &file).unwrap_or_else(|error| panic!("{pattern}: {error}"));
    }
}

#[test]
#[ignore = "requires LATTICE_EMBEDDING_TOKENIZERS, a directory with <model name>/tokenizer.json files"]
fn the_real_tokenizer_files_load_and_match_the_table() {
    use sha2::{Digest, Sha256};

    let root = std::env::var("LATTICE_EMBEDDING_TOKENIZERS").expect("set the directory");
    for row in rows() {
        let id = text(&row, "id");
        let name = id.split('/').next_back().unwrap();
        let path = Path::new(&root).join(name).join("tokenizer.json");
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(digest, text(&row, "sha256"), "{id}");
        let file = String::from_utf8(bytes).unwrap();
        let root: Value = serde_json::from_str(&file).unwrap();
        let (mut held, mut real) = (row.clone(), root);
        fill_charsmaps(&mut held["normalizer"]);
        fill_charsmaps(&mut real["normalizer"]);
        assert_eq!(held["normalizer"], real["normalizer"], "{id}");
        assert_eq!(held["pre_tokenizer"], real["pre_tokenizer"], "{id}");
        load(id, &file).unwrap_or_else(|error| panic!("{id}: {error}"));
        println!("loaded {id}");
    }
}
