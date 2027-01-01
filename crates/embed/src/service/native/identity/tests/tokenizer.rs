use super::*;

#[test]
fn competing_vocabularies_report_only_the_selected_inputs_in_order() {
    use lattice_tokenizer::common::{load_tokenizer_with_report, load_wordpiece_vocab_with_report};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    std::fs::write(
        path.join("vocab.txt"),
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\n",
    )
    .unwrap();
    std::fs::write(
        path.join("vocab.json"),
        r#"{"[PAD]":0,"[UNK]":1,"hello":2}"#,
    )
    .unwrap();
    std::fs::write(path.join("merges.txt"), "#version: 0.2\n").unwrap();
    let length = "tokenizer_config.json";
    std::fs::write(path.join(length), r#"{"model_max_length":8}"#).unwrap();
    let (_, bpe) = load_tokenizer_with_report(path).unwrap();
    std::fs::write(path.join("tokenizer.json"), Inputs::new(false, 0).tokenizer).unwrap();
    let (_, auto) = load_tokenizer_with_report(path).unwrap();
    let (tokenizer, pinned) = load_wordpiece_vocab_with_report(path).unwrap();
    assert_eq!(tokenizer.max_seq_len(), 8);
    for (report, format, files) in [
        (
            bpe,
            "bpe-vocab-json",
            &[length, "vocab.json", "merges.txt"][..],
        ),
        (auto, "wordpiece-json", &["tokenizer.json", length][..]),
        (pinned, "wordpiece-vocab-txt", &[length, "vocab.txt"][..]),
    ] {
        assert_eq!(report.format, format);
        let names: Vec<_> = report
            .inputs
            .iter()
            .map(|i| i.logical_identifier.as_str())
            .collect();
        assert_eq!(names, files);
        let keys: Vec<_> = report.settings.iter().map(|(k, _)| k.as_str()).collect();
        if format.starts_with("wordpiece") {
            assert_eq!(
                &keys[..4],
                [
                    "max_seq_len",
                    "max_input_chars_per_word",
                    "vocab_size",
                    "program"
                ]
            );
        } else {
            assert_eq!(&keys[..3], ["max_seq_len", "vocab_size", "program"]);
        }
    }
}

/// A SentencePiece `ModelProto` whose `pieces` (field 1) each hold
/// `piece` (field 1), `score` (field 2, float) and `type` (field 3).
fn sentencepiece_bytes() -> Vec<u8> {
    const PIECES_TAG: u8 = (1 << 3) | 2;
    const PIECE_TAG: u8 = (1 << 3) | 2;
    const SCORE_TAG: u8 = (2 << 3) | 5;
    const TYPE_TAG: u8 = 3 << 3;
    const NORMAL: u8 = 1;
    const UNKNOWN: u8 = 2;
    const CONTROL: u8 = 3;
    let mut bytes = Vec::new();
    for (piece, kind) in [
        ("<pad>", CONTROL),
        ("<unk>", UNKNOWN),
        ("<s>", CONTROL),
        ("</s>", CONTROL),
        ("▁hello", NORMAL),
    ] {
        let mut message = vec![PIECE_TAG, piece.len() as u8];
        message.extend_from_slice(piece.as_bytes());
        message.push(SCORE_TAG);
        message.extend_from_slice(&0.0f32.to_le_bytes());
        message.extend_from_slice(&[TYPE_TAG, kind]);
        bytes.extend_from_slice(&[PIECES_TAG, message.len() as u8]);
        bytes.extend(message);
    }
    bytes
}

#[tokio::test]
async fn every_selected_tokenizer_route_reports_its_exact_consumed_bytes() {
    let vocab = br#"{"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"hello":4}"#.to_vec();
    let plain = b"[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\n".to_vec();
    let wp = Inputs::new(false, 0).tokenizer;
    let bpe=br#"{"model":{"type":"BPE","vocab":{"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"hello":4},"merges":[]}}"#.to_vec();
    let unigram=br#"{"model":{"type":"Unigram","unk_id":1,"vocab":[["<pad>",0],["<unk>",0],["<s>",0],["</s>",0],["hello",0]]}}"#.to_vec();
    let alias = String::from_utf8(unigram.clone())
        .unwrap()
        .replace("Unigram", "SentencePieceUnigram")
        .into_bytes();
    let missing_type = br#"{"model":{}}"#.to_vec();
    type TokenizerInputFiles = Vec<(&'static str, Vec<u8>)>;
    type TokenizerCase = (&'static str, TokenizerInputFiles);
    let cases: Vec<TokenizerCase> = vec![
        ("wordpiece-json", vec![("tokenizer.json", wp)]),
        ("bpe-json", vec![("tokenizer.json", bpe)]),
        ("sentencepiece-json", vec![("tokenizer.json", unigram)]),
        ("sentencepiece-json", vec![("tokenizer.json", alias)]),
        (
            "bpe-vocab-json",
            vec![
                ("vocab.json", vocab),
                ("merges.txt", b"#version: 0.2\n".to_vec()),
            ],
        ),
        (
            "bpe-vocab-txt",
            vec![
                ("vocab.txt", plain.clone()),
                ("merges.txt", b"#version: 0.2\n".to_vec()),
            ],
        ),
        ("wordpiece-vocab-txt", vec![("vocab.txt", plain.clone())]),
        (
            "sentencepiece-model",
            vec![("tokenizer.model", sentencepiece_bytes())],
        ),
        (
            "wordpiece-vocab-txt",
            vec![("tokenizer.json", missing_type), ("vocab.txt", plain)],
        ),
    ];
    for (format, files) in cases {
        let dir = tempfile::tempdir().unwrap();
        let inputs = Inputs::new(false, 0);
        inputs.write(dir.path());
        std::fs::remove_file(dir.path().join("tokenizer.json")).unwrap();
        for (name, bytes) in &files {
            std::fs::write(dir.path().join(name), bytes).unwrap();
        }
        let mut reads = Vec::new();
        if let Some((_, bytes)) = files.iter().find(|(name, _)| *name == "tokenizer.json") {
            reads.push(("tokenizer.json".into(), bytes.clone()));
            reads.push(("tokenizer_config.json".into(), inputs.cap.clone()));
            if format == "wordpiece-vocab-txt" {
                reads.push(("tokenizer_config.json".into(), inputs.cap.clone()));
            }
        } else {
            reads.push(("tokenizer_config.json".into(), inputs.cap.clone()));
        }
        reads.extend(
            files
                .iter()
                .filter(|(name, _)| *name != "tokenizer.json")
                .map(|(name, bytes)| (name.to_string(), bytes.clone())),
        );
        let service = NativeEmbeddingService::with_bge_small_directory(dir.path());
        let output = result(&service, EmbeddingRole::Generic).await;
        assert_eq!(
            known(&output.identity),
            inputs.expected(IdentityMode::Full, format, &reads),
            "{format}"
        );
        let LoadedModel::Bert { model, .. } = service.model.get().unwrap().as_ref().unwrap() else {
            panic!("BERT required")
        };
        assert_eq!(model.load_report().unwrap().tokenizer_format(), format);
        assert_report(model, &inputs, IdentityMode::Full, &reads);
        if let [("tokenizer.json", json)] = files.as_slice() {
            let bytes = Inputs {
                tokenizer: json.clone(),
                ..inputs
            };
            let model = byte_model(&bytes, &mut Vec::new());
            let consumed = &reads[..1];
            assert_report(&model, &bytes, IdentityMode::Full, consumed);
            assert_eq!(
                known(&identify_bytes(&model).unwrap()),
                bytes.expected_for_family(
                    IdentityMode::Full,
                    format,
                    consumed,
                    expected_tokenizer_policy(format),
                    ExpectedFamily::Bytes,
                ),
                "{format} from bytes"
            );
        }
    }
}

#[test]
fn bpe_version_and_ignore_merges_change_embedding_identity() {
    let dir = tempfile::tempdir().unwrap();
    let mut inputs = Inputs::new(false, 0);
    inputs.tokenizer = br#"{"model":{"type":"BPE","vocab":{"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"a":4,"ab":5},"merges":[],"ignore_merges":true}}"#.to_vec();
    inputs.write(dir.path());
    let model = BertModel::from_directory_with_report(dir.path()).unwrap();
    let current = descriptor(&model, IdentityMode::Full).unwrap();
    let mut previous = current.clone();
    let program = previous
        .policy
        .iter_mut()
        .find(|entry| entry.key == "tokenizer.effective.program")
        .unwrap();
    assert_eq!(program.value, PolicyValue::String("bpe-single-v3".into()));
    program.value = PolicyValue::String("bpe-single-v2".into());
    previous
        .policy
        .retain(|entry| entry.key != "tokenizer.effective.ignore_merges");
    assert_ne!(actual_id(&current), actual_id(&previous));

    let mut disabled = current.clone();
    let flag = disabled
        .policy
        .iter_mut()
        .find(|entry| entry.key == "tokenizer.effective.ignore_merges")
        .unwrap();
    assert_eq!(flag.value, PolicyValue::Boolean(true));
    flag.value = PolicyValue::Boolean(false);
    assert_ne!(actual_id(&current), actual_id(&disabled));
}

#[test]
fn hash_led_merges_change_the_identity_and_other_merges_files_keep_theirs() {
    // Digests recorded while `merges.txt` pairs starting with `#` were still skipped as comments.
    for (merges, before, changed) in [
        (
            "#version: 0.2\n! !\n",
            "731c433380aabec980af9fe40056a66c6f0881525f451494ea7b3b1d74953185",
            false,
        ),
        (
            "#version: 0.2\n# #\n! !\n",
            "c327a63e49d369e42a3bedff063f816a9dab972ae9456a7c34860e975fb23436",
            true,
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        Inputs::new(false, 0).write(dir.path());
        std::fs::remove_file(dir.path().join("tokenizer.json")).unwrap();
        std::fs::write(
            dir.path().join("vocab.json"),
            r###"{"[PAD]":0,"[UNK]":1,"#":2,"##":3,"!":4,"!!":5}"###,
        )
        .unwrap();
        std::fs::write(dir.path().join("merges.txt"), merges).unwrap();
        let model = BertModel::from_directory_with_report(dir.path()).unwrap();
        let mut recorded = descriptor(&model, IdentityMode::Full).unwrap();
        // The digests were recorded under this output revision.
        recorded.output_revision = "bert-native-output-v2".into();
        let id = actual_id(&recorded);
        let before = format!("lattice-embedding-space:v1:full:sha256:{before}");
        assert_eq!(id != before, changed, "{merges:?}: {id}");
    }
}

#[tokio::test]
async fn nonempty_tokenizer_maps_bind_each_indexed_effective_setting() {
    let cases = [
        ("wordpiece-json", br#"{"model":{"type":"WordPiece","vocab":{"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"[MASK]":4,"hello":5}},"added_tokens":[{"id":5,"content":"hello"}]}"#.as_slice(), "added", 5),
        ("bpe-json", br#"{"model":{"type":"BPE","vocab":{"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"hello":4},"merges":[]},"added_tokens":[{"id":4,"content":"hello","special":true}]}"#.as_slice(), "special", 4),
        ("sentencepiece-json", br#"{"model":{"type":"Unigram","unk_id":1,"byte_fallback":true,"vocab":[["<pad>",0],["<unk>",0],["<s>",0],["</s>",0],["<0x41>",0]]},"added_tokens":[{"id":4,"content":"hello"}]}"#.as_slice(), "added", 4),
    ];
    for (format, tokenizer, map, token_id) in cases {
        let mut inputs = Inputs::new(false, 0);
        inputs.tokenizer = tokenizer.to_vec();
        let mut settings = expected_tokenizer_policy(format);
        let count_key = format!("tokenizer.effective.{map}.count");
        let count = settings
            .iter_mut()
            .find(|(key, _)| key == &count_key)
            .unwrap();
        count.1 = unsigned(1);
        settings.extend([
            (format!("tokenizer.effective.{map}.0.text"), string("hello")),
            (
                format!("tokenizer.effective.{map}.0.id"),
                unsigned(token_id),
            ),
        ]);
        if format == "sentencepiece-json" {
            let count = settings
                .iter_mut()
                .find(|(key, _)| key == "tokenizer.effective.byte_fallback.count")
                .unwrap();
            count.1 = unsigned(1);
            settings.extend([
                (
                    "tokenizer.effective.byte_fallback.0.byte".into(),
                    unsigned(65),
                ),
                ("tokenizer.effective.byte_fallback.0.id".into(), unsigned(4)),
            ]);
        }
        let expected =
            inputs.expected_with_settings(IdentityMode::Full, format, &inputs.reads(), settings);
        let dir = tempfile::tempdir().unwrap();
        inputs.write(dir.path());
        let service = NativeEmbeddingService::with_bge_small_directory(dir.path());
        let output = service
            .embed_identified(
                &["hello".into(), "A".into()],
                EmbeddingModel::BgeSmallEnV15,
                EmbeddingRole::Generic,
            )
            .await
            .unwrap();
        assert_eq!(known(&output.identity), expected, "{format}");
        assert_eq!(output.embeddings.len(), 2);
        assert!(output.embeddings.iter().all(|vector| vector.len() == 4));
        let LoadedModel::Bert { model, .. } = service.model.get().unwrap().as_ref().unwrap() else {
            panic!("BERT required")
        };
        assert_report(model, &inputs, IdentityMode::Full, &inputs.reads());
        use lattice_tokenizer::common::TokenizerPolicyValue as V;
        assert!(
            model
                .load_report()
                .unwrap()
                .tokenizer_settings()
                .contains(&(format!("{map}.0.text"), V::String("hello".into())))
        );
        assert!(
            model
                .load_report()
                .unwrap()
                .tokenizer_settings()
                .contains(&(format!("{map}.0.id"), V::Unsigned(token_id)))
        );
        if format == "sentencepiece-json" {
            assert!(
                model
                    .load_report()
                    .unwrap()
                    .tokenizer_settings()
                    .contains(&("byte_fallback.0.byte".into(), V::Unsigned(65)))
            );
            assert!(
                model
                    .load_report()
                    .unwrap()
                    .tokenizer_settings()
                    .contains(&("byte_fallback.0.id".into(), V::Unsigned(4)))
            );
        }
    }
}

#[test]
fn wordpiece_version_and_word_limit_change_embedding_identity() {
    let dir = tempfile::tempdir().unwrap();
    Inputs::new(false, 0).write(dir.path());
    let model = BertModel::from_directory_with_report(dir.path()).unwrap();
    let current = descriptor(&model, IdentityMode::Full).unwrap();
    let mut previous = current.clone();
    let program = previous
        .policy
        .iter_mut()
        .find(|entry| entry.key == "tokenizer.effective.program")
        .unwrap();
    assert_eq!(
        program.value,
        PolicyValue::String("wordpiece-single-v4".into())
    );
    program.value = PolicyValue::String("wordpiece-single-v2".into());
    assert_ne!(actual_id(&current), actual_id(&previous));
    let program = previous
        .policy
        .iter_mut()
        .find(|entry| entry.key == "tokenizer.effective.program")
        .unwrap();
    program.value = PolicyValue::String("wordpiece-single-v1".into());
    previous
        .policy
        .retain(|entry| entry.key != "tokenizer.effective.max_input_chars_per_word");
    assert_ne!(actual_id(&current), actual_id(&previous));

    let mut limited = current.clone();
    let limit = limited
        .policy
        .iter_mut()
        .find(|entry| entry.key == "tokenizer.effective.max_input_chars_per_word")
        .unwrap();
    assert_eq!(limit.value, PolicyValue::Unsigned(100));
    limit.value = PolicyValue::Unsigned(3);
    assert_ne!(actual_id(&current), actual_id(&limited));
}

#[test]
fn sentencepiece_version_changes_embedding_identity() {
    let dir = tempfile::tempdir().unwrap();
    e5_inputs(false).write(dir.path());
    let model = BertModel::from_directory_with_report(dir.path()).unwrap();
    let current = descriptor(&model, IdentityMode::Full).unwrap();
    let mut previous = current.clone();
    let program = previous
        .policy
        .iter_mut()
        .find(|entry| entry.key == "tokenizer.effective.program")
        .unwrap();
    assert_eq!(
        program.value,
        PolicyValue::String("sentencepiece-single-v2".into())
    );
    program.value = PolicyValue::String("sentencepiece-single-v1".into());
    assert_ne!(actual_id(&current), actual_id(&previous));
}

#[test]
fn wordpiece_normalization_versions_distinguish_base_identity() {
    let dir = tempfile::tempdir().unwrap();
    Inputs::new(false, 0).write(dir.path());
    let model = BertModel::from_directory_with_report(dir.path()).unwrap();
    let current = descriptor(&model, IdentityMode::Full).unwrap();
    let mut previous = current.clone();
    for (key, expected, old) in [
        (
            "tokenizer.program",
            "lattice-tokenizer-v2",
            "lattice-tokenizer-v1",
        ),
        (
            "tokenizer.effective.program",
            "wordpiece-single-v4",
            "wordpiece-single-v3",
        ),
    ] {
        let entry = previous
            .policy
            .iter_mut()
            .find(|entry| entry.key == key)
            .unwrap();
        assert_eq!(entry.value, PolicyValue::String(expected.into()), "{key}");
        entry.value = PolicyValue::String(old.into());
    }
    let identity = |value: &EmbeddingSpaceDescriptor| {
        EmbeddingSpaceIdentity::Known(actual_id(value).parse().unwrap())
    };
    let current_identity = identity(&current);
    let previous_identity = identity(&previous);
    assert_ne!(actual_id(&current), actual_id(&previous));
    assert!(!current_identity.known_match(&previous_identity));
    assert!(!previous_identity.known_match(&current_identity));
    assert!(current_identity.known_match(&identity(&current.clone())));
    assert!(current_identity.known_match(&identify(&model, IdentityMode::Full).unwrap()));
}
