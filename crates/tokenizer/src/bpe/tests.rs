use super::*;

fn padded_fixture_vocab_len(base_entries: usize, added_ids: &[u32]) -> usize {
    let added_ids: std::collections::HashSet<_> = added_ids.iter().copied().collect();
    let Some(max_id) = added_ids.iter().copied().max() else {
        return base_entries;
    };
    let required_entries = usize::try_from(max_id)
        .expect("fixture added token ID fits usize")
        .checked_div(BPE_ADDED_TOKEN_SPAN_FACTOR)
        .and_then(|count| count.checked_add(1))
        .expect("fixture span factor is nonzero and entry count fits usize");
    base_entries.max(required_entries.saturating_sub(added_ids.len()))
}

#[test]
fn bpe_ignore_merges_prefers_exact_pretoken() {
    let json =
        r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":[],"ignore_merges":true}}"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("ab"), vec![2]);
}

#[test]
fn recording_observes_exact_file_bytes_only_after_a_successful_parse() {
    use std::io::Write as _;

    let path = std::env::temp_dir().join(format!("lattice-bpe-record-{}.json", std::process::id()));
    let load = |contents: Option<&[u8]>| {
        if let Some(bytes) = contents {
            std::fs::File::create_new(&path)
                .unwrap()
                .write_all(bytes)
                .unwrap();
        }
        let mut seen = Vec::new();
        let recorded = BpeTokenizer::from_tokenizer_json_recording(&path, &mut |bytes| {
            seen.push(bytes.to_vec());
        });
        let plain = BpeTokenizer::from_tokenizer_json(&path);
        if contents.is_some() {
            std::fs::remove_file(&path).unwrap();
        }
        (recorded, plain, seen)
    };

    let json = concat!(
        r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":[],"ignore_merges":true}}"#,
        "\n"
    );
    let (recorded, plain, seen) = load(Some(json.as_bytes()));
    assert_eq!(seen, [json.as_bytes().to_vec()]);
    let ids = recorded.unwrap().tokenize_to_ids("ab");
    assert_eq!(ids, [2]);
    assert_eq!(ids, plain.unwrap().tokenize_to_ids("ab"));

    for (case, input) in [("malformed", Some(b"{".as_slice())), ("missing", None)] {
        let (recorded, plain, seen) = load(input);
        assert!(seen.is_empty(), "{case} input was observed");
        assert_eq!(
            recorded.unwrap_err().to_string(),
            plain.unwrap_err().to_string()
        );
    }
}

#[test]
fn bpe_ignore_merges_false_and_default_use_merges() {
    for json in [
        r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":[],"ignore_merges":false}}"#,
        r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":[]}}"#,
    ] {
        let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
        assert_eq!(tokenizer.tokenize_to_ids("ab"), vec![0, 1]);
    }
}

#[test]
fn bpe_ignore_merges_falls_back_when_pretoken_is_absent() {
    let json = r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"ab":3},"merges":["a b"],"ignore_merges":true}}"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("abc"), vec![3, 2]);
}

#[test]
fn bpe_ignore_merges_uses_byte_encoded_vocab_keys() {
    let json =
        r#"{"model":{"type":"BPE","vocab":{"Ã":0,"©":1,"Ã©":2},"merges":[],"ignore_merges":true}}"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("é"), vec![2]);
}

#[test]
fn bpe_ignore_merges_survives_rebuilds_without_sharing_unknown_cache() {
    let json = r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"[UNK]":1,"a":2,"b":3,"ab":4,"<eos>":5},"merges":[],"ignore_merges":true}}"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("x"), vec![0]);
    let changed = tokenizer.with_unk_token("[UNK]");
    assert_eq!(changed.tokenize_to_ids("x"), vec![1]);
    assert_eq!(tokenizer.tokenize_to_ids("x"), vec![0]);
    for clone in [
        tokenizer.clone(),
        tokenizer.with_max_seq_len(64),
        tokenizer.with_unk_token("[UNK]"),
        tokenizer.clone().with_add_eos(),
        tokenizer.clone().with_eos_id(5),
        tokenizer
            .clone()
            .with_pre_tokenize_mode(PreTokenizeMode::Gpt4Regex),
    ] {
        assert!(clone.inner.ignore_merges);
        assert_eq!(clone.tokenize_to_ids("ab")[0], 4);
    }
}

#[test]
fn bpe_ignore_merges_shared_clones_are_consistent_across_threads() {
    let json = r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2,"<unk>":3},"merges":[],"ignore_merges":true}}"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    let workers: Vec<_> = (0..4)
        .map(|_| {
            let clone = tokenizer.clone();
            std::thread::spawn(move || {
                for _ in 0..100 {
                    assert_eq!(clone.tokenize_to_ids("ab"), vec![2]);
                    assert_eq!(clone.tokenize_to_ids("ac"), vec![0, 3]);
                }
            })
        })
        .collect();
    for worker in workers {
        worker.join().unwrap();
    }
}

#[test]
fn bpe_ignore_merges_validates_boolean_and_accepts_null_default() {
    let invalid = r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[],"ignore_merges":"true"}}"#;
    assert!(BpeTokenizer::from_tokenizer_json_str(invalid).is_err());
    let null =
        r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":[],"ignore_merges":null}}"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(null).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("ab"), vec![0, 1]);
}

fn assert_unsupported_bpe_model_field(json: &str, field: &str) {
    let err = BpeTokenizer::from_tokenizer_json_str(json)
        .expect_err("unsupported BPE model setting must be refused");
    assert!(err.to_string().contains(field), "unexpected error: {err}");
}

#[test]
fn bpe_refuses_nonempty_continuing_subword_prefix() {
    assert_unsupported_bpe_model_field(
        r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[],"continuing_subword_prefix":"~"}}"#,
        "continuing_subword_prefix",
    );
}

#[test]
fn bpe_refuses_nonempty_end_of_word_suffix() {
    assert_unsupported_bpe_model_field(
        r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[],"end_of_word_suffix":"</w>"}}"#,
        "end_of_word_suffix",
    );
}

#[test]
fn bpe_refuses_fused_unknowns() {
    assert_unsupported_bpe_model_field(
        r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[],"fuse_unk":true}}"#,
        "fuse_unk",
    );
}

#[test]
fn bpe_refuses_byte_fallback() {
    assert_unsupported_bpe_model_field(
        r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[],"byte_fallback":true}}"#,
        "byte_fallback",
    );
}

#[test]
fn bpe_refuses_nonzero_dropout() {
    assert_unsupported_bpe_model_field(
        r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[],"dropout":0.5}}"#,
        "dropout",
    );
}

#[test]
fn bpe_accepts_default_equivalent_model_fields() {
    for fields in [
        r#""continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"dropout":0.0"#,
        r#""continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":null,"byte_fallback":null,"dropout":null"#,
    ] {
        let json =
            format!(r#"{{"model":{{"type":"BPE","vocab":{{"a":0}},"merges":[],{fields}}}}}"#);
        let tokenizer = BpeTokenizer::from_tokenizer_json_str(&json).unwrap();
        assert_eq!(tokenizer.tokenize_to_ids("a"), vec![0]);
    }
}

#[test]
fn bpe_refuses_malformed_model_settings() {
    for (fields, field) in [
        (
            r#""continuing_subword_prefix":1"#,
            "continuing_subword_prefix",
        ),
        (r#""end_of_word_suffix":false"#, "end_of_word_suffix"),
        (r#""fuse_unk":"false""#, "fuse_unk"),
        (r#""byte_fallback":1"#, "byte_fallback"),
        (r#""dropout":-0.1"#, "dropout"),
    ] {
        let json =
            format!(r#"{{"model":{{"type":"BPE","vocab":{{"a":0}},"merges":[],{fields}}}}}"#);
        assert_unsupported_bpe_model_field(&json, field);
    }
}

#[test]
fn bpe_refuses_malformed_unknown_token() {
    for value in ["0", "true", "[]", "{}"] {
        let json = format!(
            r#"{{"model":{{"type":"BPE","vocab":{{"<unk>":0,"a":1}},"merges":[],"unk_token":{value}}}}}"#
        );
        assert_unsupported_bpe_model_field(&json, "unk_token");
    }
}

#[test]
fn bpe_explicit_null_unknown_token_does_not_emit_detected_unknown() {
    let json = r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"a":1},"merges":[],"unk_token":null}}"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("b"), Vec::<u32>::new());
    let settings = tokenizer.embedding_settings().unwrap();
    assert!(settings.contains(&(
        "unk.present".into(),
        crate::common::TokenizerPolicyValue::Boolean(false),
    )));
    assert!(!settings.iter().any(|(key, _)| key == "unk.value"));
}

#[test]
fn bpe_present_or_omitted_unknown_token_retains_existing_behavior() {
    for json in [
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"a":1},"merges":[],"unk_token":"<unk>"}}"#,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"a":1},"merges":[]}}"#,
    ] {
        let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
        assert_eq!(tokenizer.tokenize_to_ids("b"), vec![0]);
    }
}

#[test]
fn bpe_refuses_declared_unknown_token_missing_from_model_vocab() {
    let added_only = r#"{"added_tokens":[{"id":2,"content":"<missing>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"model":{"type":"BPE","vocab":{"<unk>":0,"a":1},"merges":[],"unk_token":"<missing>"}}"#;
    let in_neither =
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"a":1},"merges":[],"unk_token":"<missing>"}}"#;
    for json in [added_only, in_neither] {
        match BpeTokenizer::from_tokenizer_json_str(json) {
            Err(InferenceError::Tokenizer(message)) => assert_eq!(
                message,
                "BPE model.unk_token declares \"<missing>\" but model.vocab has no \"<missing>\" entry"
            ),
            Err(other) => panic!("expected missing unknown-token refusal, got {other:?}"),
            Ok(_) => {
                panic!("BPE loader accepted a declared unknown token missing from model.vocab")
            }
        }
    }
}

#[test]
fn bpe_declared_unknown_token_in_model_vocab_is_emitted() {
    let json = r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"a":1,"<other>":2},"merges":[],"unk_token":"<other>"}}"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("b"), vec![2]);
}

fn synthetic_bpe() -> BpeTokenizer {
    let mut vocab = HashMap::new();
    vocab.insert("h".to_string(), 0);
    vocab.insert("e".to_string(), 1);
    vocab.insert("l".to_string(), 2);
    vocab.insert("o".to_string(), 3);
    vocab.insert("Ġ".to_string(), 4);
    vocab.insert("w".to_string(), 5);
    vocab.insert("r".to_string(), 6);
    vocab.insert("d".to_string(), 7);
    vocab.insert("he".to_string(), 8);
    vocab.insert("hel".to_string(), 9);
    vocab.insert("hell".to_string(), 10);
    vocab.insert("hello".to_string(), 11);
    vocab.insert("Ġw".to_string(), 12);
    vocab.insert("Ġwo".to_string(), 13);
    vocab.insert("Ġwor".to_string(), 14);
    vocab.insert("Ġworl".to_string(), 15);
    vocab.insert("Ġworld".to_string(), 16);
    vocab.insert("<|endoftext|>".to_string(), 17);

    let merges = vec![
        ("h".to_string(), "e".to_string()),
        ("he".to_string(), "l".to_string()),
        ("hel".to_string(), "l".to_string()),
        ("hell".to_string(), "o".to_string()),
        ("Ġ".to_string(), "w".to_string()),
        ("Ġw".to_string(), "o".to_string()),
        ("Ġwo".to_string(), "r".to_string()),
        ("Ġwor".to_string(), "l".to_string()),
        ("Ġworl".to_string(), "d".to_string()),
    ];
    BpeTokenizer::from_vocab_and_merges(vocab, merges).unwrap()
}

#[test]
fn newline_boundary_table_marks_decoded_newlines() {
    let vocab = HashMap::from([
        ("a".to_string(), 0u32),
        ("Ċ".to_string(), 1),
        (".Ċ".to_string(), 2),
        (".".to_string(), 3),
        ("b".to_string(), 4),
    ]);
    let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab, Vec::new())
        .expect("synthetic byte-level vocabulary must load");

    let table = tokenizer.newline_boundary_table();
    assert_eq!(
        &table[..],
        &[false, true, true, false, false],
        "only ids whose decoded text contains a newline may be marked"
    );
    assert!(tokenizer.decode(&[1]).expect("decode").contains('\n'));
    assert_eq!(tokenizer.decode(&[2]).as_deref(), Some(".\n"));
    assert!(!tokenizer.decode(&[3]).expect("decode").contains('\n'));
}

#[test]
fn test_gpt4_regex_pretokenize_matches_hf_bytelevel_use_regex_true() {
    // Golden pieces from HF `tokenizers.pre_tokenizers.ByteLevel(use_regex=True)`
    // (the real, unconditional default for every GPT-2-format tokenizer HF
    // ships — see audit_tokenizer_parity.rs::gpt2_raw_vocab_bytelevel_fallback_parity
    // for the exact command). HF's actual ByteLevel(use_regex=True) regex is
    // the original GPT-2 pattern `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+|
    // ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`; `gpt4_regex_pretokenize` is a
    // Qwen/tiktoken-flavored superset (its prefix-letters branch can also
    // admit leading punctuation), not a literal reimplementation of that
    // pattern. The cases below are only claimed to match HF ByteLevel/GPT-2
    // behavior for the exact inputs tested, not as a proof the two regexes
    // are equivalent in general.
    assert_eq!(
        gpt4_regex_pretokenize("hello\nworld"),
        vec!["hello", "\n", "world"]
    );
    assert_eq!(gpt4_regex_pretokenize("a'st"), vec!["a", "'s", "t"]);
}

#[test]
fn a_line_break_run_ends_at_the_last_break_in_its_whitespace() {
    // `\s*[\r\n]+` lets `\s*` take the breaks too, so a blank line holding
    // spaces stays in one piece with the breaks around it.
    assert_eq!(
        gpt4_regex_pretokenize("x\n    \ny"),
        vec!["x", "\n    \n", "y"]
    );
    assert_eq!(
        gpt4_regex_pretokenize("a\r\n \r\n\tb"),
        vec!["a", "\r\n \r\n", "\tb"]
    );
    assert_eq!(gpt4_regex_pretokenize("end.\n\n"), vec!["end", ".\n\n"]);
    assert_eq!(gpt4_regex_pretokenize("a \n b"), vec!["a", " \n", " b"]);
    assert_eq!(qwen35_pretokenize("x\n    \ny"), vec!["x", "\n    \n", "y"]);
}

#[test]
fn gpt4_regex_pretokenize_splits_combining_marks_like_hf_letter_class() {
    // Golden pieces from HF `tokenizers` 0.22.1 `Split` with the Qwen3.5 / Qwen3-Embedding
    // pattern `[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|...`, behavior isolated.
    // Combining marks, letter numbers and circled letters are not `\p{L}`.
    let cases: [(&str, &[&str]); 6] = [
        (
            "\u{643}\u{644} \u{627}\u{644}\u{630}\u{64a}\u{646} \u{623}\u{64f}\u{62d}\u{628}\u{647}\u{645}",
            &[
                "\u{643}\u{644}",
                " \u{627}\u{644}\u{630}\u{64a}\u{646}",
                " \u{623}",
                "\u{64f}\u{62d}\u{628}\u{647}\u{645}",
            ],
        ),
        (
            "\u{9ac}\u{9be}\u{982}\u{9b2}\u{9be} \u{9ad}\u{9be}\u{9b7}\u{9be}",
            &[
                "\u{9ac}",
                "\u{9be}\u{982}",
                "\u{9b2}",
                "\u{9be}",
                " \u{9ad}",
                "\u{9be}\u{9b7}",
                "\u{9be}",
            ],
        ),
        (
            "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{926}\u{941}\u{928}\u{93f}\u{92f}\u{93e}",
            &[
                "\u{928}\u{92e}\u{938}",
                "\u{94d}\u{924}",
                "\u{947}",
                " \u{926}",
                "\u{941}\u{928}",
                "\u{93f}\u{92f}",
                "\u{93e}",
            ],
        ),
        ("cafe\u{301} ok", &["cafe", "\u{301}", " ok"]),
        (
            "Chapter \u{216b} ends",
            &["Chapter", " ", "\u{216b}", " ends"],
        ),
        (
            "plain ascii words 42",
            &["plain", " ascii", " words", " ", "4", "2"],
        ),
    ];
    for (text, want) in cases {
        assert_eq!(gpt4_regex_pretokenize(text), want, "{text:?}");
    }
}

#[test]
fn test_gpt2_raw_vocab_defaults_to_gpt4_regex_pretokenize() {
    // Regression for #330: `from_vocab_and_merges` (what `from_files` and
    // `load_tokenizer`'s file-based-probing fallback use for a raw
    // GPT-2-format vocab.json + merges.txt with no tokenizer.json to read
    // pre_tokenizer metadata from) must default to `Gpt4Regex`
    // pretokenization, not the naive hand-rolled fallback that used to
    // exist — see `test_gpt4_regex_pretokenize_matches_hf_bytelevel_use_regex_true`
    // above for the HF-verified golden pieces this default now produces.
    //
    // This is a merge-boundary discriminator: a rule merging 's'+'t' into
    // "st" can only fire if both chars land in the SAME pretokenize piece
    // (BPE merges never span piece boundaries). Under the correct regex
    // split, "a'st" -> ["a", "'s", "t"]: 's' and 't' are in DIFFERENT
    // pieces ("'s" and "t"), so the merge cannot fire and every char
    // resolves to its own id. Under the buggy naive-fallback split,
    // "a'st" -> ["a", "'st"]: 's' and 't' are adjacent within the same
    // piece, so the merge DOES fire, producing a 3-id sequence instead of
    // 4. This mirrors the real gpt2 vocab divergence verified empirically
    // in audit_tokenizer_parity.rs (pre-fix: [64, 6, 301], HF: [64, 338, 83]).
    let mut vocab = HashMap::new();
    for (s, i) in [("a", 0u32), ("'", 1), ("s", 2), ("t", 3), ("st", 4)] {
        vocab.insert(s.to_string(), i);
    }
    let merges = vec![("s".to_string(), "t".to_string())];
    let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab, merges).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("a'st"), vec![0, 1, 2, 3]);
}

/// Vocab/merges for the cross-space-merge discriminator used by the
/// `validate_bpe_pretokenizer` fail-closed tests below (#330).
/// Byte-level maps a literal space to `Ġ` (U+0120), so
/// `"a b"` byte-encodes to `"aĠb"`. Base single-byte tokens (`a`, `Ġ`,
/// `b`) plus staged merges `Ġ`+`b` -> `Ġb` -> (with `a`) `aĠb` let a
/// SINGLE merged id (2) only be reachable if "a" and " b" land in the
/// SAME pre-tokenize piece — i.e. no regex split at all. `Gpt4Regex`
/// always splits on word boundaries, so "a" and " b" land in different
/// pieces and the cross-space merge can never fire, giving `[0, 1]`
/// (the "a" and "Ġb" ids from separate pieces) instead. This is a
/// direct id-level proxy for the silent-wrong-ids failure mode when
/// explicit `use_regex:false` metadata falls
/// through to the `Gpt4Regex` default unchecked.
fn cross_space_merge_json(pre_tokenizer: &str) -> String {
    format!(
        r#"{{
                "model": {{
                    "type": "BPE",
                    "vocab": {{"a": 0, "Ġb": 1, "aĠb": 2, "Ġ": 3, "b": 4}},
                    "merges": ["Ġ b", "a Ġb"]
                }},
                "pre_tokenizer": {pre_tokenizer}
            }}"#
    )
}

#[test]
fn test_bytelevel_use_regex_false_rejected_without_supporting_split() {
    // A tokenizer.json (#330)
    // that explicitly declares `ByteLevel(use_regex:false)` with no
    // preceding regex `Split` must be REJECTED, not silently tokenized
    // with the `Gpt4Regex` default. HF's ByteLevel `use_regex=false`
    // means "no regex split at all" — falling back to `Gpt4Regex` would
    // silently apply a split the tokenizer author explicitly disabled,
    // producing wrong ids (see `cross_space_merge_json` doc comment).
    let json = cross_space_merge_json(r#"{"type": "ByteLevel", "use_regex": false}"#);
    let err = BpeTokenizer::from_tokenizer_json_str(&json)
        .expect_err("ByteLevel(use_regex:false) without a supporting Split must fail closed");
    let msg = err.to_string();
    assert!(
        msg.contains("unsupported BPE pre_tokenizer"),
        "unexpected error message: {msg}"
    );
}

#[test]
fn test_unknown_pretokenizer_type_rejected() {
    // An unrecognized pre_tokenizer type (#330)
    // (Metaspace, Whitespace, BertPreTokenizer, ...) on a BPE model must
    // also fail closed rather than silently defaulting to `Gpt4Regex`.
    let json = cross_space_merge_json(r#"{"type": "Metaspace", "replacement": "_"}"#);
    let err = BpeTokenizer::from_tokenizer_json_str(&json)
        .expect_err("unknown pre_tokenizer type must fail closed");
    assert!(
        err.to_string().contains("unsupported BPE pre_tokenizer"),
        "unexpected error message: {err}"
    );
}

#[test]
fn test_bare_bytelevel_use_regex_true_or_absent_accepted() {
    // Bare `ByteLevel` with `use_regex` (#330)
    // absent or `true` is the common gpt2/roberta Hub shape and must
    // keep working exactly as the #330 fix intended — HF's own default
    // for `use_regex` is `true`, which is what `Gpt4Regex` approximates.
    for pre_tokenizer in [
        r#"{"type": "ByteLevel"}"#,
        r#"{"type": "ByteLevel", "use_regex": true}"#,
    ] {
        let json = cross_space_merge_json(pre_tokenizer);
        let tokenizer = BpeTokenizer::from_tokenizer_json_str(&json)
            .unwrap_or_else(|e| panic!("bare ByteLevel must be accepted: {e}"));
        // Gpt4Regex splits "a b" into ["a", " b"]: the cross-space merge
        // cannot fire, so it round-trips to two ids, not the merged one.
        assert_eq!(tokenizer.tokenize_to_ids("a b"), vec![0, 1]);
    }
}

#[cfg(feature = "declared-patterns")]
#[test]
fn test_sequence_split_then_bytelevel_use_regex_false_accepted() {
    // This Sequence[Split, ByteLevel(use_regex:false)] metadata shape
    // remains accepted (#330, #519), and the declared pattern is the one that
    // splits (#2911): `\s+` isolates the space, so "a b" is the three pieces
    // "a", " ", "b". The hand-written splitter would give "a", " b" and the
    // ids [0, 1].
    let pre_tokenizer = r#"{
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\s+"}, "behavior": "Isolated"},
                {"type": "ByteLevel", "use_regex": false}
            ]
        }"#;
    let json = cross_space_merge_json(pre_tokenizer);
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(&json)
        .unwrap_or_else(|e| panic!("Sequence[Split, ByteLevel(false)] must be accepted: {e}"));
    assert_eq!(tokenizer.tokenize_to_ids("a b"), vec![0, 3, 4]);
}

#[test]
fn test_sequence_split_then_metaspace_rejected() {
    // A supported regex Split must not hide an unsupported Metaspace
    // sibling (#330). Accepting this sequence would apply GPT-2 byte
    // encoding where the declared tokenizer requires Metaspace,
    // producing a different token alphabet and wrong IDs.
    let pre_tokenizer = r#"{
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\s+"}, "behavior": "Isolated"},
                {"type": "Metaspace", "replacement": "_"}
            ]
        }"#;
    let json = cross_space_merge_json(pre_tokenizer);
    let err = BpeTokenizer::from_tokenizer_json_str(&json)
        .expect_err("Sequence[Split, Metaspace] must fail closed even though Split is regex-based");
    assert!(
        err.to_string().contains("unsupported BPE pre_tokenizer"),
        "unexpected error message: {err}"
    );
}

#[test]
fn test_sequence_split_then_whitespace_rejected() {
    // Same class as `test_sequence_split_then_metaspace_rejected` above,
    // with `Whitespace` as the unsupported sibling instead of `Metaspace`
    // (#330).
    let pre_tokenizer = r#"{
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\s+"}, "behavior": "Isolated"},
                {"type": "Whitespace"}
            ]
        }"#;
    let json = cross_space_merge_json(pre_tokenizer);
    let err = BpeTokenizer::from_tokenizer_json_str(&json).expect_err(
        "Sequence[Split, Whitespace] must fail closed even though Split is regex-based",
    );
    assert!(
        err.to_string().contains("unsupported BPE pre_tokenizer"),
        "unexpected error message: {err}"
    );
}

#[test]
fn a_byte_level_regex_beside_a_declared_split_is_refused() {
    // HF runs a ByteLevel with `use_regex` true or absent as a second split
    // of every piece the declared Split produced. This tokenizer runs only the
    // declared Split, so it refuses the shape rather than tokenize differently.
    let split = r#"{"type": "Split", "pattern": {"Regex": "\\s+"}, "behavior": "Isolated"}"#;
    for children in [
        format!(r#"{split}, {{"type": "ByteLevel"}}"#),
        format!(r#"{split}, {{"type": "ByteLevel", "use_regex": true}}"#),
        format!(r#"{{"type": "ByteLevel", "use_regex": true}}, {split}"#),
    ] {
        let pre_tokenizer = format!(r#"{{"type": "Sequence", "pretokenizers": [{children}]}}"#);
        let err = BpeTokenizer::from_tokenizer_json_str(&cross_space_merge_json(&pre_tokenizer))
            .expect_err("a byte-level regex beside a declared Split must fail closed");
        assert!(
            err.to_string().contains("ByteLevel{use_regex:true}")
                && err.to_string().contains("Sequence["),
            "{children}: unexpected error message: {err}"
        );
    }

    let alone = r#"{"type": "Sequence", "pretokenizers": [{"type": "ByteLevel"}]}"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(&cross_space_merge_json(alone))
        .unwrap_or_else(|e| panic!("a byte-level regex with no declared Split must load: {e}"));
    assert_eq!(tokenizer.tokenize_to_ids("a b"), vec![0, 1]);
}

#[test]
fn a_nested_sequence_is_refused_with_the_nesting_named() {
    let pre_tokenizer = r#"{
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\s+"}, "behavior": "Isolated"},
                {"type": "Sequence", "pretokenizers": [{"type": "ByteLevel", "use_regex": false}]}
            ]
        }"#;
    let err = BpeTokenizer::from_tokenizer_json_str(&cross_space_merge_json(pre_tokenizer))
        .expect_err("a nested Sequence must fail closed");
    assert!(
        err.to_string()
            .contains("(Sequence[Split, Sequence[ByteLevel{use_regex:false}]])"),
        "unexpected error message: {err}"
    );
}

#[test]
fn test_bpe_merge_hello_world() {
    let tokenizer = synthetic_bpe();
    let ids = tokenizer.tokenize_to_ids("hello world");
    assert_eq!(ids, vec![11, 16]);
}

#[test]
fn test_empty_content_special_token_does_not_hang() {
    // Regression: a malformed tokenizer.json with a zero-length added-token
    // `content` injects "" into special_tokens. `"".starts_with(_)` is
    // always true, so match_special returns the same `pos` and
    // tokenize_to_ids_into never advances — an infinite loop with unbounded
    // output on the first tokenize() call. The constructor must drop
    // zero-length special tokens. Run in a worker thread so a re-introduced
    // hang fails fast via timeout instead of stalling the test binary.
    let mut vocab = HashMap::new();
    for (s, i) in [("a", 0u32), ("b", 1), ("c", 2)] {
        vocab.insert(s.to_string(), i);
    }
    let mut added = HashMap::new();
    added.insert(String::new(), 0u32);
    let tokenizer = BpeTokenizer::from_vocab_and_merges_with_config(
        vocab,
        Vec::new(),
        BpeOptions {
            added_tokens: added,
            rendered_added: HashMap::new(),
            declared_added_ids: &[],
            cache_capacity: DEFAULT_BPE_CACHE_CAPACITY,
            max_seq_len: DEFAULT_BPE_MAX_SEQ_LEN,
            ignore_merges: false,
        },
    )
    .expect("construct tokenizer with empty special token");

    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(tokenizer.tokenize("abc").real_length);
    });
    match rx.recv_timeout(std::time::Duration::from_secs(5)) {
        Ok(len) => assert!(
            len < 1000,
            "empty special token produced runaway output ({len}); zero-length specials must be dropped"
        ),
        Err(_) => {
            panic!("tokenize() hung on a zero-length special token (infinite-loop regression)")
        }
    }
}

#[test]
fn test_bpe_special_token_passthrough() {
    let tokenizer = synthetic_bpe();
    let ids = tokenizer.tokenize_to_ids("hello<|endoftext|>world");
    assert_eq!(ids, vec![11, 17, 5, 3, 6, 2, 7]);
}

#[test]
fn initial_limit_reuses_state_and_copy_keeps_the_newline_table() {
    let fresh = synthetic_bpe();
    let state = Arc::as_ptr(&fresh.inner);
    let table = fresh.newline_boundary_table();
    let loaded = fresh.into_limited(1);
    assert_eq!(Arc::as_ptr(&loaded.inner), state);
    assert_eq!(loaded.tokenize_to_ids("hello world"), [11]);
    let copy = loaded.with_max_seq_len(2);
    assert!(
        Arc::ptr_eq(&loaded.inner, &copy.inner),
        "limit copied the BPE model"
    );
    assert!(Arc::ptr_eq(&table, &copy.newline_boundary_table()));
    assert_eq!(copy.tokenize_to_ids("hello world"), [11, 16]);
    assert_eq!(loaded.max_seq_len(), 1);
    assert_eq!(loaded.tokenize_to_ids("world"), [5]);
    assert_eq!(copy.tokenize_to_ids("world"), [5, 3]);
    assert_eq!(loaded.tokenize("world").pre_truncation_len, 5);
    let changed = copy.with_unk_token("w");
    assert!(!Arc::ptr_eq(&copy.inner, &changed.inner));
    assert_eq!(changed.max_seq_len(), 2);
}

#[test]
fn test_bpe_truncation_preserves_eos() {
    let tokenizer = synthetic_bpe().with_add_eos().with_max_seq_len(2);
    let ids = tokenizer.tokenize_to_ids("hello world");
    assert_eq!(ids, vec![11, 17]);
}

#[test]
fn test_bpe_pre_truncation_len_exceeds_real_length_when_truncated() {
    // "hello world" -> [hello(11), Ġworld(16)] untruncated (2 tokens).
    // With max_seq_len=1, the tokenizer truncates to 1 token but must
    // still report the untruncated count via pre_truncation_len -- the
    // context-window admission guard in serve/embeddings.rs compares
    // against this field, not real_length, and this is the collision
    // case where the tokenizer's own cap coincides with the model limit.
    let tokenizer = synthetic_bpe().with_max_seq_len(1);
    let input = tokenizer.tokenize("hello world");
    assert_eq!(input.real_length, 1);
    assert_eq!(
        input.pre_truncation_len, 2,
        "pre_truncation_len must report the untruncated token count"
    );
    assert!(input.pre_truncation_len > input.real_length);
}

#[test]
fn test_bpe_tokenize_batch_pads_to_batch_max() {
    let tokenizer = synthetic_bpe();
    let batch = tokenizer.tokenize_batch(&["hello", "hello world"]);
    assert_eq!(batch[0].input_ids.len(), 2);
    assert_eq!(batch[1].input_ids.len(), 2);
    assert_eq!(batch[0].attention_mask, vec![1, 0]);
    assert_eq!(batch[1].attention_mask, vec![1, 1]);
}

#[test]
fn test_bpe_decode_roundtrip() {
    let tokenizer = synthetic_bpe();
    // Mirrors test_bpe_merge_hello_world: "hello world" → [11, 16].
    let ids = tokenizer.tokenize_to_ids("hello world");
    assert_eq!(ids, vec![11, 16]);
    // Regression: decode must reverse the byte-level encoding (the "Ġ"
    // prefix maps back to a space), not return an empty string — the
    // retired generic detokenize block discarded the text entirely.
    assert_eq!(tokenizer.decode(&ids), Some("hello world".to_string()));
    assert_eq!(tokenizer.decode(&[]), Some(String::new()));
}

fn non_ascii_added_tokenizer() -> BpeTokenizer {
    let json = r#"{
            "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3,"e":4},"merges":[]},
            "added_tokens":[
                {"id":100,"content":"好","special":false},
                {"id":101,"content":"café","special":false}
            ]
        }"#;
    BpeTokenizer::from_tokenizer_json_str(json).unwrap()
}

#[test]
fn added_token_id_is_below_reported_vocab_size() {
    let json = r#"{
        "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "added_tokens":[{"id":1,"content":"<extra>","special":false}]
    }"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    let base = tokenizer.tokenize("a");
    assert_eq!(&base.input_ids[..base.real_length], &[0]);
    assert!((base.input_ids[0] as usize) < tokenizer.vocab_size());
    let added = tokenizer.tokenize("<extra>");
    assert_eq!(&added.input_ids[..added.real_length], &[1]);
    assert!((added.input_ids[0] as usize) < tokenizer.vocab_size());
}

#[test]
fn added_token_id_is_below_trait_vocab_size() {
    let json = r#"{
        "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "added_tokens":[{"id":1,"content":"<extra>","special":false}]
    }"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    let tokenizer: &dyn Tokenizer = &tokenizer;
    let input = tokenizer.tokenize("<extra>");
    assert_eq!(&input.input_ids[..input.real_length], &[1]);
    assert!((input.input_ids[0] as usize) < tokenizer.vocab_size());
}

#[test]
fn added_token_span_accepts_extension_and_rejects_cap() {
    let allowed = r#"{
        "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "added_tokens":[{"id":2,"content":"<extra>","special":false}]
    }"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(allowed).unwrap();
    assert_eq!(tokenizer.vocab_size(), 3);
    let input = tokenizer.tokenize("<extra>");
    assert_eq!(&input.input_ids[..input.real_length], &[2]);

    let at_cap = r#"{
        "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "added_tokens":[{"id":32,"content":"<extra>","special":false}]
    }"#;
    assert!(BpeTokenizer::from_tokenizer_json_str(at_cap).is_err());
}

#[test]
fn added_bound_survives_rebuilds_without_changing_base_metadata() {
    use crate::common::TokenizerPolicyValue as V;

    let json = r#"{
        "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "added_tokens":[{"id":1,"content":"<extra>","special":false}]
    }"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    let resized = tokenizer.with_max_seq_len(16);
    let changed_unk = tokenizer.with_unk_token("a");
    let with_eos = tokenizer.clone().with_add_eos();
    for candidate in [&tokenizer, &resized, &changed_unk, &with_eos] {
        assert_eq!(candidate.vocab_size(), 2);
        assert!(
            candidate
                .embedding_settings()
                .unwrap()
                .contains(&("vocab_size".into(), V::Unsigned(1)))
        );
    }
    let mut original = tokenizer.embedding_settings().unwrap();
    let mut after_resize = resized.embedding_settings().unwrap();
    original.retain(|(key, _)| key != "max_seq_len");
    after_resize.retain(|(key, _)| key != "max_seq_len");
    assert_eq!(original, after_resize);
}

#[test]
fn template_eos_and_padding_require_mapped_ids() {
    let mapped = r#"{
        "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "added_tokens":[
            {"id":1,"content":"<pad>","special":true},
            {"id":2,"content":"<eos>","special":true}
        ],
        "post_processor":{"type":"TemplateProcessing",
            "single":[{"Sequence":{"id":"A"}},{"SpecialToken":{"id":"<eos>"}}],
            "special_tokens":{"<eos>":{"id":"<eos>","ids":[2],"tokens":["<eos>"]}}
        }
    }"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(mapped)
        .unwrap()
        .with_max_seq_len(4);
    let input = tokenizer.tokenize("a");
    assert_eq!(input.input_ids, vec![0, 2, 1, 1]);
    assert_eq!(tokenizer.vocab_size(), 3);

    let unmapped_eos = mapped.replace("\"ids\":[2]", "\"ids\":[3]");
    assert!(BpeTokenizer::from_tokenizer_json_str(&unmapped_eos).is_err());
}

#[test]
fn declared_padding_requires_a_mapped_id_and_token() {
    let base = r#"{
        "model":{"type":"BPE","vocab":{"a":0,"<pad>":1},"merges":[]},
        "added_tokens":[{"id":2,"content":"<extra>","special":true}],
        "padding":PADDING
    }"#;
    for padding in [
        "null",
        r#"{"pad_id":1,"pad_token":"<pad>"}"#,
        r#"{"pad_id":2,"pad_token":"<extra>"}"#,
        r#"{"strategy":"BatchLongest"}"#,
    ] {
        let json = base.replace("PADDING", padding);
        if let Err(err) = BpeTokenizer::from_tokenizer_json_str(&json) {
            panic!("{padding} must load: {err}");
        }
    }
    for (padding, expected) in [
        (
            r#"{"pad_id":7,"pad_token":"<pad>"}"#,
            "BPE padding pad_id 7 has no vocabulary or added-token mapping",
        ),
        (
            r#"{"pad_id":1,"pad_token":"[PAD]"}"#,
            "BPE padding pad_token \"[PAD]\" has no vocabulary or added-token mapping",
        ),
        (
            r#"{"pad_id":"1"}"#,
            "BPE padding.pad_id must be a token id or null",
        ),
        (
            r#"{"pad_token":1}"#,
            "BPE padding.pad_token must be a string or null",
        ),
        (r#""right""#, "BPE padding must be an object or null"),
    ] {
        let json = base.replace("PADDING", padding);
        let Err(err) = BpeTokenizer::from_tokenizer_json_str(&json) else {
            panic!("{padding} must be refused");
        };
        assert!(
            err.to_string().contains(expected),
            "{padding}: unexpected error: {err}"
        );
    }
}

#[test]
fn a_declared_pad_id_pads_in_place_of_the_derived_one() {
    let base = r#"{
        "model":{"type":"BPE","vocab":{"a":0,"<pad>":1},"merges":[]},
        "added_tokens":[{"id":2,"content":"<extra>","special":true}],
        "padding":PADDING
    }"#;
    for (padding, pad) in [
        ("null", 1),
        (r#"{"strategy":"BatchLongest"}"#, 1),
        (r#"{"pad_token":"<extra>"}"#, 1),
        (r#"{"pad_id":2,"pad_token":"<extra>"}"#, 2),
        (r#"{"pad_id":0,"pad_token":"a"}"#, 0),
    ] {
        let tokenizer = BpeTokenizer::from_tokenizer_json_str(&base.replace("PADDING", padding))
            .unwrap()
            .with_max_seq_len(3);
        let input = tokenizer.tokenize("a");
        assert_eq!(input.input_ids, vec![0, pad, pad], "{padding}");
        assert_eq!(input.attention_mask, vec![1, 0, 0], "{padding}");
    }
}

#[test]
fn empty_content_added_token_neither_bounds_nor_maps_ids() {
    let json = r#"{
        "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "added_tokens":[{"id":1000,"content":"","special":true}]
    }"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json)
        .expect("an empty-content added token is dropped, so its id is not range-checked");
    assert_eq!(tokenizer.vocab_size(), 1);

    let templated = r#"{
        "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "added_tokens":[{"id":1,"content":"","special":true}],
        "post_processor":{"type":"TemplateProcessing",
            "single":[{"Sequence":{"id":"A"}},{"SpecialToken":{"id":"<eos>"}}],
            "special_tokens":{"<eos>":{"id":"<eos>","ids":[1],"tokens":["<eos>"]}}
        }
    }"#;
    let Err(err) = BpeTokenizer::from_tokenizer_json_str(templated) else {
        panic!("a template id declared only by an empty-content entry is unmapped");
    };
    assert!(
        err.to_string()
            .contains("BPE template EOS ID 1 has no vocabulary or added-token mapping"),
        "unexpected error: {err}"
    );
}

#[test]
fn sparse_vocabulary_without_padding_token_pads_with_zero() {
    let json = r#"{"model":{"type":"BPE","vocab":{"a":7},"merges":[]}}"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json)
        .unwrap()
        .with_max_seq_len(3);
    let input = tokenizer.tokenize("a");
    assert_eq!(input.input_ids, vec![7, 0, 0]);
    assert_eq!(input.real_length, 1);
    assert_eq!(tokenizer.vocab_size(), 8);
}

#[test]
#[ignore = "requires local qwen3.5-0.8b and qwen3-embedding-0.6b tokenizer.json fixtures"]
fn local_qwen_added_tokens_fit_reported_bound() {
    let home =
        std::env::var_os("HOME").expect("HOME is required to locate Qwen tokenizer fixtures");
    for (model, expected_bound) in [
        ("qwen3.5-0.8b", 248070usize),
        ("qwen3-embedding-0.6b", 151669usize),
    ] {
        let path = std::path::PathBuf::from(&home)
            .join(".lattice/models")
            .join(model)
            .join("tokenizer.json");
        let tokenizer = BpeTokenizer::from_tokenizer_json(&path).unwrap_or_else(|error| {
            panic!(
                "failed to load required fixture {}: {error}",
                path.display()
            )
        });
        let input = tokenizer.tokenize("<|im_start|>");
        assert!(input.real_length > 0);
        assert_eq!(tokenizer.vocab_size(), expected_bound);
        assert!((input.input_ids[0] as usize) < tokenizer.vocab_size());
        eprintln!("checked {}", path.display());
    }
}

#[test]
fn max_token_byte_span_covers_special_and_added_token_content() {
    let json = r#"{
            "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
            "added_tokens":[
                {"id":1,"content":"<|control|>","special":true},
                {"id":2,"content":"<|rendered extra|>","special":false}
            ]
        }"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(
        tokenizer.max_token_byte_span(),
        "<|rendered extra|>".len(),
        "the longest special or added token's content must set the span"
    );
    let plain = BpeTokenizer::from_tokenizer_json_str(
        r#"{"model":{"type":"BPE","vocab":{"a":0,"ab":1},"merges":["a b"]}}"#,
    )
    .unwrap();
    assert_eq!(plain.max_token_byte_span(), 2);
}

#[test]
fn decode_and_incremental_detokenize_render_non_ascii_added_tokens() {
    use crate::detokenize::IncrementalDetokenizer;

    let tokenizer = non_ascii_added_tokenizer();
    assert_eq!(
        tokenizer.token_bytes_for_id(100).as_deref(),
        Some("好".as_bytes())
    );
    assert_eq!(
        tokenizer.token_bytes_for_id(101).as_deref(),
        Some("café".as_bytes())
    );
    assert_eq!(tokenizer.decode(&[100, 101]), Some("好café".to_string()));

    let mut detok = IncrementalDetokenizer::new();
    let mut text = String::new();
    for id in [100, 101] {
        text.push_str(&detok.push(&tokenizer, id));
    }
    text.push_str(&detok.finish());
    assert_eq!(text, "好café");
}

#[test]
fn test_decode_renders_nonspecial_added_tokens() {
    // Regression (qwen3.6-27b think-tag bug): added tokens with special=false
    // (`</think>`, `<tool_call>`, FIM markers) live BEYOND the base vocab range,
    // so before the fix `token_for_id` returned None and they decoded to the
    // empty string — silently swallowed from the output stream even though the
    // model sampled them correctly. They must now render as their literal text.
    // special=true markers (im_end-style) must STILL be swallowed.
    let mut vocab = HashMap::new();
    for (s, i) in [("a", 0u32), ("b", 1), ("c", 2)] {
        vocab.insert(s.to_string(), i);
    }
    // rendered_added = the special=false subset (content -> id), ids past base max.
    let mut rendered = HashMap::new();
    rendered.insert(100u32, "</think>".to_string());
    rendered.insert(101u32, "<think>".to_string());
    rendered.insert(102u32, "<tool_call>".to_string());

    let tokenizer = BpeTokenizer::from_vocab_and_merges_with_config(
        vocab,
        Vec::new(),
        BpeOptions {
            added_tokens: HashMap::new(),
            rendered_added: rendered,
            declared_added_ids: &[],
            cache_capacity: DEFAULT_BPE_CACHE_CAPACITY,
            max_seq_len: DEFAULT_BPE_MAX_SEQ_LEN,
            ignore_merges: false,
        },
    )
    .expect("construct tokenizer with rendered added tokens");

    assert_eq!(tokenizer.special_token_id("</think>"), None);
    assert_eq!(tokenizer.token_ids_for_content("</think>"), vec![100]);

    // special=false added tokens render verbatim (byte-level decode is identity
    // for printable ASCII).
    assert_eq!(tokenizer.decode(&[101]), Some("<think>".to_string()));
    assert_eq!(tokenizer.decode(&[100]), Some("</think>".to_string()));
    assert_eq!(tokenizer.decode(&[102]), Some("<tool_call>".to_string()));
    // Mixed with base content tokens, in stream order.
    assert_eq!(
        tokenizer.decode(&[0, 1, 100, 2]),
        Some("ab</think>c".to_string())
    );
    // An id present in neither base vocab nor the rendered set (e.g. a
    // special=true marker) stays swallowed — token_for_id returns None.
    assert_eq!(tokenizer.decode(&[200]), Some(String::new()));

    // The incremental streaming detokenizer must agree byte-for-byte.
    use crate::detokenize::IncrementalDetokenizer;
    let mut detok = IncrementalDetokenizer::new();
    let mut out = String::new();
    for id in [0u32, 100, 1] {
        out.push_str(&detok.push(&tokenizer, id));
    }
    out.push_str(&detok.finish());
    assert_eq!(out, "a</think>b");
}

/// `token_ids_for_content` must resolve a marker from each of its three
/// tiers. The `vocab` and `added_render` tiers are the load-bearing ones:
/// `special_token_id` alone covers only the `special_tokens` tier, so a
/// marker declared as an ordinary vocab entry or as a `special: false`
/// added token resolves to `None` through that older path -- which is
/// exactly how an active reasoning budget became a silent no-op.
#[test]
fn token_ids_for_content_resolves_special_vocab_and_added_render_tiers() {
    let mut vocab = HashMap::new();
    vocab.insert("a".to_string(), 0u32);
    // Tier 2: a marker declared as an ordinary base-vocabulary entry.
    vocab.insert("</think>".to_string(), 7u32);

    let mut specials = HashMap::new();
    // Tier 1: the classic special-token table entry.
    specials.insert("<|im_end|>".to_string(), 20u32);

    let mut rendered = HashMap::new();
    // Tier 3: a `special: false` added token, absent from both maps above.
    rendered.insert(30u32, "<tool_call>".to_string());

    let tokenizer = BpeTokenizer::from_vocab_and_merges_with_config(
        vocab,
        Vec::new(),
        BpeOptions {
            added_tokens: specials,
            rendered_added: rendered,
            declared_added_ids: &[],
            cache_capacity: DEFAULT_BPE_CACHE_CAPACITY,
            max_seq_len: DEFAULT_BPE_MAX_SEQ_LEN,
            ignore_merges: false,
        },
    )
    .expect("construct three-tier tokenizer");

    assert_eq!(tokenizer.token_ids_for_content("<|im_end|>"), vec![20]);

    // Tiers 2 and 3 are invisible to `special_token_id`.
    assert_eq!(tokenizer.special_token_id("</think>"), None);
    assert_eq!(tokenizer.token_ids_for_content("</think>"), vec![7]);
    assert_eq!(tokenizer.special_token_id("<tool_call>"), None);
    assert_eq!(tokenizer.token_ids_for_content("<tool_call>"), vec![30]);

    // A spelling present in no tier resolves to None rather than to some
    // near-miss entry.
    assert!(tokenizer.token_ids_for_content("<think>").is_empty());
}

/// One spelling can carry DIFFERENT ids in two tiers, and the single-id
/// lookup necessarily discards all but the first.
///
/// This is not exotic: `vocab` and `rendered_added` are independent
/// constructor inputs with nothing reconciling them, and added-token ids
/// deliberately live beyond the base vocabulary range, so a marker declared
/// in both is guaranteed to have two ids rather than one. The tier test
/// above cannot catch it because every spelling there appears in exactly one
/// tier -- it would pass unchanged against a lookup with no notion of
/// ambiguity at all.
#[test]
fn token_ids_for_content_reports_every_id_sharing_one_spelling() {
    let mut vocab = HashMap::new();
    vocab.insert("a".to_string(), 0u32);
    vocab.insert("</think>".to_string(), 7u32);

    let mut rendered = HashMap::new();
    // The same rendered spelling, at the id an added token would really get.
    rendered.insert(100u32, "</think>".to_string());

    let tokenizer = BpeTokenizer::from_vocab_and_merges_with_config(
        vocab,
        Vec::new(),
        BpeOptions {
            added_tokens: HashMap::new(),
            rendered_added: rendered,
            declared_added_ids: &[],
            cache_capacity: DEFAULT_BPE_CACHE_CAPACITY,
            max_seq_len: DEFAULT_BPE_MAX_SEQ_LEN,
            ignore_merges: false,
        },
    )
    .expect("construct colliding-spelling tokenizer");

    assert_eq!(tokenizer.token_ids_for_content("</think>"), vec![7, 100]);

    // Tier precedence still decides which id comes first, so a caller that
    // took only the head would silently drop id 100 here. That discard is
    // the reason the resolver refuses this tokenizer rather than resolving
    // it, and the reason no single-id accessor survives on this type.
    assert_eq!(tokenizer.token_ids_for_content("</think>")[0], 7);

    // Unambiguous spellings return exactly one id, so the ambiguity signal
    // is a real discriminator and not something every lookup trips.
    assert_eq!(tokenizer.token_ids_for_content("a"), vec![0]);
    assert!(tokenizer.token_ids_for_content("<think>").is_empty());
}

#[test]
fn test_from_tokenizer_json_renders_real_qwen_think_tags() {
    // End-to-end regression gate for the qwen3.6 think-tag detok bug, driving
    // the REAL public loader (`from_tokenizer_json_str`) with the EXACT added-token
    // ids and special flags from the shipped qwen tokenizer.json (verified identical
    // on both qwen3.5-0.8b and qwen3.6-27b): `<think>`=248068, `</think>`=248069 are
    // special=false and live FAR above the base vocab max (248043). This exercises
    // the full wiring parse_rendered_added_tokens → added_render → append_token_bytes →
    // decode; a token-level parity gate (e2e-parity compares token IDS) is BLIND to
    // this class because the ids matched while the rendered text dropped the tag.
    use std::fmt::Write as _;
    let mut json = String::from(r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1"#);
    for id in 2..padded_fixture_vocab_len(2, &[248045, 248046, 248058, 248068, 248069]) {
        write!(&mut json, r#","fixture{id}":{id}"#).unwrap();
    }
    json.push_str(
        r#"},"merges":[]},
            "added_tokens": [
                {"id": 248045, "content": "<|im_start|>", "special": true},
                {"id": 248046, "content": "<|im_end|>", "special": true},
                {"id": 248058, "content": "<tool_call>", "special": false},
                {"id": 248068, "content": "<think>", "special": false},
                {"id": 248069, "content": "</think>", "special": false}
            ]
        }"#,
    );
    let tokenizer =
        BpeTokenizer::from_tokenizer_json_str(&json).expect("load tokenizer.json fixture");

    // special=false think/tool tags render verbatim (the bug: these were swallowed).
    assert_eq!(tokenizer.decode(&[248069]), Some("</think>".to_string()));
    assert_eq!(tokenizer.decode(&[248068]), Some("<think>".to_string()));
    assert_eq!(tokenizer.decode(&[248058]), Some("<tool_call>".to_string()));
    // special=true chat-control markers stay swallowed (HF skip_special_tokens=True).
    assert_eq!(tokenizer.decode(&[248046]), Some(String::new()));
    assert_eq!(tokenizer.decode(&[248045]), Some(String::new()));
    // A close tag mid-stream between base content tokens renders in order.
    assert_eq!(
        tokenizer.decode(&[0, 248069, 1]),
        Some("a</think>b".to_string())
    );
}

#[test]
fn test_bpe_duplicate_merge_keeps_first_rank() {
    // Regression (#259): a duplicate merge pair must keep its FIRST rank.
    // First-wins: a+b (rank 0) merges before b+c (rank 1) → ["ab","c"].
    // The old last-wins overwrite demoted a+b to rank 2 → ["a","bc"].
    let mut vocab = HashMap::new();
    for (s, i) in [("a", 0u32), ("b", 1), ("c", 2), ("ab", 3), ("bc", 4)] {
        vocab.insert(s.to_string(), i);
    }
    let merges = vec![
        ("a".to_string(), "b".to_string()),
        ("b".to_string(), "c".to_string()),
        ("a".to_string(), "b".to_string()),
    ];
    let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab, merges).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("abc"), vec![3, 2]);
}

#[test]
fn test_bpe_partial_byte_fallback_rolls_back() {
    // Regression (#259): a merged token absent from vocab whose chars only
    // partially resolve must roll back and emit a single <unk>, not leave
    // the resolved id orphaned. "ab" merges to "ab" (not in vocab); 'a'
    // resolves but 'b' does not → must be [<unk>]=[1], not [id(a),<unk>].
    let mut vocab = HashMap::new();
    vocab.insert("a".to_string(), 0u32);
    vocab.insert("<unk>".to_string(), 1u32);
    let merges = vec![("a".to_string(), "b".to_string())];
    let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab, merges).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("ab"), vec![1]);
}

#[test]
fn test_non_boolean_special_flag_fails_closed_to_special() {
    // A `"special"` value that is present but not a JSON boolean (here, a
    // string) must fail closed to special rather than reading as `false`
    // via `unwrap_or` (#1722): the id must be masked exactly like an
    // explicit `special: true`, not rendered as literal text.
    let json = r#"{
            "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[]},
            "added_tokens":[{"id":50,"content":"<odd>","special":"true"}]
        }"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.token_bytes_for_id(50), None);
    assert_eq!(tokenizer.token_for_id(50), None);
    assert_eq!(tokenizer.decode(&[0, 50]), Some("a".to_string()));
}

#[test]
fn byte_alphabet_covers_exactly_the_gpt2_symbols() {
    let encoded = bytes_to_unicode();
    let mut reverse = HashMap::new();
    for byte in 0..=u8::MAX {
        let code = match byte {
            0..=32 => 256 + u32::from(byte),
            127..=160 => 289 + u32::from(byte - 127),
            173 => 323,
            _ => u32::from(byte),
        };
        let ch = char::from_u32(code).unwrap();
        assert_eq!(encoded[usize::from(byte)], ch);
        assert!(reverse.insert(ch, byte).is_none());
    }
    for ch in ('\0'..='\u{144}').chain(['好', '🦀', char::MAX]) {
        assert_eq!(decoded_byte(ch), reverse.get(&ch).copied(), "{ch:?}");
    }
    assert_eq!(byte_decode_token_bytes("a好Ġb"), b"a b");
    assert_eq!(byte_decode_token("a好Ġb"), "a b");
    assert_eq!(byte_decode_token_bytes("ÿ"), [255]);
    assert_eq!(byte_decode_token("ÿ"), "\u{fffd}");
    assert_eq!(crate::__internal::bytes_to_unicode(), encoded);
}

#[test]
fn invalid_suffix_leaves_previously_decoded_bytes_intact() {
    let vocab = HashMap::from([("valid好".to_string(), 0)]);
    let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab, Vec::new()).unwrap();
    let mut out = b"earlier".to_vec();
    assert!(!tokenizer.append_token_bytes(0, &mut out));
    assert_eq!(out, b"earlier");
}

#[test]
fn test_base_vocab_token_with_unmappable_char_masked_not_rejected() {
    // Regression (#1722): `byte_decode_token_bytes`'s `filter_map`
    // silently drops any character outside the 256-entry GPT-2 byte-level
    // alphabet, so a base-vocab token containing one unmappable character
    // among otherwise-mappable ones used to decode to only the mappable
    // remainder -- which can collide with an unrelated token that spells
    // that same remainder outright. Construction must still succeed (a
    // hard rejection here broke every non-byte-level test/synthetic
    // vocabulary across the crate, e.g. a raw `" "` token id); instead the
    // whole token is masked to no bytes, exactly like a special id.
    //
    // id 0 "a" is fully mappable. id 1 "好a" mixes one unmappable
    // character ('好', U+597D, not one of the 256 GPT-2 byte-level
    // characters) with a mappable one. Under the old partial-decode bug,
    // id 1 would decode to the same single byte as id 0 ('a' -> 97) --
    // exactly the collision this fix closes.
    let mut vocab = HashMap::new();
    vocab.insert("a".to_string(), 0u32);
    vocab.insert("好a".to_string(), 1u32);
    let tokenizer = BpeTokenizer::from_vocab_and_merges(vocab, Vec::new())
        .expect("a non-byte-level base-vocab token must not be refused at construction");

    assert_eq!(tokenizer.token_bytes_for_id(0), Some(vec![b'a']));
    assert_eq!(
        tokenizer.token_bytes_for_id(1),
        None,
        "a base-vocab token with any unmappable character must mask to no bytes"
    );

    let vocab_bytes = tokenizer.vocab_bytes(2).unwrap();
    assert!(
        vocab_bytes[1].is_empty(),
        "masked id must get an empty vocab_bytes entry, got {:?}",
        vocab_bytes[1]
    );
    assert_ne!(
        vocab_bytes[0], vocab_bytes[1],
        "the masked id must not collide with the mappable token spelling its surviving bytes"
    );

    assert_eq!(tokenizer.decode(&[1]), Some(String::new()));
    assert_eq!(tokenizer.decode(&[0, 1]), Some("a".to_string()));
}

#[test]
fn bpe_template_processing_prepends_declared_bos() {
    let json = r#"{
      "model":{"type":"BPE","vocab":{"a":0,"<bos>":1},"merges":[]},
      "post_processor":{
        "type":"TemplateProcessing",
        "single":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],
        "special_tokens":{"<bos>":{"id":"<bos>","ids":[1],"tokens":["<bos>"]}}
      }
    }"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("a"), vec![1, 0]);
    let settings = tokenizer.embedding_settings().unwrap();
    assert!(settings.contains(&(
        "program".into(),
        crate::common::TokenizerPolicyValue::String("bpe-single-v3".into()),
    )));
    assert!(settings.contains(&(
        "add_bos".into(),
        crate::common::TokenizerPolicyValue::Boolean(true),
    )));
    for clone in [
        tokenizer.clone(),
        tokenizer.with_max_seq_len(64),
        tokenizer.with_unk_token("<missing>"),
        tokenizer.clone().with_add_eos(),
        tokenizer.clone().with_eos_id(1),
        tokenizer
            .clone()
            .with_pre_tokenize_mode(PreTokenizeMode::Gpt4Regex),
    ] {
        assert_eq!(clone.tokenize_to_ids("a")[0], 1);
    }
}

#[test]
fn bpe_template_bos_requires_a_mapped_id() {
    let json = r#"{
      "model":{"type":"BPE","vocab":{"a":0,"<bos>":1},"merges":[]},
      "post_processor":{
        "type":"TemplateProcessing",
        "single":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],
        "special_tokens":{"<bos>":{"id":"<bos>","ids":[5],"tokens":["<bos>"]}}
      }
    }"#;
    let Err(error) = BpeTokenizer::from_tokenizer_json_str(json) else {
        panic!("an unmapped template BOS id must be refused");
    };
    assert!(
        error
            .to_string()
            .contains("BPE template BOS ID 5 has no vocabulary or added-token mapping"),
        "unexpected error: {error}"
    );
}

#[test]
fn bpe_template_bos_accepts_an_added_id_displaced_by_duplicate_content() {
    let json = r#"{
      "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
      "added_tokens":[
        {"id":5,"content":"<s>","special":true},
        {"id":1,"content":"<s>","special":true}
      ],
      "post_processor":{
        "type":"TemplateProcessing",
        "single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],
        "special_tokens":{"<s>":{"id":"<s>","ids":[5],"tokens":["<s>"]}}
      }
    }"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json)
        .expect("a template BOS id declared in added_tokens must load");
    assert_eq!(tokenizer.tokenize_to_ids("a"), vec![5, 0]);
    assert_eq!(tokenizer.vocab_size(), 6);
}

#[test]
fn bpe_template_eos_accepts_an_added_id_displaced_by_duplicate_content() {
    let json = r#"{
      "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
      "added_tokens":[
        {"id":5,"content":"</s>","special":false},
        {"id":1,"content":"</s>","special":false}
      ],
      "post_processor":{
        "type":"TemplateProcessing",
        "single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],
        "special_tokens":{"</s>":{"id":"</s>","ids":[5],"tokens":["</s>"]}}
      }
    }"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json)
        .expect("a template EOS id declared in added_tokens must load");
    assert_eq!(tokenizer.tokenize_to_ids("a"), vec![0, 5]);
    assert_eq!(tokenizer.vocab_size(), 6);
}

#[test]
fn bpe_added_id_bound_covers_ids_displaced_by_duplicate_content() {
    let json = r#"{
      "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
      "added_tokens":[
        {"id":1000,"content":"x","special":true},
        {"id":1,"content":"x","special":true}
      ]
    }"#;
    let Err(error) = BpeTokenizer::from_tokenizer_json_str(json) else {
        panic!("a declared added-token id past the slot bound must be refused");
    };
    assert!(
        error
            .to_string()
            .contains("BPE added token ID 1000 out of range"),
        "unexpected error: {error}"
    );
}

#[test]
fn bpe_template_processing_without_prefix_keeps_existing_tokens() {
    let json = r#"{
      "model":{"type":"BPE","vocab":{"a":0,"<eos>":1},"merges":[]},
      "post_processor":{
        "type":"TemplateProcessing",
        "single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<eos>","type_id":0}}],
        "special_tokens":{"<eos>":{"id":"<eos>","ids":[1],"tokens":["<eos>"]}}
      }
    }"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("a"), vec![0, 1]);
}

#[test]
#[ignore = "requires LATTICE_QWEN_TOKENIZER_JSON pointing to Qwen3-Embedding-0.6B tokenizer.json"]
fn bpe_real_qwen_embedding_template_remains_unchanged() {
    let path = std::env::var("LATTICE_QWEN_TOKENIZER_JSON").expect("set real Qwen tokenizer path");
    let tokenizer = BpeTokenizer::from_tokenizer_json(std::path::Path::new(&path)).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("a"), vec![64, 151643]);
}

#[test]
fn bpe_template_bos_survives_max_sequence_rebuild() {
    let json = r#"{
      "model":{"type":"BPE","vocab":{"a":0,"<bos>":1},"merges":[]},
      "post_processor":{
        "type":"TemplateProcessing",
        "single":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],
        "special_tokens":{"<bos>":{"id":"<bos>","ids":[1],"tokens":["<bos>"]}}
      }
    }"#;
    let rebuilt = BpeTokenizer::from_tokenizer_json_str(json)
        .unwrap()
        .with_max_seq_len(8);
    assert_eq!(rebuilt.tokenize_to_ids("a"), vec![1, 0]);
}

/// The o200k-style pattern of a published looped mixture-of-experts model.
#[cfg(feature = "declared-patterns")]
const O200K_STYLE_SPLIT_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[cfg(feature = "declared-patterns")]
fn declared_pieces(pattern: &str, text: &str) -> Vec<String> {
    DeclaredSplit::compile(pattern)
        .unwrap_or_else(|e| panic!("{pattern:?} must compile: {e}"))
        .split(text)
}

fn split_node_json(pattern: &str) -> String {
    format!(
        r#"{{"type":"Split","pattern":{{"Regex":"{}"}},"behavior":"Isolated","invert":false}}"#,
        pattern.replace('\\', "\\\\")
    )
}

fn contraction_tokenizer(pattern: &str) -> BpeTokenizer {
    let split = split_node_json(pattern);
    let json = format!(
        r#"{{"model":{{"type":"BPE","vocab":{{"don't":0,"don":1,"'t":2,"d":3,"o":4,"n":5,"'":6,"t":7}},"merges":[],"ignore_merges":true}},"pre_tokenizer":{{"type":"Sequence","pretokenizers":[{split},{{"type":"ByteLevel","use_regex":false}}]}}}}"#
    );
    BpeTokenizer::from_tokenizer_json_str(&json)
        .unwrap_or_else(|e| panic!("{pattern:?} must load: {e}"))
}

#[cfg(feature = "declared-patterns")]
#[test]
fn declared_split_runs_an_o200k_style_pattern() {
    for (text, expected) in [
        ("Hello world", vec!["Hello", " world"]),
        ("helloWorld", vec!["hello", "World"]),
        ("12345", vec!["123", "45"]),
        ("don't", vec!["don't"]),
        ("a  b", vec!["a", " ", " b"]),
        ("a \nb", vec!["a", " \n", "b"]),
        ("a  ", vec!["a", "  "]),
        ("x+/\n", vec!["x", "+/\n"]),
    ] {
        assert_eq!(
            declared_pieces(O200K_STYLE_SPLIT_PATTERN, text),
            expected,
            "{text:?}"
        );
    }
}

#[cfg(feature = "declared-patterns")]
#[test]
fn declared_split_of_the_qwen2_pattern_matches_the_hand_written_splitter() {
    for text in [
        "Hello world",
        "helloWorld",
        "12345",
        "don't stop",
        "I'LL be",
        "a  b",
        "a \nb",
        "a  ",
        "  lead",
        "tab\there",
        "x+/\n",
        "end.\n\n",
        "x\n    \ny",
        "a\r\n \r\n\tb",
        "na\u{ef}ve caf\u{e9}",
        "\u{65e5}\u{672c}\u{8a9e}",
    ] {
        assert_eq!(
            declared_pieces(QWEN2_SPLIT_PATTERN, text),
            gpt4_regex_pretokenize(text),
            "{text:?}"
        );
    }
}

#[cfg(feature = "declared-patterns")]
#[test]
fn declared_split_keeps_combining_marks_in_a_qwen35_word() {
    // DEVANAGARI LETTER KA followed by the spacing vowel sign I (a mark).
    let text = "\u{915}\u{93f}";
    assert_eq!(declared_pieces(QWEN35_SPLIT_PATTERN, text), vec![text]);
    assert_eq!(qwen35_pretokenize(text), vec![text]);
    assert_eq!(gpt4_regex_pretokenize(text), vec!["\u{915}", "\u{93f}"]);
}

#[cfg(feature = "declared-patterns")]
#[test]
fn declared_split_of_the_qwen35_pattern_matches_the_hand_written_splitter() {
    for text in [
        "Hello world",
        "helloWorld",
        "12345",
        "don't stop",
        "I'LL be",
        "a  b",
        "a \nb",
        "a  ",
        "  lead",
        "tab\there",
        "x+/\n",
        "end.\n\n",
        "na\u{ef}ve caf\u{e9}",
        "cafe\u{301} au lait",
        "\u{65e5}\u{672c}\u{8a9e}",
        "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{926}\u{941}\u{928}\u{93f}\u{92f}\u{93e}\u{964}",
        "\u{645}\u{64e}\u{631}\u{652}\u{62d}\u{64e}\u{628}\u{64b}\u{627}",
        "\u{301}abc",
        " \u{301}a",
        "1\u{301}2",
        "!!\u{301}",
        "\u{301}!",
        "\u{301}\n",
        "x\u{20dd} y",
        "a\u{fe0f}b",
        "'s\u{301}",
        "I'\u{301}ll",
    ] {
        assert_eq!(
            declared_pieces(QWEN35_SPLIT_PATTERN, text),
            qwen35_pretokenize(text),
            "{text:?}"
        );
    }
}

#[cfg(feature = "declared-patterns")]
#[test]
fn both_hand_written_splitters_match_their_declared_patterns_on_mixed_text() {
    // Letters, each kind of combining mark, each kind of number, punctuation,
    // symbols, whitespace including line breaks, and the contraction spellings.
    let alphabet: Vec<char> = "aZsdtlmrev'\u{e9}\u{301}\u{93f}\u{903}\u{20dd}\u{915}\u{65e5}\u{3042}7\u{663}\u{2167}\u{bd}.!-$\u{20ac}\u{1f600} \t\n\r\u{a0}\u{3000}\u{2028}_\u{200d}"
        .chars()
        .collect();
    let qwen35 = DeclaredSplit::compile(QWEN35_SPLIT_PATTERN).expect("Qwen3.5 pattern compiles");
    let qwen2 = DeclaredSplit::compile(QWEN2_SPLIT_PATTERN).expect("Qwen2 pattern compiles");
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..20_000 {
        let len = (next() % 12) as usize + 1;
        let text: String = (0..len)
            .map(|_| alphabet[(next() % alphabet.len() as u64) as usize])
            .collect();
        assert_eq!(qwen35.split(&text), qwen35_pretokenize(&text), "{text:?}");
        assert_eq!(
            qwen2.split(&text),
            gpt4_regex_pretokenize(&text),
            "{text:?}"
        );
    }
}

#[test]
fn the_qwen35_pattern_runs_the_hand_written_splitter() {
    let tokenizer = contraction_tokenizer(QWEN35_SPLIT_PATTERN);
    assert!(matches!(
        tokenizer.inner.pre_tokenize_mode,
        PreTokenizeMode::Qwen35
    ));
}

#[cfg(feature = "declared-patterns")]
#[test]
fn declared_split_leaves_the_lookahead_character_for_the_next_piece() {
    let pattern = r"\s+(?!\S)|\s+";
    assert_eq!(declared_pieces(pattern, "a  b"), vec!["a", " ", " ", "b"]);
    assert_eq!(declared_pieces(pattern, "a   "), vec!["a", "   "]);
}

#[cfg(feature = "declared-patterns")]
#[test]
fn declared_split_keeps_unmatched_text_as_pieces() {
    assert_eq!(declared_pieces("a", "xxaxx"), vec!["xx", "a", "xx"]);
    assert_eq!(declared_pieces("a", "xyz"), vec!["xyz"]);
}

#[cfg(feature = "declared-patterns")]
#[test]
fn declared_split_refuses_patterns_it_cannot_run() {
    for pattern in [
        r"(?<=a)b",
        r"(?:\s+(?!\S))",
        r"\s+(?!\S)|a|\s+(?!\S)",
        r"(a",
    ] {
        let Err(err) = DeclaredSplit::compile(pattern) else {
            panic!("{pattern:?} must be refused");
        };
        assert!(err.to_string().contains("cannot run"), "{err}");
    }
}

#[cfg(feature = "declared-patterns")]
#[test]
fn bpe_splits_by_the_declared_pattern_not_the_hand_written_one() {
    assert_eq!(
        contraction_tokenizer(QWEN2_SPLIT_PATTERN).tokenize_to_ids("don't"),
        vec![1, 2]
    );
    assert_eq!(
        contraction_tokenizer(O200K_STYLE_SPLIT_PATTERN).tokenize_to_ids("don't"),
        vec![0]
    );
}

#[cfg(feature = "declared-patterns")]
#[test]
fn bpe_reports_which_splitter_runs() {
    for (pattern, expected) in [
        (QWEN2_SPLIT_PATTERN, "gpt4-regex".to_string()),
        (
            QWEN35_SPLIT_PATTERN,
            format!("regex:{QWEN35_SPLIT_PATTERN}"),
        ),
        (
            O200K_STYLE_SPLIT_PATTERN,
            format!("regex:{O200K_STYLE_SPLIT_PATTERN}"),
        ),
    ] {
        let settings = contraction_tokenizer(pattern).embedding_settings().unwrap();
        assert!(
            settings.contains(&(
                "pretokenizer".into(),
                crate::common::TokenizerPolicyValue::String(expected.clone()),
            )),
            "{pattern:?} should report {expected:?}"
        );
    }
}

#[test]
fn bpe_refuses_split_shapes_it_does_not_run() {
    let isolated = split_node_json("a");
    for pre_tokenizer in [
        r#"{"type":"Split","pattern":{"Regex":"a"},"behavior":"Removed","invert":false}"#
            .to_string(),
        r#"{"type":"Split","pattern":{"Regex":"a"},"behavior":"Isolated","invert":true}"#
            .to_string(),
        r#"{"type":"Split","pattern":{"Regex":"a"},"invert":false}"#.to_string(),
        format!(r#"{{"type":"Sequence","pretokenizers":[{isolated},{isolated}]}}"#),
        split_node_json(r"(?<=a)b"),
    ] {
        let json = cross_space_merge_json(&pre_tokenizer);
        assert!(
            BpeTokenizer::from_tokenizer_json_str(&json).is_err(),
            "{pre_tokenizer} must be refused"
        );
    }
}

#[test]
fn text_encoded_without_added_tokens_keeps_an_added_token_spelling_as_text() {
    let json = r#"{"model":{"type":"BPE","vocab":{"<":0,"|":1,">":2,"a":3,"b":4},"merges":[]},"added_tokens":[{"id":5,"content":"<|a|>","special":true}]}"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("b<|a|>b"), vec![4, 5, 4]);
    assert_eq!(
        tokenizer.encode_text_without_added_tokens("b<|a|>b"),
        vec![4, 0, 1, 3, 1, 2, 4]
    );
    for text in ["ab", "b|a>", "<a"] {
        assert_eq!(
            tokenizer.encode_text_without_added_tokens(text),
            tokenizer.tokenize_to_ids(text),
            "{text}"
        );
    }
    assert!(tokenizer.encode_text_without_added_tokens("").is_empty());
}

#[test]
fn text_encoded_with_chosen_added_tokens_matches_only_those() {
    let json = r#"{"model":{"type":"BPE","vocab":{"<":0,"|":1,">":2,"a":3,"b":4},"merges":[]},"added_tokens":[{"id":5,"content":"<|a|>","special":true},{"id":6,"content":"<t>","special":false},{"id":7,"content":"<b>","special":false}]}"#;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(json).unwrap();
    let all = tokenizer.non_special_added_tokens(&[]);
    assert_eq!(all, vec![("<b>".to_owned(), 7), ("<t>".to_owned(), 6)]);
    let kept = tokenizer.non_special_added_tokens(&["<b>"]);
    assert_eq!(kept, vec![("<t>".to_owned(), 6)]);
    assert_eq!(
        tokenizer.encode_text_with_added_tokens("a<t><|a|><b>", &kept),
        vec![3, 6, 0, 1, 3, 1, 2, 0, 4, 2]
    );
    assert_eq!(
        tokenizer.encode_text_with_added_tokens("a<t>b<b>", &all),
        tokenizer.tokenize_to_ids("a<t>b<b>")
    );
    assert!(tokenizer.encode_text_with_added_tokens("", &all).is_empty());
}

/// A byte-level vocabulary holding `e` (0), the composed U+00E9 (1), U+0301 alone (2) and
/// each of their bytes, with `normalizer` set to the given JSON.
fn normalized_json(normalizer: &str) -> String {
    let table = bytes_to_unicode();
    let key = |text: &str| -> String { text.bytes().map(|b| table[usize::from(b)]).collect() };
    let mut pieces = vec!["e".to_string(), key("\u{e9}"), key("\u{301}")];
    pieces.extend(
        "\u{e9}\u{301}"
            .bytes()
            .map(|b| table[usize::from(b)].to_string()),
    );
    let vocab = pieces
        .iter()
        .enumerate()
        .map(|(id, piece)| format!(r#""{piece}":{id}"#))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        r#"{{"model":{{"type":"BPE","vocab":{{{vocab}}},"merges":[],"ignore_merges":true}},"normalizer":{normalizer}}}"#
    )
}

const NFC_NORMALIZERS: [&str; 2] = [
    r#"{"type":"NFC"}"#,
    r#"{"type":"Sequence","normalizers":[{"type":"NFC"}]}"#,
];

#[test]
fn bpe_applies_a_declared_nfc_normalizer_before_splitting() {
    let decomposed = "e\u{301}";
    let plain = BpeTokenizer::from_tokenizer_json_str(&normalized_json("null")).unwrap();
    assert_eq!(plain.tokenize_to_ids("\u{e9}"), vec![1]);
    assert_ne!(
        plain.tokenize_to_ids(decomposed),
        vec![1],
        "control: without a normalizer the decomposed form keeps its own ids"
    );
    for normalizer in NFC_NORMALIZERS {
        let tokenizer =
            BpeTokenizer::from_tokenizer_json_str(&normalized_json(normalizer)).unwrap();
        assert_eq!(
            tokenizer.tokenize_to_ids(decomposed),
            vec![1],
            "{normalizer}"
        );
        assert_eq!(tokenizer.tokenize_to_ids("\u{e9}"), vec![1], "{normalizer}");
        assert_eq!(tokenizer.tokenize_to_ids("ee"), vec![0, 0], "{normalizer}");
    }
}

#[test]
fn bpe_reports_a_normalizer_only_when_one_is_declared() {
    let nfc = (
        "normalizer".to_string(),
        crate::common::TokenizerPolicyValue::String("nfc".into()),
    );
    for normalizer in NFC_NORMALIZERS {
        let settings = BpeTokenizer::from_tokenizer_json_str(&normalized_json(normalizer))
            .unwrap()
            .embedding_settings()
            .unwrap();
        assert!(settings.contains(&nfc), "{normalizer}");
    }
    let null = normalized_json("null");
    let absent = null.replace(r#","normalizer":null"#, "");
    assert!(!absent.contains("normalizer"), "{absent}");
    for json in [absent, null] {
        let settings = BpeTokenizer::from_tokenizer_json_str(&json)
            .unwrap()
            .embedding_settings()
            .unwrap();
        assert!(
            settings.iter().all(|(key, _)| key != "normalizer"),
            "{json}"
        );
    }
}

/// A byte-level vocabulary holding each byte of `<>abce`, U+00E9 and U+0301 and no merges, with
/// `normalizer` and `added_tokens` set to the given JSON.
fn added_token_json(normalizer: &str, added_tokens: &str) -> String {
    let table = bytes_to_unicode();
    let mut pieces: Vec<char> = Vec::new();
    for byte in "<>abce\u{e9}\u{301}".bytes() {
        let piece = table[usize::from(byte)];
        if !pieces.contains(&piece) {
            pieces.push(piece);
        }
    }
    let vocab = pieces
        .iter()
        .enumerate()
        .map(|(id, piece)| format!(r#""{piece}":{id}"#))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        r#"{{"model":{{"type":"BPE","vocab":{{{vocab}}},"merges":[],"ignore_merges":true}},"normalizer":{normalizer},"added_tokens":{added_tokens}}}"#
    )
}

#[test]
fn bpe_matches_a_normalized_added_token_in_the_normalized_text() {
    let decomposed = "<e\u{301}>";
    let composed = "<\u{e9}>";
    let added = |flag: bool| {
        format!(r#"[{{"id":50,"content":"{decomposed}","special":false,"normalized":{flag}}}]"#)
    };
    for normalizer in NFC_NORMALIZERS {
        let tokenizer =
            BpeTokenizer::from_tokenizer_json_str(&added_token_json(normalizer, &added(true)))
                .unwrap();
        assert_eq!(
            tokenizer.tokenize_to_ids(composed),
            vec![50],
            "{normalizer}"
        );
        assert_eq!(
            tokenizer.tokenize_to_ids(decomposed),
            vec![50],
            "{normalizer}"
        );
        let expected = [
            tokenizer.tokenize_to_ids("a"),
            vec![50],
            tokenizer.tokenize_to_ids("b"),
        ]
        .concat();
        assert_eq!(
            tokenizer.tokenize_to_ids(&format!("a{composed}b")),
            expected,
            "{normalizer}"
        );

        let raw =
            BpeTokenizer::from_tokenizer_json_str(&added_token_json(normalizer, &added(false)))
                .unwrap();
        assert_eq!(raw.tokenize_to_ids(decomposed), vec![50], "{normalizer}");
        assert!(
            !raw.tokenize_to_ids(composed).contains(&50),
            "control: a raw-matched token is not found in text that matches it only after normalizing ({normalizer})"
        );
    }
}

#[test]
fn raw_spelling_precedes_nfc_added_tokens() {
    let added = r#"[{"id":50,"content":"A\u030a","special":false,"normalized":false},{"id":51,"content":"\u00c5","special":false,"normalized":true}]"#;
    for normalizer in NFC_NORMALIZERS {
        let bpe =
            BpeTokenizer::from_tokenizer_json_str(&added_token_json(normalizer, added)).unwrap();
        assert_eq!(bpe.tokenize_to_ids("A\u{30a}"), [50]);
        assert_eq!(bpe.tokenize_to_ids("\u{c5}"), [51]);
        assert_eq!(bpe.tokenize_to_ids("A\u{30a}\u{c5}"), [50, 51]);
    }
}

#[test]
fn bpe_matches_raw_added_tokens_before_normalized_ones() {
    let added = r#"[{"id":60,"content":"ab","special":false,"normalized":true},{"id":61,"content":"bc","special":false,"normalized":false}]"#;
    let tokenizer =
        BpeTokenizer::from_tokenizer_json_str(&added_token_json("null", added)).unwrap();
    let a = tokenizer.tokenize_to_ids("a");
    assert_eq!(a.len(), 1);
    assert_eq!(tokenizer.tokenize_to_ids("abc"), [a, vec![61]].concat());
    assert_eq!(tokenizer.tokenize_to_ids("abab"), vec![60, 60]);

    let both_raw = added.replace(r#""normalized":true"#, r#""normalized":false"#);
    let raw = BpeTokenizer::from_tokenizer_json_str(&added_token_json("null", &both_raw)).unwrap();
    assert_eq!(
        raw.tokenize_to_ids("abc"),
        [vec![60], raw.tokenize_to_ids("c")].concat(),
        "control: with both tokens raw-matched the leftmost match wins"
    );
}

#[test]
fn bpe_refuses_an_added_token_normalized_flag_that_is_not_a_boolean() {
    for flag in [r#""true""#, "1", "null"] {
        let added = format!(r#"[{{"id":60,"content":"ab","special":false,"normalized":{flag}}}]"#);
        match BpeTokenizer::from_tokenizer_json_str(&added_token_json("null", &added)) {
            Ok(_) => panic!("{flag} must be refused"),
            Err(error) => assert!(
                error.to_string().contains("normalized flag"),
                "{flag}: {error}"
            ),
        }
    }
}

#[test]
fn bpe_reports_normalized_added_tokens_only_when_declared() {
    use crate::common::TokenizerPolicyValue as V;
    let declared = r#"[{"id":60,"content":"ab","special":false,"normalized":true}]"#;
    let settings = BpeTokenizer::from_tokenizer_json_str(&added_token_json("null", declared))
        .unwrap()
        .embedding_settings()
        .unwrap();
    assert!(settings.contains(&("normalized_added.count".into(), V::Unsigned(1))));
    assert!(settings.contains(&("normalized_added.0.text".into(), V::String("ab".into()))));
    assert!(settings.contains(&("normalized_added.0.id".into(), V::Unsigned(60))));
    for added in [
        declared.replace("true", "false"),
        declared.replace(r#","normalized":true"#, ""),
    ] {
        assert!(!added.contains("true"), "{added}");
        let settings = BpeTokenizer::from_tokenizer_json_str(&added_token_json("null", &added))
            .unwrap()
            .embedding_settings()
            .unwrap();
        assert!(
            settings
                .iter()
                .all(|(key, _)| !key.starts_with("normalized_added")),
            "{added}"
        );
    }
}

#[test]
fn bpe_refuses_a_normalizer_it_does_not_implement() {
    for normalizer in [
        r#"{"type":"NFKC"}"#,
        r#"{"type":"NFD"}"#,
        r#"{"type":"Lowercase"}"#,
        r#"{"type":"Replace","pattern":{"String":" "},"content":"_"}"#,
        r#"{"type":"Sequence","normalizers":[{"type":"NFC"},{"type":"Lowercase"}]}"#,
        r#"{"type":"Sequence","normalizers":[]}"#,
        r#"{"normalizers":[{"type":"NFC"}]}"#,
    ] {
        match BpeTokenizer::from_tokenizer_json_str(&normalized_json(normalizer)) {
            Ok(_) => panic!("{normalizer} must be refused"),
            Err(error) => assert!(
                error.to_string().contains("unsupported BPE normalizer"),
                "{normalizer}: {error}"
            ),
        }
    }
}

#[test]
fn letter_and_mark_tests_match_the_regex_classes_on_every_scalar_value() {
    let letter = regex::Regex::new(r"\A\p{L}\z").expect("\\p{L} compiles");
    let letter_or_mark = regex::Regex::new(r"\A[\p{L}\p{M}]\z").expect("[\\p{L}\\p{M}] compiles");
    let mut buf = [0u8; 4];
    let (mut letters, mut marks) = (0usize, 0usize);
    for c in (0..=u32::from(char::MAX)).filter_map(char::from_u32) {
        let text = c.encode_utf8(&mut buf);
        let is_letter = letter.is_match(text);
        let is_letter_or_mark = letter_or_mark.is_match(text);
        assert_eq!(
            is_regex_letter(c),
            is_letter,
            "\\p{{L}} at U+{:04X}",
            u32::from(c)
        );
        assert_eq!(
            is_regex_letter_or_mark(c),
            is_letter_or_mark,
            "[\\p{{L}}\\p{{M}}] at U+{:04X}",
            u32::from(c)
        );
        letters += usize::from(is_letter);
        marks += usize::from(is_letter_or_mark && !is_letter);
    }
    assert!(
        letters > 100_000 && marks > 1_000,
        "{letters} letters and {marks} marks: the classes read as nearly empty"
    );
}

#[test]
fn merges_txt_preserves_hash_pairs_with_and_without_a_version_header() {
    let vocab = r###"{"#":0,"##":1,"!":2,"!!":3}"###;
    for merges in ["#version: 0.2\n# #\n! !\n", "# #\n! !\n"] {
        let tokenizer = BpeTokenizer::from_vocab_texts(vocab, merges, VocabFormat::Json).unwrap();
        assert_eq!(tokenizer.tokenize_to_ids("!!"), vec![3]);
        assert_eq!(tokenizer.tokenize_to_ids("##"), vec![1]);
        assert_eq!(parse_merges_txt(merges).len(), 2);
        assert!(tokenizer.embedding_settings().unwrap().contains(&(
            "hash_merges".into(),
            crate::common::TokenizerPolicyValue::Boolean(true),
        )));
    }
}

#[test]
fn merges_txt_keeps_a_first_pair_whose_left_token_is_the_word_version() {
    let pair = |left: &str, right: &str| (left.to_string(), right.to_string());
    assert_eq!(
        parse_merges_txt("#version piece\n! !\n"),
        [pair("#version", "piece"), pair("!", "!")]
    );
    assert_eq!(
        parse_merges_txt("#version: 0.2\n#version piece\n"),
        [pair("#version", "piece")]
    );
}

#[test]
fn merges_txt_without_hash_pairs_keeps_its_embedding_settings() {
    let tokenizer = BpeTokenizer::from_vocab_texts(
        r#"{"!":0,"!!":1}"#,
        "#version: 0.2\n! !\n",
        VocabFormat::Json,
    )
    .unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("!!"), vec![1]);
    let settings = tokenizer.embedding_settings().unwrap();
    assert!(settings.iter().all(|(key, _)| key != "hash_merges"));

    // `tokenizer.json` lists its merges as an array, where `#` was never a comment.
    let json = BpeTokenizer::from_tokenizer_json_str(
        r###"{"model":{"type":"BPE","vocab":{"#":0,"##":1},"merges":["# #"]}}"###,
    )
    .unwrap();
    assert_eq!(json.tokenize_to_ids("##"), vec![1]);
    let settings = json.embedding_settings().unwrap();
    assert!(settings.iter().all(|(key, _)| key != "hash_merges"));
}
