use super::*;
use sha2::{Digest, Sha256};

/// Every (end, id) a reference scan over all pieces finds, last id winning for a repeated piece.
fn reference_matches(entries: &[(&str, u32)], bytes: &[u8], start: usize) -> Vec<(usize, u32)> {
    let mut by_end: Vec<(usize, u32)> = Vec::new();
    for &(piece, id) in entries {
        let p = piece.as_bytes();
        if p.is_empty() || !bytes[start..].starts_with(p) {
            continue;
        }
        let end = start + p.len();
        match by_end.iter_mut().find(|(e, _)| *e == end) {
            Some(slot) => slot.1 = id,
            None => by_end.push((end, id)),
        }
    }
    by_end.sort_unstable();
    by_end
}

#[test]
fn byte_trie_matches_reference_scan() {
    let pieces = [
        "",
        "a",
        "ab",
        "abc",
        "abd",
        "b",
        "ab",
        "ba",
        "\u{2581}",
        "\u{2581}a",
        "\u{2581}ab",
        "é",
        "éa",
        "日",
        "日本",
        "日本語",
        "本",
        "語",
        "zz",
        "z",
        "a",
        "\u{ff}",
    ];
    let entries: Vec<(&str, u32)> = pieces
        .iter()
        .enumerate()
        .map(|(i, p)| (*p, i as u32 * 3 + 1))
        .collect();
    let trie = ByteTrie::build(&entries);
    let texts = [
        "abcabdab",
        "\u{2581}ab\u{2581}a",
        "日本語本日",
        "éaé",
        "zzz",
        "x",
        "",
        "ba\u{ff}",
    ];
    let mut checked = 0;
    for text in texts {
        let bytes = text.as_bytes();
        for start in 0..bytes.len() {
            assert_eq!(
                trie.matches(bytes, start),
                reference_matches(&entries, bytes, start),
                "text {text:?} start {start}"
            );
            checked += 1;
        }
    }
    assert!(checked > 40);
    // A repeated piece resolves to its last id: "ab" is entries 2 and 6, "a" is 1 and 20.
    assert_eq!(
        trie.matches(b"ab", 0),
        vec![(1, 20 * 3 + 1), (2, 6 * 3 + 1)]
    );
    assert!(ByteTrie::build(&[]).matches(b"abc", 0).is_empty());
}

fn synthetic_tokenizer() -> SentencePieceTokenizer {
    SentencePieceTokenizer::from_pieces_for_test(
        vec![
            SentencePieceEntry {
                piece: "<unk>".to_string(),
                score: -10.0,
                kind: SentencePieceType::Unknown,
            },
            SentencePieceEntry {
                piece: "▁hello".to_string(),
                score: 5.0,
                kind: SentencePieceType::Normal,
            },
            SentencePieceEntry {
                piece: "▁world".to_string(),
                score: 4.0,
                kind: SentencePieceType::Normal,
            },
            SentencePieceEntry {
                piece: "wor".to_string(),
                score: 1.0,
                kind: SentencePieceType::Normal,
            },
            SentencePieceEntry {
                piece: "ld".to_string(),
                score: 1.0,
                kind: SentencePieceType::Normal,
            },
        ],
        0,
    )
    .unwrap()
}

#[test]
fn test_out_of_range_special_id_rejected_at_construction() {
    // A malformed tokenizer.json / .model can declare unk_id (or bos/eos/pad) past
    // the end of the vocab even when the value fits in u32. Without the construction
    // guard, from_parsed_model would build a tokenizer that emits that out-of-range id
    // from viterbi_encode's unmatched-char fallback, which then indexes the model's
    // embedding table out of bounds. Construction must reject it. Here vocab has 3
    // pieces (ids 0..3) and unk_id = 5.
    let pieces = vec![
        SentencePieceEntry {
            piece: "<unk>".to_string(),
            score: -10.0,
            kind: SentencePieceType::Unknown,
        },
        SentencePieceEntry {
            piece: "▁a".to_string(),
            score: 1.0,
            kind: SentencePieceType::Normal,
        },
        SentencePieceEntry {
            piece: "▁b".to_string(),
            score: 1.0,
            kind: SentencePieceType::Normal,
        },
    ];
    let result = SentencePieceTokenizer::from_pieces_for_test(pieces, 5);
    assert!(
        result.is_err(),
        "an out-of-range unk_id must be rejected at construction, not emitted at tokenize time"
    );
}

#[test]
fn test_out_of_range_unk_id_rejected_from_json() {
    // A malformed file declaring unk_id past the vocab end must be rejected at
    // construction, mirroring the .model path covered by from_pieces_for_test above.
    // Vocab has 2 pieces (ids 0,1) and unk_id = 4.
    let json = r#"{"model":{"type":"Unigram","unk_id":4,"vocab":[["<unk>",0.0],["▁a",-1.0]]}}"#;
    let result = SentencePieceTokenizer::from_tokenizer_json_str(json);
    assert!(
        result.is_err(),
        "an out-of-range unk_id from tokenizer.json must be rejected at construction"
    );
}

/// The vocabulary read without a tree equals the one read from the tree, errors included.
#[test]
fn scored_vocab_read_without_a_tree_matches_the_tree() {
    use crate::common::{parse_json, parse_tokenizer_json};
    for (lifted, json) in [
        (
            true,
            r#"{"model":{"vocab":[["a",-1.5],["\u00e9\"",0],["\ud83d\ude00",2e-3]]}}"#,
        ),
        // The tree parser accepts a trailing comma in an array.
        (true, r#"{ "model" : { "vocab" : [ [ "a" , 1 ] , ] } }"#),
        (false, r#"{"model":{"vocab":[["a",1,]]}}"#),
        (true, r#"{"model":{"vocab":[]}}"#),
        // A repeated key keeps its last value, whichever way each value was read.
        (true, r#"{"model":{"vocab":[["a",1]],"vocab":[["b",2]]}}"#),
        (true, r#"{"model":{"vocab":[["a",1,0]],"vocab":[["b",2]]}}"#),
        (
            false,
            r#"{"model":{"vocab":[["a",1]],"vocab":[["b",2,0]]}}"#,
        ),
        (false, r#"{"model":{"vocab":[["a",1]],"vocab":{"b":2}}}"#),
        (
            true,
            r#"{"model":{"vocab":[["a",1]]},"model":{"vocab":[["b",2]]}}"#,
        ),
        (
            false,
            r#"{"model":{"vocab":[["a",1]]},"model":{"type":"Unigram"}}"#,
        ),
        // Only `model.vocab` itself is the vocabulary.
        (
            false,
            r#"{"vocab":[["a",1]],"model":{"x":{"vocab":[["b",2]]}}}"#,
        ),
        (false, r#"{"model":[{"vocab":[["a",1]]}]}"#),
        // Accepted or refused by the tree alone.
        (false, r#"{"model":{"vocab":[["a",1,"more"],["b",2]]}}"#),
        (false, r#"{"model":{"vocab":[["a",1],["b"]]}}"#),
        (false, r#"{"model":{"vocab":[["a",1],[2,"b"]]}}"#),
        (false, r#"{"model":{"vocab":[["a","1"]]}}"#),
        (false, r#"{"model":{"vocab":[["a",1],"b"]}}"#),
        (false, r#"{"model":{"vocab":null}}"#),
    ] {
        let fast = parse_tokenizer_json(json).unwrap();
        assert_eq!(fast.scored_vocab.is_some(), lifted, "{json}");
        let fast = match fast.scored_vocab {
            Some(vocab) => Ok(vocab),
            None => scored_vocab_from_tree(&fast.root),
        };
        let tree = scored_vocab_from_tree(&parse_json(json).unwrap());
        assert_eq!(format!("{fast:?}"), format!("{tree:?}"), "{json}");
    }
    for json in [
        r#"{"model":{"vocab":[["a",1"#,
        r#"{"model":{"vocab":[["a",1]"#,
        r#"{"model":{"vocab":[["a",01]]}}"#,
        r#"{"model":{"vocab":[["\ud800",1]]}}"#,
        r#"{"model":{"vocab":[["a" 1]]}}"#,
        r#"{"model":{"vocab":[["a",1] ["b",2]]}}"#,
        r#"{"model":{"vocab":[["a",1]]}} x"#,
    ] {
        let fast = parse_tokenizer_json(json).unwrap_err().to_string();
        assert_eq!(fast, parse_json(json).unwrap_err().to_string(), "{json}");
    }
}

#[test]
fn test_overflowing_unk_id_rejected_from_json() {
    let json =
        r#"{"model":{"type":"Unigram","unk_id":4294967296,"vocab":[["<unk>",0.0],["▁a",-1.0]]}}"#;
    let result = SentencePieceTokenizer::from_tokenizer_json_str(json);
    assert!(
        result.is_err(),
        "a SentencePiece special id outside the u32 domain must be rejected"
    );
}

#[test]
fn test_overflowing_special_id_rejected_from_protobuf() {
    fn push_varint(mut value: u64, out: &mut Vec<u8>) {
        while value >= 0x80 {
            out.push((value as u8 & 0x7f) | 0x80);
            value >>= 7;
        }
        out.push(value as u8);
    }

    let mut trainer_spec = Vec::new();
    push_varint(40 << 3, &mut trainer_spec);
    push_varint(u64::from(u32::MAX) + 1, &mut trainer_spec);
    let mut model = ParsedSentencePieceModel::default();
    let result = parse_trainer_spec(&trainer_spec, &mut model);
    assert!(
        result.is_err(),
        "a protobuf SentencePiece special id outside the u32 domain must be rejected"
    );
}

#[test]
fn special_ids_preserve_priority_and_share_piece_text() {
    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(
        r#"{"model":{"type":"Unigram","vocab":[
            ["<unk>",0],["<bos>",0],["<eos>",0],["<pad>",0],
            ["<unk>",0],["<bos>",0],["<eos>",0],["<pad>",0],["<s>",0],["</s>",0]
        ]}}"#,
    )
    .unwrap();
    let inner = &tokenizer.inner;
    assert_eq!((inner.unk_id, inner.pad_id), (4, 7));
    assert_eq!((inner.bos_id, inner.eos_id), (Some(5), Some(6)));
    let text = tokenizer.token_for_id(5).unwrap();
    assert_eq!(text, "<bos>");
    assert!(std::ptr::eq(text, inner.pieces[5].piece.as_str()));
}

const ADDED_TOKEN_JSON: &str = r#"{
    "added_tokens":[{"id":2,"content":"<extra>","special":false}],
    "model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["▁a",-1.0]]}
}"#;

#[test]
fn test_json_added_token_matches_before_normalization() {
    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(ADDED_TOKEN_JSON).unwrap();
    let input = tokenizer.tokenize("<extra>");
    assert_eq!(&input.input_ids[..input.real_length], &[2]);
}

#[test]
fn added_token_id_is_below_reported_vocab_size() {
    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(ADDED_TOKEN_JSON).unwrap();

    let base = tokenizer.tokenize("a");
    assert_eq!(&base.input_ids[..base.real_length], &[1]);
    assert!((base.input_ids[0] as usize) < tokenizer.vocab_size());

    let added = tokenizer.tokenize("<extra>");
    assert_eq!(&added.input_ids[..added.real_length], &[2]);
    assert!((added.input_ids[0] as usize) < tokenizer.vocab_size());
}

#[test]
fn added_token_id_is_below_trait_vocab_size() {
    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(ADDED_TOKEN_JSON).unwrap();
    let tokenizer: &dyn Tokenizer = &tokenizer;
    let input = tokenizer.tokenize("<extra>");
    assert_eq!(&input.input_ids[..input.real_length], &[2]);
    assert!((input.input_ids[0] as usize) < tokenizer.vocab_size());
}

#[test]
fn added_token_span_accepts_modest_extension_and_rejects_cap() {
    let allowed = r#"{
        "added_tokens":[{"id":3,"content":"<extra>","special":false}],
        "model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["▁a",-1.0]]}
    }"#;
    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(allowed).unwrap();
    assert_eq!(tokenizer.vocab_size(), 4);
    assert_eq!(tokenizer.token_for_id(3), None);
    let input = tokenizer.tokenize("<extra>");
    assert_eq!(&input.input_ids[..input.real_length], &[3]);

    let at_cap = r#"{
        "added_tokens":[{"id":48,"content":"<extra>","special":false}],
        "model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["▁a",-1.0]]}
    }"#;
    assert!(SentencePieceTokenizer::from_tokenizer_json_str(at_cap).is_err());
}

#[test]
fn added_token_bound_survives_resize_without_changing_base_metadata() {
    use crate::common::TokenizerPolicyValue as V;

    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(ADDED_TOKEN_JSON).unwrap();
    let resized = tokenizer.with_max_seq_len(16);
    assert_eq!(tokenizer.vocab_size(), 3);
    assert_eq!(resized.vocab_size(), 3);

    let mut original = tokenizer.embedding_settings().unwrap();
    let mut after_resize = resized.embedding_settings().unwrap();
    assert!(original.contains(&("vocab_size".into(), V::Unsigned(2))));
    assert!(after_resize.contains(&("vocab_size".into(), V::Unsigned(2))));
    original.retain(|(key, _)| key != "max_seq_len");
    after_resize.retain(|(key, _)| key != "max_seq_len");
    assert_eq!(original, after_resize);
}

#[test]
fn test_normalize_adds_metaspace() {
    let tokenizer = synthetic_tokenizer();
    assert_eq!(tokenizer.normalize("hello world"), "▁hello▁world");
}

#[test]
fn test_viterbi_prefers_whole_piece() {
    let tokenizer = synthetic_tokenizer();
    let ids = tokenizer.tokenize_to_ids("hello world");
    assert_eq!(ids, vec![1, 2]);
}

#[test]
fn sentencepiece_adjacent_unknown_characters_form_one_unknown() {
    let json = r#"{"model":{"type":"Unigram","unk_id":0,"byte_fallback":false,"vocab":[["<unk>",0.0],["▁a",-1.0],["b",-1.0]]}}"#;
    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(json).unwrap();
    assert!(tokenizer.inner.dummy_prefix);
    assert!(!tokenizer.inner.add_bos);
    assert!(!tokenizer.inner.add_eos);
    assert_eq!(tokenizer.normalize("axx"), "▁axx");
    assert_eq!(tokenizer.tokenize_to_ids("axx"), vec![1, 0]);
}

#[test]
fn sentencepiece_known_piece_separates_unknown_runs() {
    let json = r#"{"model":{"type":"Unigram","unk_id":0,"byte_fallback":false,"vocab":[["<unk>",0.0],["▁a",-1.0],["b",-1.0]]}}"#;
    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("axxbxx"), vec![1, 0, 2, 0]);
}

#[test]
fn sentencepiece_complete_byte_fallback_preserves_each_byte() {
    let json = r#"{"model":{"type":"Unigram","unk_id":0,"byte_fallback":true,"vocab":[["<unk>",0.0],["▁a",-1.0],["<0x78>",-5.0],["<0x79>",-5.0]]}}"#;
    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("axy"), vec![1, 2, 3]);
}

#[test]
fn sentencepiece_incomplete_byte_fallback_uses_one_unknown_for_the_run() {
    let json = r#"{"model":{"type":"Unigram","unk_id":0,"byte_fallback":true,"vocab":[["<unk>",0.0],["▁a",-1.0],["<0x78>",-5.0]]}}"#;
    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("axy"), vec![1, 0]);
}

#[test]
fn sentencepiece_selects_unigram_path_before_applying_byte_fallback() {
    let json = r#"{"model":{"type":"Unigram","unk_id":0,"byte_fallback":true,"vocab":[["<unk>",0.0],["▁a",0.0],["xy",-12.0],["<0x78>",0.0],["<0x79>",0.0]]}}"#;
    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("axy"), vec![1, 2]);
}

#[test]
fn sentencepiece_byte_fallback_preserves_multibyte_utf8_order() {
    let json = r#"{"model":{"type":"Unigram","unk_id":0,"byte_fallback":true,"vocab":[["<unk>",0.0],["▁a",-1.0],["<0xC3>",-5.0],["<0xA9>",-5.0]]}}"#;
    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("aé"), vec![1, 2, 3]);
}

#[test]
fn sentencepiece_fused_span_is_resolved_as_a_vocabulary_piece_first() {
    let json = r#"{"model":{"type":"Unigram","unk_id":0,"byte_fallback":false,"vocab":[["<unk>",30.0],["xy",30.0]]}}"#;
    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tokenizer.viterbi_encode("xy"), vec![1]);
}

#[test]
fn initial_limit_reuses_state_and_boxed_copy_preserves_original() {
    let fresh = synthetic_tokenizer();
    let state = Arc::as_ptr(&fresh.inner);
    let loaded = fresh.into_limited(1);
    assert_eq!(Arc::as_ptr(&loaded.inner), state);
    let copy = loaded.with_max_seq_len_boxed(2).unwrap();
    assert_eq!(copy.tokenize("hello world").input_ids, [1, 2]);
    assert_eq!(loaded.tokenize_to_ids("hello world"), [1]);
}

#[test]
fn test_sentencepiece_pre_truncation_len_exceeds_real_length_when_truncated() {
    // "hello world" -> [▁hello(1), ▁world(2)] untruncated (2 tokens).
    // With max_seq_len=1, the tokenizer truncates to 1 token but must
    // still report the untruncated count via pre_truncation_len -- the
    // context-window admission guard in serve/embeddings.rs compares
    // against this field, not real_length, and this is the collision
    // case where the tokenizer's own cap coincides with the model limit.
    let tokenizer = synthetic_tokenizer().with_max_seq_len(1);
    let input = tokenizer.tokenize("hello world");
    assert_eq!(input.real_length, 1);
    assert_eq!(
        input.pre_truncation_len, 2,
        "pre_truncation_len must report the untruncated token count"
    );
    assert!(input.pre_truncation_len > input.real_length);
}

#[test]
fn test_sentencepiece_batch_padding() {
    let tokenizer = synthetic_tokenizer();
    let batch = tokenizer.tokenize_batch(&["hello", "hello world"]);
    assert_eq!(batch[0].attention_mask, vec![1, 0]);
    assert_eq!(batch[1].attention_mask, vec![1, 1]);
}

#[test]
fn test_parse_byte_piece() {
    assert_eq!(parse_byte_piece("<0x41>"), Some(0x41));
    assert_eq!(parse_byte_piece("not-a-byte"), None);
}

#[test]
fn test_json_loader_routes_byte_pieces_to_fallback() {
    // A SentencePiece Unigram model loaded from tokenizer.json must recover
    // byte-fallback typing for `<0xNN>` pieces, matching the `.model`
    // protobuf loader.  Regression test for #255: typing was hard-coded to
    // Normal, so byte pieces landed in the trie as literal text and
    // byte_fallback_ids stayed empty — breaking OOV byte fallback in
    // viterbi_encode.
    let json = r#"{"model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["▁hello",-1.0],["<0x41>",-5.0],["<0xE2>",-5.0]]}}"#;
    let tok = SentencePieceTokenizer::from_tokenizer_json_str(json).unwrap();
    // `<0xNN>` pieces route to byte_fallback_ids (not the trie).
    assert_eq!(tok.inner.byte_fallback_ids[0x41], Some(2));
    assert_eq!(tok.inner.byte_fallback_ids[0xE2], Some(3));
    // Normal pieces are unaffected by the inference.
    assert_eq!(tok.tokenize_to_ids("hello"), vec![1]);
}

#[test]
fn test_json_loader_respects_explicit_byte_fallback_false() {
    // When the model explicitly declares no byte fallback, a literal
    // `<0xNN>`-shaped piece must stay Normal (trie-resolvable), not be
    // misrouted to byte_fallback_ids by shape inference (#255 edge case).
    let json = r#"{"model":{"type":"Unigram","unk_id":0,"byte_fallback":false,"vocab":[["<unk>",0.0],["<0x41>",-5.0]]}}"#;
    let tok = SentencePieceTokenizer::from_tokenizer_json_str(json).unwrap();
    assert_eq!(tok.inner.byte_fallback_ids[0x41], None);
}

// HF Metaspace semantics: trailing whitespace in input must not produce a
// trailing space-piece token.  These unit tests cover the normalize() fix.

#[test]
fn test_normalize_strips_trailing_metaspace() {
    let tokenizer = synthetic_tokenizer();
    // Trailing whitespace → no trailing ▁ in normalized form.
    assert_eq!(tokenizer.normalize("hello world   "), "▁hello▁world");
    // Single trailing space.
    assert_eq!(tokenizer.normalize("hello "), "▁hello");
}

#[test]
fn test_normalize_leading_whitespace_no_duplicate_prefix() {
    let tokenizer = synthetic_tokenizer();
    // Leading whitespace: dummy_prefix already sets prev_was_space=true, so
    // the leading space is collapsed; no extra ▁ before the first word.
    assert_eq!(tokenizer.normalize("   hello world"), "▁hello▁world");
}

#[test]
fn test_normalize_trailing_and_leading_whitespace() {
    let tokenizer = synthetic_tokenizer();
    // Both leading and trailing whitespace — strip trailing, collapse leading.
    assert_eq!(tokenizer.normalize("   hello world   "), "▁hello▁world");
}

// A minimal SentencePiece double-array charsmap mapping ASCII A to B.
fn encode_test_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let value = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        out.push(ALPHABET[((value >> 18) & 63) as usize] as char);
        out.push(ALPHABET[((value >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[((value >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[(value & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn test_charsmap(units: &[u32], pool: &[u8]) -> String {
    let mut bytes = ((units.len() * 4) as u32).to_le_bytes().to_vec();
    for unit in units {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    bytes.extend_from_slice(pool);
    encode_test_base64(&bytes)
}

fn test_a_to_b_units(size: usize) -> Vec<u32> {
    let mut units = vec![0; size];
    units[0] = 1 << 10;
    units[64] = u32::from(b'A') | (1 << 8) | (1 << 10);
    units
}

fn test_precompiled_a_to_b() -> String {
    test_charsmap(&test_a_to_b_units(256), b"B\0")
}

fn test_overlapping_grapheme_map() -> String {
    let mut units = test_a_to_b_units(256);
    units[141] = 0xcc | (1 << 10);
    units[13] = 0x81 | (1 << 8) | (1 << 10);
    units[12] = 2;
    test_charsmap(&units, b"B\0C\0")
}

fn precompiled_fixture(normalizer: &str) -> String {
    format!(
        r#"{{"model":{{"type":"Unigram","unk_id":0,"byte_fallback":false,"vocab":[["<unk>",0],["▁",-3],["A",-3],["B",-3],["▁A",-1],["▁B",-1]]}},"normalizer":{normalizer}}}"#
    )
}

#[test]
fn sentencepiece_precompiled_map_applies_synthetic_mapping() {
    let map = test_precompiled_a_to_b();
    let normalizer = format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{map}"}}"#);
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("A"), vec![5]);
    assert_eq!(tokenizer.tokenize_to_ids("B"), vec![5]);
}

#[test]
fn sentencepiece_without_precompiled_map_keeps_existing_tokens() {
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture("null")).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("A"), vec![4]);
    assert_eq!(tokenizer.tokenize_to_ids("B"), vec![5]);
}

#[test]
fn sentencepiece_rejects_malformed_precompiled_maps() {
    for raw in ["not-base64!", "AQ=="] {
        let normalizer = format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{raw}"}}"#);
        let error =
            SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer))
                .unwrap_err();
        assert!(error.to_string().contains("precompiled"), "{error}");
    }
}

#[test]
#[ignore = "requires LATTICE_E5_TOKENIZER_JSON pointing to multilingual-e5-small tokenizer.json"]
fn sentencepiece_e5_precompiled_matches_hf_reference_ids() {
    let path = std::env::var("LATTICE_E5_TOKENIZER_JSON").expect("set E5 tokenizer path");
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json(std::path::Path::new(&path)).unwrap();
    for (text, expected) in [
        ("A", vec![0, 62, 2]),
        ("Ａ", vec![0, 62, 2]),
        ("ＡＢＣ hello", vec![0, 47457, 33600, 31, 2]),
        ("ｶﾀｶﾅ", vec![0, 6, 10045, 10793, 10045, 17456, 2]),
        ("①", vec![0, 106, 2]),
        ("ﬁ", vec![0, 809, 2]),
    ] {
        assert_eq!(tokenizer.tokenize_to_ids(text), expected, "{text:?}");
    }
    let normalizer = tokenizer.inner.normalizer.as_ref().unwrap();
    assert_eq!(normalizer.amplification(), 33);
}

#[test]
fn sentencepiece_precompiled_shortest_prefix_replaces_whole_short_grapheme() {
    let map = test_overlapping_grapheme_map();
    let normalizer = format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{map}"}}"#);
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap();
    assert_eq!(tokenizer.normalize("A\u{301}"), "▁B");
}

#[test]
fn sentencepiece_precompiled_long_grapheme_falls_back_to_scalars() {
    let map = test_overlapping_grapheme_map();
    let normalizer = format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{map}"}}"#);
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap();
    assert_eq!(
        tokenizer.normalize("A\u{301}\u{301}\u{301}"),
        "▁B\u{301}\u{301}\u{301}"
    );
}

fn assert_invalid_precompiled_map(encoded: &str, reason: &str) {
    let normalizer = format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{encoded}"}}"#);
    let error = SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer))
        .unwrap_err();
    assert!(error.to_string().contains(reason), "{error}");
}

#[test]
fn sentencepiece_precompiled_rejects_unaligned_trie() {
    assert_invalid_precompiled_map(&encode_test_base64(&[3, 0, 0, 0, 0, 0, 0]), "alignment");
}

#[test]
fn sentencepiece_precompiled_rejects_oversized_trie() {
    assert_invalid_precompiled_map(
        &encode_test_base64(&[4, 4, 0, 0, 0, 0, 0, 0]),
        "trie length",
    );
}

#[test]
fn sentencepiece_precompiled_rejects_traversal_out_of_bounds() {
    assert_invalid_precompiled_map(&test_charsmap(&test_a_to_b_units(66), b"B\0"), "traversal");
}

#[test]
fn sentencepiece_precompiled_rejects_pool_offset_out_of_bounds() {
    let mut units = test_a_to_b_units(256);
    units[65] = 10;
    assert_invalid_precompiled_map(&test_charsmap(&units, b"B\0"), "pool offset");
}

#[test]
fn sentencepiece_precompiled_rejects_unterminated_pool_entry() {
    assert_invalid_precompiled_map(&test_charsmap(&test_a_to_b_units(256), b"B"), "terminator");
}

#[test]
fn sentencepiece_precompiled_rejects_invalid_pool_utf8() {
    assert_invalid_precompiled_map(&test_charsmap(&test_a_to_b_units(256), b"\xff\0"), "UTF-8");
}

#[test]
fn sentencepiece_precompiled_applies_sequence_literal_replace() {
    let map = test_precompiled_a_to_b();
    let normalizer = format!(
        r#"{{"type":"Sequence","normalizers":[{{"type":"Precompiled","precompiled_charsmap":"{map}"}},{{"type":"Replace","pattern":{{"String":"B"}},"content":"C"}}]}}"#
    );
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap();
    assert_eq!(tokenizer.normalize("A"), "▁C");
}

#[test]
fn sentencepiece_precompiled_applies_e5_regex_replace() {
    let map = test_precompiled_a_to_b();
    let normalizer = format!(
        r#"{{"type":"Sequence","normalizers":[{{"type":"Precompiled","precompiled_charsmap":"{map}"}},{{"type":"Replace","pattern":{{"Regex":" {{2,}}"}},"content":" "}}]}}"#
    );
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap();
    assert_eq!(tokenizer.normalize("A  B"), "▁B▁B");
}

#[test]
fn space_runs_are_replaced_as_the_declared_regex_replaces_them() {
    let map = test_precompiled_a_to_b();
    let tokenizer = |content: &str| {
        let normalizer = format!(
            r#"{{"type":"Sequence","normalizers":[{{"type":"Precompiled","precompiled_charsmap":"{map}"}},{{"type":"Replace","pattern":{{"Regex":" {{2,}}"}},"content":"{content}"}}]}}"#
        );
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap()
    };
    let regex = regex::Regex::new(" {2,}").unwrap();
    let alphabet = [
        ' ', ' ', ' ', ' ', '\t', '\n', '\r', '\u{a0}', '\u{2003}', '\u{3000}', 'x', 'é', '界',
        '$', '1',
    ];
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as usize
    };
    let mut runs = 0;
    for content in [" ", "", "$1", "  "] {
        let tokenizer = tokenizer(content);
        let pipeline = tokenizer.inner.normalizer.as_ref().unwrap();
        for _ in 0..20_000 {
            let text: String = (0..next() % 12)
                .map(|_| alphabet[next() % alphabet.len()])
                .collect();
            let expected = regex.replace_all(&text, regex::NoExpand(content));
            runs += usize::from(expected != text);
            assert_eq!(
                pipeline.normalize(&text),
                expected,
                "{text:?} with {content:?}"
            );
        }
    }
    assert!(runs > 10_000, "only {runs} texts held a run of spaces");
}

#[test]
fn sentencepiece_precompiled_rejects_unsupported_regex_lookaround() {
    let map = test_precompiled_a_to_b();
    let normalizer = format!(
        r#"{{"type":"Sequence","normalizers":[{{"type":"Precompiled","precompiled_charsmap":"{map}"}},{{"type":"Replace","pattern":{{"Regex":"(?=A)"}},"content":"X"}}]}}"#
    );
    let error = SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer))
        .unwrap_err();
    assert!(error.to_string().contains("(?=A)"), "{error}");
}

#[cfg(feature = "declared-patterns")]
#[test]
fn sentencepiece_precompiled_replacement_content_is_literal() {
    let map = test_precompiled_a_to_b();
    let normalizer = format!(
        r#"{{"type":"Sequence","normalizers":[{{"type":"Precompiled","precompiled_charsmap":"{map}"}},{{"type":"Replace","pattern":{{"Regex":"B"}},"content":"$1"}}]}}"#
    );
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap();
    assert_eq!(tokenizer.normalize("A"), "▁$1");
}

#[test]
fn sentencepiece_precompiled_rejects_unknown_sequence_step() {
    let map = test_precompiled_a_to_b();
    let normalizer = format!(
        r#"{{"type":"Sequence","normalizers":[{{"type":"Precompiled","precompiled_charsmap":"{map}"}},{{"type":"UnknownNormalizer"}}]}}"#
    );
    let error = SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer))
        .unwrap_err();
    assert!(error.to_string().contains("UnknownNormalizer"), "{error}");
}

#[test]
fn sentencepiece_checks_steps_even_without_a_precompiled_map() {
    for (normalizer, reason) in [
        (
            r#"{"type":"Sequence","normalizers":[{"type":"UnknownNormalizer"}]}"#,
            "UnknownNormalizer",
        ),
        (r#"{"type":"Lowercase"}"#, "Lowercase"),
        (r#"{"type":"Sequence"}"#, "normalizers array"),
        (
            r#"{"type":"Precompiled","precompiled_charsmap":null}"#,
            "base64 string",
        ),
        (
            r#"{"type":"Replace","pattern":{"String":""},"content":"B"}"#,
            "pattern must not be empty",
        ),
    ] {
        let error =
            SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(normalizer))
                .unwrap_err();
        assert!(error.to_string().contains(reason), "{error}");
    }
}

#[test]
fn sentencepiece_replace_alone_changes_ids_and_settings() {
    use crate::common::TokenizerPolicyValue as V;
    let load =
        |n| SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(n)).unwrap();
    let old = load("null");
    let empty = load(r#"{"type":"Sequence","normalizers":[]}"#);
    assert_eq!(old.embedding_settings(), empty.embedding_settings());
    let literal = r#"{"type":"Replace","pattern":{"String":"A"},"content":"B"}"#;
    let tokenizer = load(literal);
    assert_eq!(tokenizer.tokenize_to_ids("A"), [5]);
    assert_eq!(tokenizer.normalize("A\u{85}A"), "▁B\u{85}B");
    assert_eq!(empty.normalize("A\u{85}A"), "▁A▁A");
    let settings = tokenizer.embedding_settings().unwrap();
    assert!(settings.contains(&(
        "normalizer.kind".into(),
        V::String("replace-sequence-v1".into())
    )));
    assert_ne!(settings, old.embedding_settings().unwrap());
    let other = literal.replace('B', "A");
    assert_ne!(settings, load(&other).embedding_settings().unwrap());
    let sequence = nest_normalizer_sequences(literal.into(), 2);
    assert_eq!(load(&sequence).embedding_settings().unwrap(), settings);
    let chain = format!(
        r#"{{"type":"Sequence","normalizers":[{literal},{{"type":"Replace","pattern":{{"Regex":" {{2,}}"}},"content":"A"}}]}}"#
    );
    assert_eq!(load(&chain).normalize("A  A"), "▁BAB");
}

#[test]
fn sentencepiece_replace_alone_preserves_regex_gate() {
    let normalizer = r#"{"type":"Replace","pattern":{"Regex":"A+"},"content":"B"}"#;
    let loaded = SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(normalizer));
    #[cfg(feature = "declared-patterns")]
    assert_eq!(loaded.unwrap().tokenize_to_ids("AAA"), [5]);
    #[cfg(not(feature = "declared-patterns"))]
    assert!(
        loaded
            .unwrap_err()
            .to_string()
            .contains("declared-patterns")
    );
}

#[test]
fn sentencepiece_precompiled_identity_records_exact_map_and_survives_rebuild() {
    use crate::common::TokenizerPolicyValue as V;
    let map = test_precompiled_a_to_b();
    let normalizer = format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{map}"}}"#);
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap();
    for candidate in [tokenizer.clone(), tokenizer.with_max_seq_len(16)] {
        let settings = candidate.embedding_settings().unwrap();
        assert!(settings.contains(&(
            "normalizer.kind".into(),
            V::String("precompiled-sequence-v1".into())
        )));
        assert!(settings.contains(&(
            "normalizer.0.charsmap_sha256".into(),
            V::String("f1dc868811145e0dbf22ac7d7a2c181343b5b0fa89c2d5d80c5530421ea4cd0a".into())
        )));
        assert!(settings.contains(&(
            "program".into(),
            V::String("sentencepiece-single-v2".into())
        )));
    }
    let changed_map = test_charsmap(&test_a_to_b_units(256), b"C\0");
    let normalizer = format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{changed_map}"}}"#);
    let changed =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap();
    assert_ne!(tokenizer.embedding_settings(), changed.embedding_settings());
}

#[test]
fn sentencepiece_precompiled_replace_with_empty_pattern_is_refused_at_load() {
    let map = test_charsmap(&test_a_to_b_units(256), b"\0");
    let cases = [
        ("String", "pattern must not be empty"),
        #[cfg(feature = "declared-patterns")]
        ("Regex", "must not match the empty string"),
    ];
    for (kind, reason) in cases {
        let normalizer = format!(
            r#"{{"type":"Sequence","normalizers":[{{"type":"Precompiled","precompiled_charsmap":"{map}"}},{{"type":"Replace","pattern":{{"{kind}":""}},"content":"Z"}}]}}"#
        );
        let error =
            SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer))
                .unwrap_err()
                .to_string();
        assert!(error.contains(reason), "{kind}: {error}");
    }
}

#[test]
fn sentencepiece_precompiled_pool_offsets_respect_last_terminator() {
    for (offset, expected) in [(0, "▁C"), (2, "▁x"), (3, "")] {
        let mut units = test_a_to_b_units(256);
        units[65] = offset;
        let map = test_charsmap(&units, b"C\0x\0tail");
        let normalizer = format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{map}"}}"#);
        let tokenizer =
            SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer))
                .unwrap();
        assert_eq!(tokenizer.normalize("A"), expected, "offset {offset}");
    }
    let mut units = test_a_to_b_units(256);
    units[65] = 4;
    assert_invalid_precompiled_map(&test_charsmap(&units, b"C\0x\0tail"), "terminator");
}

#[test]
fn sentencepiece_precompiled_rejects_pool_offset_inside_utf8_scalar() {
    let mut units = test_a_to_b_units(256);
    units[65] = 1;
    assert_invalid_precompiled_map(&test_charsmap(&units, "é\0".as_bytes()), "pool offset");
}

#[test]
fn sentencepiece_precompiled_refuses_incompatible_regex_constructs() {
    let map = test_precompiled_a_to_b();
    for pattern in [
        "^B$",
        r"\A",
        r"\z",
        r"\Z",
        r"\G",
        "(?m)A",
        r"\d",
        r"\D",
        r"\w",
        r"\W",
        r"\s",
        r"\S",
        r"\h",
        r"\H",
        r"\b",
        r"\B",
        "[[:alpha:]]",
        r"\R",
        r"\X",
        r"\K",
        r"\p{L}",
        r"\P{L}",
    ] {
        let escaped = pattern.replace('\\', "\\\\").replace('"', "\\\"");
        let normalizer = format!(
            r#"{{"type":"Sequence","normalizers":[{{"type":"Precompiled","precompiled_charsmap":"{map}"}},{{"type":"Replace","pattern":{{"Regex":"{escaped}"}},"content":"C"}}]}}"#
        );
        let error =
            SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer))
                .unwrap_err();
        assert!(error.to_string().contains(pattern), "{pattern:?}: {error}");
    }
}

#[test]
fn sentencepiece_precompiled_strips_trailing_metaspace() {
    let map = test_precompiled_a_to_b();
    let normalizer = format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{map}"}}"#);
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap();
    assert_eq!(tokenizer.normalize("A "), "▁B");
    assert_eq!(tokenizer.normalize(" "), "");
    assert_eq!(tokenizer.normalize(""), "");
    assert_eq!(tokenizer.normalize("   "), "");
    assert_eq!(tokenizer.normalize("A  "), "▁B");
}

#[test]
fn sentencepiece_without_precompiled_keeps_legacy_trailing_behavior() {
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture("null")).unwrap();
    assert_eq!(tokenizer.normalize(""), "");
    assert_eq!(tokenizer.normalize(" "), "");
    assert_eq!(tokenizer.normalize("A  "), "▁A");
}

#[test]
#[ignore = "requires LATTICE_E5_TOKENIZER_JSON pointing to multilingual-e5-small tokenizer.json"]
fn sentencepiece_e5_matches_sentencepiece_trailing_space_ids() {
    let path = std::env::var("LATTICE_E5_TOKENIZER_JSON").expect("set E5 tokenizer path");
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json(std::path::Path::new(&path)).unwrap();
    // Expected ids are the model's sentencepiece.bpe.model output with the fairseq offset.
    assert_eq!(tokenizer.tokenize_to_ids(" "), vec![0, 2]);
    assert_eq!(tokenizer.tokenize_to_ids("x\u{a0}"), vec![0, 1022, 2]);
    assert_eq!(tokenizer.tokenize_to_ids("\tx\t"), vec![0, 1022, 2]);
    assert_eq!(
        tokenizer.tokenize_to_ids("   leading whitespace and    multiple    spaces   "),
        vec![0, 105207, 35011, 65421, 136, 48716, 32628, 7, 2]
    );
}

#[test]
fn sentencepiece_precompiled_empty_normalized_input_has_no_metaspace() {
    let map = test_charsmap(&test_a_to_b_units(256), b"\0");
    let normalizer = format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{map}"}}"#);
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap();
    assert_eq!(tokenizer.normalize("A"), "");
    assert_eq!(tokenizer.tokenize_to_ids("A"), Vec::<u32>::new());
}

#[test]
#[ignore = "requires LATTICE_E5_TOKENIZER_JSON pointing to multilingual-e5-small tokenizer.json"]
fn sentencepiece_e5_removed_control_emits_only_special_tokens() {
    let path = std::env::var("LATTICE_E5_TOKENIZER_JSON").expect("set E5 tokenizer path");
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json(std::path::Path::new(&path)).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("\u{1}"), vec![0, 2]);
}

#[test]
fn sentencepiece_precompiled_only_treats_ascii_space_as_metaspace() {
    let map = test_precompiled_a_to_b();
    let normalizer = format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{map}"}}"#);
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap();
    assert_eq!(tokenizer.normalize("A\u{85}B"), "▁B\u{85}B");
    assert_eq!(tokenizer.normalize("A B"), "▁B▁B");
    let legacy =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture("null")).unwrap();
    assert_eq!(legacy.normalize("A\u{85}B"), "▁A▁B");
}

#[test]
#[ignore = "requires LATTICE_E5_TOKENIZER_JSON pointing to multilingual-e5-small tokenizer.json"]
fn sentencepiece_e5_retains_next_line_character() {
    let path = std::env::var("LATTICE_E5_TOKENIZER_JSON").expect("set E5 tokenizer path");
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json(std::path::Path::new(&path)).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("\u{85}"), vec![0, 6, 97636, 2]);
    assert_eq!(
        tokenizer.tokenize_to_ids("a\u{85}b"),
        vec![0, 10, 97636, 275, 2]
    );
}

fn precompiled_then(replaces: &[(&str, &str, &str)]) -> String {
    let map = test_precompiled_a_to_b();
    let mut steps = vec![format!(
        r#"{{"type":"Precompiled","precompiled_charsmap":"{map}"}}"#
    )];
    for (kind, pattern, content) in replaces {
        steps.push(format!(
            r#"{{"type":"Replace","pattern":{{"{kind}":"{pattern}"}},"content":"{content}"}}"#
        ));
    }
    precompiled_fixture(&format!(
        r#"{{"type":"Sequence","normalizers":[{}]}}"#,
        steps.join(",")
    ))
}

fn normalizer_load_error(replaces: &[(&str, &str, &str)]) -> String {
    SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_then(replaces))
        .unwrap_err()
        .to_string()
}

#[test]
fn sentencepiece_precompiled_rejects_empty_literal_pattern() {
    let error = normalizer_load_error(&[("String", "", "XY")]);
    assert!(error.contains("pattern must not be empty"), "{error}");
}

#[cfg(feature = "declared-patterns")]
#[test]
fn sentencepiece_precompiled_rejects_regex_matching_empty_string() {
    for pattern in ["B*", "B|", "(B)?"] {
        let error = normalizer_load_error(&[("Regex", pattern, "XY")]);
        assert!(
            error.contains("must not match the empty string"),
            "{pattern}: {error}"
        );
    }
}

#[test]
fn sentencepiece_precompiled_rejects_regex_word_boundary_escapes() {
    for pattern in [r"\\<B", r"B\\>"] {
        let error = normalizer_load_error(&[("Regex", pattern, "X")]);
        assert!(
            error.contains("unsupported Replace regex"),
            "{pattern}: {error}"
        );
    }
}

#[test]
fn sentencepiece_precompiled_amplification_cap_is_inclusive() {
    let content = "B".repeat(1024);
    let tokenizer = SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_then(&[(
        "String", "B", &content,
    )]))
    .unwrap();
    assert_eq!(
        tokenizer.inner.normalizer.as_ref().unwrap().amplification(),
        1024
    );
    assert_eq!(tokenizer.normalize("A").len(), "▁".len() + 1024);
}

#[test]
fn sentencepiece_precompiled_rejects_single_step_over_amplification_cap() {
    let content = "B".repeat(1025);
    let error = normalizer_load_error(&[("String", "B", &content)]);
    assert!(error.contains("more than 1024 times"), "{error}");
}

#[test]
fn sentencepiece_precompiled_rejects_chained_amplification_over_cap() {
    let step = ("String", "B", "BBBBBBBB");
    let error = normalizer_load_error(&[step, step, step, step]);
    assert!(error.contains("more than 1024 times"), "{error}");
    SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_then(&[step, step, step]))
        .unwrap();
}

fn nest_normalizer_sequences(mut normalizer: String, depth: usize) -> String {
    for _ in 0..depth {
        normalizer = format!(r#"{{"type":"Sequence","normalizers":[{normalizer}]}}"#);
    }
    normalizer
}

#[test]
fn sentencepiece_normalizer_sequence_depth_accepts_cap() {
    let map = test_precompiled_a_to_b();
    let normalizer = nest_normalizer_sequences(
        format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{map}"}}"#),
        16,
    );
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("A"), vec![5]);
}

#[test]
fn sentencepiece_normalizer_sequence_depth_rejects_one_past_cap() {
    let map = test_precompiled_a_to_b();
    let normalizer = nest_normalizer_sequences(
        format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{map}"}}"#),
        17,
    );
    let error = SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer))
        .expect_err("17 nested Sequence normalizers must be refused at load");
    assert!(
        error
            .to_string()
            .contains("Sequence nesting exceeds depth limit of 16"),
        "{error}"
    );
}

#[test]
fn sentencepiece_normalizer_sequence_depth_bounds_empty_legacy_sequences() {
    let empty = r#"{"type":"Sequence","normalizers":[]}"#;
    let at_cap = nest_normalizer_sequences(empty.to_owned(), 15);
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&at_cap)).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("A"), vec![4]);

    let past_cap = nest_normalizer_sequences(empty.to_owned(), 16);
    let error = SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&past_cap))
        .expect_err("an empty Sequence at depth 17 must be refused at load");
    assert!(
        error
            .to_string()
            .contains("Sequence nesting exceeds depth limit of 16"),
        "{error}"
    );
}

#[test]
fn sentencepiece_normalizer_sequence_depth_is_local_to_each_sibling() {
    let map = test_precompiled_a_to_b();
    let branch = nest_normalizer_sequences(
        format!(r#"{{"type":"Precompiled","precompiled_charsmap":"{map}"}}"#),
        15,
    );
    let branches = vec![branch; 8].join(",");
    let normalizer = format!(r#"{{"type":"Sequence","normalizers":[{branches}]}}"#);
    let tokenizer =
        SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer)).unwrap();
    assert_eq!(tokenizer.tokenize_to_ids("A"), vec![5]);
}

#[test]
fn sentencepiece_normalizer_sequence_depth_checks_after_precompiled_sibling() {
    let map = test_precompiled_a_to_b();
    let late_branch =
        nest_normalizer_sequences(r#"{"type":"Sequence","normalizers":[]}"#.to_owned(), 15);
    let normalizer = format!(
        r#"{{"type":"Sequence","normalizers":[{{"type":"Precompiled","precompiled_charsmap":"{map}"}},{late_branch}]}}"#
    );
    let error = SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&normalizer))
        .expect_err("a later Sequence at depth 17 must be refused at load");
    assert!(
        error
            .to_string()
            .contains("Sequence nesting exceeds depth limit of 16"),
        "{error}"
    );
}

#[test]
fn encoder_export_checks_the_normalizer_and_orders_specials() {
    let fixture = |pattern: &str, replacement: &str| {
        let map = test_precompiled_a_to_b();
        let norm = format!(
            r#"{{"type":"Sequence","normalizers":[{{"type":"Precompiled","precompiled_charsmap":"{map}"}},{{"type":"Replace","pattern":{{"Regex":"{pattern}"}},"content":"{replacement}"}}]}}"#
        );
        let mut t = SentencePieceTokenizer::from_tokenizer_json_str(&precompiled_fixture(&norm))
            .unwrap()
            .into_limited(512);
        let m = Arc::make_mut(&mut t.inner);
        m.add_bos = true;
        m.add_eos = true;
        m.bos_id = Some(1);
        m.eos_id = Some(2);
        m.added_tokens = HashMap::from([("c".into(), 1), ("a".into(), 3), ("b".into(), 1)]);
        t
    };
    let cases = [
        #[cfg(feature = "declared-patterns")]
        (" +", " ", "regex"),
        (" {2,}", "_", "single replacement space"),
    ];
    for (pattern, to, reason) in cases {
        let bad = fixture(pattern, to);
        assert!(
            bad.encoder_tables()
                .is_err_and(|e| e.to_string().contains(reason)),
            "ENCODER_MAP {reason}"
        );
    }
    let mut t = fixture(" {2,}", " ");
    let tables = t.encoder_tables().unwrap();
    assert_eq!(
        tables.added,
        [
            (String::from("b"), 1),
            (String::from("c"), 1),
            (String::from("a"), 3)
        ],
        "ENCODER_ORDER"
    );
    assert_eq!(tables.units, test_a_to_b_units(256));
    assert_eq!(tables.pool, "B\0");
    // An encoder file stores these ranges, so one that changes writes other bytes for the same input.
    let mut digest = Sha256::new();
    for value in tables.classes.iter().flatten() {
        digest.update(value.to_le_bytes());
    }
    assert_eq!(
        lattice_inference_core::hex_lower(&digest.finalize()),
        "1f868812e7eba5b5c08aa62bd4c8fa7cd0f24686efa4dcc673f284c96e06ca39"
    );
    assert_eq!(tables.scores.len(), 6);
    let inner = Arc::make_mut(&mut t.inner);
    inner.byte_fallback_ids[0] = Some(1);
    assert!(
        t.encoder_tables()
            .is_err_and(|e| e.to_string().contains("byte fallback")),
        "ENCODER_BYTE"
    );
    let inner = Arc::make_mut(&mut t.inner);
    inner.byte_fallback_ids.fill(None);
    inner.escape_whitespaces = false;
    assert!(
        t.encoder_tables()
            .is_err_and(|e| e.to_string().contains("escape_whitespaces")),
        "ENCODER_SPACE"
    );
    let inner = Arc::make_mut(&mut t.inner);
    inner.escape_whitespaces = true;
    Arc::make_mut(&mut inner.pieces)[1].piece = "é".repeat(128);
    assert!(
        t.encoder_tables()
            .is_err_and(|e| e.to_string().contains("255 bytes")),
        "ENCODER_LENGTH"
    );
}
