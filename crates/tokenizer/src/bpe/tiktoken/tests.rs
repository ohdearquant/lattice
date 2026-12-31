use super::*;
use crate::Tokenizer;
use ::base64::{Engine as _, engine::general_purpose::STANDARD};
use std::fmt::Write;

// tiktoken 0.12.0 Encoding.encode_ordinary, QWEN35_SPLIT_PATTERN, no normalization.
// Columns are literal text, ids with the 284 ranks below, ids with Qwen/Qwen4-35B-A3B
// c93e56b88723044caa5fb44d752795e41f7a0cc8. The special spellings are data.
const CASES: &[(&str, &[u32], &[u32])] = &[
    ("", &[], &[]),
    (
        "abcx aaab aaaa aaaaa",
        &[258, 120, 32, 259, 257, 32, 259, 259, 32, 259, 260],
        &[13290, 87, 28062, 365, 264, 31564, 264, 27528],
    ),
    (
        "hi    hi       \t  \n\r\n  ",
        &[277, 261, 32, 32, 277, 262, 261, 32, 9, 261, 10, 263, 261],
        &[5834, 262, 15131, 285, 37050, 317, 256],
    ),
    (
        "if x == 123:\r\n    keep(x)\r\n",
        &[
            264, 32, 120, 32, 61, 61, 32, 49, 50, 51, 58, 263, 261, 32, 32, 267, 40, 120, 41, 263,
        ],
        &[
            331, 830, 606, 220, 16, 17, 18, 25, 317, 262, 2426, 2007, 8, 317,
        ],
    ),
    (
        "你好，世界！ 中文",
        &[
            228, 189, 160, 229, 165, 189, 239, 188, 140, 228, 184, 150, 231, 149, 140, 239, 188,
            129, 32, 228, 184, 173, 230, 150, 135,
        ],
        &[109266, 3709, 96748, 6115, 220, 99986],
    ),
    ("é", &[268], &[933]),
    ("e\u{301}", &[101, 269], &[68, 52033]),
    (
        "a\u{301}\u{327}b",
        &[270, 204, 167, 98],
        &[64, 52033, 136, 100, 65],
    ),
    (
        "\u{301} a\u{301}! क\u{94d}\u{200d}ष",
        &[
            269, 32, 270, 33, 32, 224, 164, 149, 224, 165, 141, 226, 128, 141, 224, 164, 183,
        ],
        &[52033, 264, 52033, 0, 46215, 28640, 373, 235, 149050],
    ),
    (
        "👋 🐈\u{200d}⬛ 👩🏽\u{200d}💻",
        &[
            271, 32, 240, 159, 144, 136, 226, 128, 141, 226, 172, 155, 32, 240, 159, 145, 169, 240,
            159, 143, 189, 226, 128, 141, 240, 159, 146, 187,
        ],
        &[
            9008, 239, 233, 10838, 238, 230, 373, 235, 158, 105, 249, 59720, 102, 9008, 237, 121,
            373, 235, 88995, 119,
        ],
    ),
    ("zzzz", &[276], &[10090, 10090]),
    (
        "a<|im_start|>b",
        &[
            97, 60, 124, 105, 109, 95, 115, 116, 97, 114, 116, 124, 62, 98,
        ],
        &[64, 27, 91, 316, 4747, 91, 29, 65],
    ),
    (
        "<think>原样</think>",
        &[
            60, 116, 277, 110, 107, 62, 229, 142, 159, 230, 160, 183, 60, 47, 116, 277, 110, 107,
            62,
        ],
        &[13314, 741, 29, 96138, 96206, 510, 26003, 29],
    ),
    (
        "<|im_start|>",
        &[60, 124, 105, 109, 95, 115, 116, 97, 114, 116, 124, 62],
        &[27, 91, 316, 4747, 91, 29],
    ),
    ("<think>", &[60, 116, 277, 110, 107, 62], &[13314, 741, 29]),
    (
        "<|reserved_token_248319|>",
        &[
            60, 124, 114, 101, 115, 101, 114, 118, 101, 100, 95, 116, 111, 265, 110, 95, 50, 52,
            56, 51, 49, 57, 124, 62,
        ],
        &[27, 91, 49382, 6256, 62, 17, 19, 23, 18, 16, 24, 91, 29],
    ),
    (
        "a\0b\t\r\nc",
        &[97, 0, 98, 9, 263, 99],
        &[64, 188, 65, 4326, 66],
    ),
    (
        "I'LL it's we'Re １２3Ⅳ",
        &[
            73, 39, 76, 76, 32, 105, 116, 39, 115, 32, 119, 101, 39, 82, 101, 32, 239, 188, 145,
            239, 188, 146, 51, 226, 133, 163,
        ],
        &[
            40, 6, 3950, 424, 579, 567, 47764, 220, 19496, 24128, 18, 68086, 96,
        ],
    ),
    ("bcabcabc", &[256, 258, 258], &[8635, 13290, 13290]),
];

fn small() -> String {
    let mut rows = String::new();
    for byte in 0..=u8::MAX {
        write!(rows, "{} {byte}\r\n", STANDARD.encode([byte])).unwrap();
    }
    for (i, token) in [
        "bc",
        "ab",
        "abc",
        "aa",
        "aaa",
        "  ",
        "    ",
        "\r\n",
        "if",
        "ke",
        "kee",
        "keep",
        "é",
        "\u{301}",
        "a\u{301}",
        "👋",
        " 中",
        "中文",
        "🐈",
        "🐈\u{200d}⬛",
        "zzzz",
        "hi",
        "  hi",
        "12",
        "123",
        "x ",
        "<think>",
        "<|im_start|>",
    ]
    .into_iter()
    .enumerate()
    {
        write!(rows, "{} {}\r\n", STANDARD.encode(token), 256 + i).unwrap();
    }
    rows
}

fn check(tokenizer: &BpeTokenizer, text: &str, expected: &[u32]) {
    assert_eq!(
        tokenizer.encode_ordinary(text).unwrap(),
        expected,
        "{text:?}"
    );
    assert_eq!(tokenizer.decode(expected).as_deref(), Some(text));
}

#[test]
fn tiktoken_byte_ranks_preserve_literals_and_special_policy() {
    let ranks = small();
    let added = [
        ("<think>".into(), 284, true),
        ("<|im_start|>".into(), 285, true),
        ("<|fim_prefix|>".into(), 286, false),
        ("<|endoftext|>".into(), 287, true),
        ("<|im_end|>".into(), 288, true),
    ];
    let tokenizer = BpeTokenizer::from_qwen4_tiktoken(&ranks, &added)
        .unwrap()
        .with_max_seq_len(3);
    assert_eq!(tokenizer.vocab_size(), 289);
    assert_eq!(tokenizer.special_token_id("<think>"), Some(284));
    assert_eq!(tokenizer.special_token_id("<|im_start|>"), Some(285));
    assert_eq!(
        tokenizer.tokenize("<think><|fim_prefix|>").input_ids,
        [284, 286, 287]
    );
    assert_eq!(tokenizer.token_bytes_for_id(284), None);
    let boundaries = tokenizer.newline_boundary_table();
    for (id, &is_break) in boundaries.iter().enumerate() {
        assert_eq!(
            is_break,
            tokenizer
                .token_bytes_for_id(id as u32)
                .is_some_and(|bytes| bytes.contains(&b'\n')),
            "id {id}"
        );
    }
    assert_eq!(
        tokenizer.decode(&[284, 285, 286, 288]).as_deref(),
        Some("<|fim_prefix|>")
    );
    assert_eq!(
        tokenizer.clone().with_add_eos().tokenize("x").input_ids,
        [120, 288, 287]
    );
    for &(text, want, _) in CASES {
        check(&tokenizer, text, want);
    }
    let reversed = ranks.lines().rev().collect::<Vec<_>>().join("\n");
    let other = BpeTokenizer::from_qwen4_tiktoken(&reversed, &[]).unwrap();
    // A base token spelled like a marker is ordinary text until it is supplied as an added token.
    assert_eq!(other.special_token_id("<think>"), None);
    assert_eq!(other.special_token_id("<|im_start|>"), None);
    for &(text, want, _) in CASES {
        check(&other, text, want);
    }
}

#[test]
fn tiktoken_ranks_and_merge_pairs_report_different_programs() {
    use crate::common::TokenizerPolicyValue as V;
    let program = |tokenizer: &BpeTokenizer| {
        let settings = tokenizer.embedding_settings().unwrap();
        settings.into_iter().find(|(key, _)| key == "program")
    };
    let ranks = BpeTokenizer::from_qwen4_tiktoken(&small(), &[]).unwrap();
    let pairs = BpeTokenizer::from_vocab_and_merges([("a".into(), 0)].into(), vec![]).unwrap();
    let named = |name: &str| Some(("program".to_owned(), V::String(name.into())));
    assert_eq!(program(&ranks), named("qwen4-tiktoken-v1"));
    assert_eq!(program(&pairs), named("bpe-single-v3"));
}

#[test]
fn tiktoken_refuses_malformed_tables() {
    let ranks = small();
    for bad in [
        "bad! 0",
        "AA== -1",
        "AA== +0",
        "AA== 1",
        "AA== 284",
        "AA== 4294967295",
        "AA==",
        "AA== 0 1",
        " 0",
        "AQ== 0",
        "WFk= 0",
        "",
    ] {
        let corrupt = ranks.replacen("AA== 0", bad, 1);
        assert!(
            BpeTokenizer::from_qwen4_tiktoken(&corrupt, &[]).is_err(),
            "{bad:?}"
        );
    }
    for added in [
        vec![("<one>".into(), 283, true)],
        vec![("".into(), 284, true)],
        vec![("<one>".into(), 284, false), ("<two>".into(), 284, true)],
        vec![("<one>".into(), 284, true), ("<one>".into(), 285, false)],
    ] {
        assert!(
            BpeTokenizer::from_qwen4_tiktoken(&ranks, &added).is_err(),
            "{added:?}"
        );
    }
}

#[test]
#[ignore = "requires LATTICE_QWEN4_TIKTOKEN pointing at the published tiktoken.model"]
fn tiktoken_published_qwen4_ordinary_ids() {
    use sha2::{Digest, Sha256};
    let path = std::env::var_os("LATTICE_QWEN4_TIKTOKEN").unwrap();
    let ranks = std::fs::read_to_string(path).unwrap();
    assert_eq!(
        lattice_inference_core::hex_lower(&Sha256::digest(ranks.as_bytes())),
        "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"
    );
    let start = std::time::Instant::now();
    let tokenizer = BpeTokenizer::from_qwen4_tiktoken(&ranks, &[]).unwrap();
    eprintln!("Qwen4 base ranks loaded in {:?}", start.elapsed());
    drop(ranks);
    assert_eq!(tokenizer.vocab_size(), 248044);
    for &(text, _, want) in CASES {
        check(&tokenizer, text, want);
    }
}
