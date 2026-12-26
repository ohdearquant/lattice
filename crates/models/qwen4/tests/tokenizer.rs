//! The tokenizer of a checkpoint, from its rank table and its `tokenizer_config.json`.

use lattice_model_qwen4::chat::{self, ChatOptions, ContentPart, Message};
use lattice_model_qwen4::{Qwen4Config, tokenizer};
use lattice_tokenizer::Tokenizer;
use serde_json::{Value, json};

/// `pretokenize_regex` of the published `tokenizer_config.json`.
const SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// A rank table that holds the 256 single bytes, each at its own value.
fn ranks() -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    (0..=u8::MAX)
        .map(|byte| {
            let high = char::from(DIGITS[usize::from(byte >> 2)]);
            let low = char::from(DIGITS[usize::from(byte & 3) << 4]);
            format!("{high}{low}== {byte}\n")
        })
        .collect()
}

fn config(tokens: &[(u32, &str, bool)]) -> Value {
    let tokens: serde_json::Map<_, _> = tokens
        .iter()
        .map(|(id, content, special)| {
            let token = json!({
                "content": content, "special": special, "lstrip": false, "rstrip": false,
                "single_word": false, "normalized": false,
            });
            (id.to_string(), token)
        })
        .collect();
    json!({"pretokenize_regex": SPLIT, "added_tokens_decoder": tokens})
}

#[test]
fn an_id_the_config_does_not_name_is_reserved() {
    let config = config(&[(256, "<|im_start|>", true), (258, "<|fim_prefix|>", false)]);
    let tokenizer = tokenizer(&ranks(), &config.to_string(), 260).unwrap();
    assert_eq!(tokenizer.vocab_size(), 260);
    for (id, spelling) in [
        (256, "<|im_start|>"),
        (257, "<|reserved_token_257|>"),
        (258, "<|fim_prefix|>"),
        (259, "<|reserved_token_259|>"),
    ] {
        assert_eq!(tokenizer.special_token_id(spelling), Some(id));
    }
    // A token that is not special is part of the decoded text.
    assert_eq!(
        tokenizer.decode(&[97, 256, 257, 258, 259, 98]).as_deref(),
        Some("a<|fim_prefix|>b")
    );
}

#[test]
fn texts_that_disagree_or_ask_for_more_are_refused() {
    let named = |id| config(&[(id, "<|im_start|>", true)]);
    let matched = |rule: &str| {
        let mut config = named(256);
        config["added_tokens_decoder"]["256"][rule] = json!(true);
        config
    };
    let mut split = named(256);
    split["pretokenize_regex"] = json!(r"\s+");
    let exact = "<|im_start|> is not matched by its exact spelling alone";
    for (config, vocab_size, reason) in [
        (named(255), 260, "<|im_start|> has id 255, outside 256..260"),
        (named(260), 260, "<|im_start|> has id 260, outside 256..260"),
        (named(256), 255, "has 256 tokens and the model has 255"),
        (matched("lstrip"), 260, exact),
        (matched("rstrip"), 260, exact),
        (matched("single_word"), 260, exact),
        (matched("normalized"), 260, exact),
        (split, 260, r#"pretokenize_regex "\\s+" is not implemented"#),
        (json!({}), 260, "tokenizer_config.json: missing field"),
    ] {
        let error = tokenizer(&ranks(), &config.to_string(), vocab_size)
            .unwrap_err()
            .to_string();
        assert!(error.contains(reason), "{error}");
    }
}

/// The example in the model card of Qwen/Qwen4-35B-A3B at
/// c93e56b88723044caa5fb44d752795e41f7a0cc8, with the ids it lists.
#[test]
#[ignore = "requires LATTICE_QWEN4_TOKENIZER_DIR with the published tiktoken.model and tokenizer_config.json"]
fn the_published_example_has_the_published_ids() {
    let dir = std::path::PathBuf::from(std::env::var_os("LATTICE_QWEN4_TOKENIZER_DIR").unwrap());
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    let model = Qwen4Config::from_json(include_str!("fixtures/qwen4_35b_a3b_config.json")).unwrap();
    let tokenizer = tokenizer(
        &read("tiktoken.model"),
        &read("tokenizer_config.json"),
        model.text.vocab_size(),
    )
    .unwrap();
    let text = "Write a Python function to merge two sorted linked lists. <think>";
    let pieces = chat::render(
        &[Message::User(vec![ContentPart::Text(text)])],
        &[],
        &ChatOptions::default(),
    )
    .unwrap();
    assert_eq!(
        chat::encode(&pieces, &tokenizer).unwrap(),
        [
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
            198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
            248046, 198, 248045, 74455, 198, 248068,
        ]
    );
}
