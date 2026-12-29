use super::*;
use lattice_inference_core::InferenceError;

#[test]
fn test_parse_json_round_trip_shapes() {
    let json = parse_json(
        r#"{
                "model": {"type": "WordPiece", "vocab": {"[PAD]": 0, "hello": 1}},
                "added_tokens": [{"id": 42, "content": "<bos>"}],
                "array": [true, false, null, 1.5, "x"]
            }"#,
    )
    .unwrap();

    assert_eq!(
        json_path(&json, &["model", "type"]).and_then(JsonValue::as_str),
        Some("WordPiece")
    );
    assert_eq!(
        json_path(&json, &["model", "vocab", "hello"]).and_then(JsonValue::as_u64),
        Some(1)
    );
    assert_eq!(parse_added_tokens(&json).get("<bos>").copied(), Some(42));
}

#[test]
fn parse_json_unicode_escapes_require_four_hex_digits() {
    let json = parse_json(r#""\u0041\u00e9\u00E9\uD83D\uDE00""#).unwrap();
    assert_eq!(json.as_str(), Some("A\u{e9}\u{e9}\u{1f600}"));

    for malformed in [r#""\u+041""#, r#""\u-041""#, r#""\u 041""#, r#""\u004g""#] {
        assert!(parse_json(malformed).is_err(), "accepted {malformed}");
    }
}

#[test]
fn added_token_parsers_share_one_entry_policy() {
    let json = parse_json(
        r#"{
                "added_tokens": [
                    "not an object",
                    {"id": 1},
                    {"id": 4294967296, "content": "<big>"},
                    {"id": 2, "content": 7},
                    {"id": 3, "content": "", "special": true},
                    {"id": 4, "content": "", "special": false},
                    {"id": 5, "content": "<x>", "special": true},
                    {"id": 6, "content": "<y>"}
                ]
            }"#,
    )
    .unwrap();

    let by_content = parse_added_tokens(&json);
    assert_eq!(by_content.len(), 3);
    assert_eq!(by_content.get("").copied(), Some(4));
    assert_eq!(by_content.get("<x>").copied(), Some(5));
    assert_eq!(by_content.get("<y>").copied(), Some(6));

    assert_eq!(parse_added_token_ids(&json), vec![5, 6]);

    let rendered = parse_rendered_added_tokens(&json);
    assert_eq!(rendered.len(), 2);
    assert_eq!(rendered.get(&4).map(String::as_str), Some(""));
    assert_eq!(rendered.get(&6).map(String::as_str), Some("<y>"));
}

#[test]
fn test_parse_rendered_added_tokens_filters_special() {
    let json = parse_json(
        r#"{
                "added_tokens": [
                    {"id": 1, "content": "<|im_start|>", "special": true},
                    {"id": 2, "content": "</think>", "special": false},
                    {"id": 3, "content": "<think>"},
                    {"id": 4, "content": "<tool_call>", "special": false}
                ]
            }"#,
    )
    .unwrap();

    let rendered = parse_rendered_added_tokens(&json);
    // Keyed by id, so the map answers "what does this id render as".
    // special=true is excluded (HF skip_special_tokens=True swallows it).
    assert!(!rendered.values().any(|c| c == "<|im_start|>"));
    // special=false renders verbatim.
    assert_eq!(rendered.get(&2).map(String::as_str), Some("</think>"));
    // absent special field defaults to false → renders.
    assert_eq!(rendered.get(&3).map(String::as_str), Some("<think>"));
    assert_eq!(rendered.get(&4).map(String::as_str), Some("<tool_call>"));
    assert_eq!(rendered.len(), 3);
}

#[test]
fn test_lru_cache_evicts_oldest() {
    let cache = ThreadSafeLruCache::<String, Vec<u32>>::new(2);
    cache.insert("a".to_string(), vec![1]);
    cache.insert("b".to_string(), vec![2]);
    assert_eq!(
        cache.get(&"a".to_string()).map(|v| v.as_slice().to_vec()),
        Some(vec![1])
    );
    cache.insert("c".to_string(), vec![3]);
    assert!(cache.get(&"b".to_string()).is_none());
    assert_eq!(
        cache.get(&"a".to_string()).map(|v| v.as_slice().to_vec()),
        Some(vec![1])
    );
    assert_eq!(
        cache.get(&"c".to_string()).map(|v| v.as_slice().to_vec()),
        Some(vec![3])
    );
}

#[test]
fn test_invert_vocab() {
    let mut vocab = HashMap::new();
    vocab.insert("[PAD]".to_string(), 0);
    vocab.insert("hello".to_string(), 3);
    let inverse = invert_vocab(&vocab).unwrap();
    assert_eq!(inverse[0], "[PAD]");
    assert_eq!(inverse[3], "hello");
}

#[test]
fn invert_vocab_rejects_duplicate_ids_in_both_empty_token_orders() {
    for entries in [[("", 5), ("a", 5)], [("a", 5), ("", 5)]] {
        let error = invert_vocab_entries(entries.into_iter(), entries.len())
            .expect_err("duplicate IDs must be refused regardless of token order");
        assert!(
            error.to_string().contains("duplicate token id 5"),
            "{error}"
        );
    }
    let vocab = HashMap::from([(String::new(), 5), ("a".to_owned(), 5)]);
    assert!(invert_vocab(&vocab).is_err());
}

#[test]
fn invert_vocab_rejects_ordinary_duplicate_ids() {
    let entries = [("a", 1), ("b", 1)];
    let error = invert_vocab_entries(entries.into_iter(), entries.len())
        .expect_err("duplicate IDs must be refused");
    assert!(
        error.to_string().contains("duplicate token id 1"),
        "{error}"
    );
}

#[test]
fn invert_vocab_keeps_unique_empty_token_and_sparse_holes() {
    let entries = [("", 0), ("word", 3)];
    let inverse = invert_vocab_entries(entries.into_iter(), entries.len()).unwrap();
    assert_eq!(inverse, ["", "", "", "word"]);
    let vocab = HashMap::from([(String::new(), 0), ("word".to_owned(), 3)]);
    assert_eq!(invert_vocab(&vocab).unwrap(), inverse);
}

#[test]
fn test_vocab_id_overflowing_u32_rejected() {
    // A token id past u32::MAX would wrap under `as u32` (2^32 -> 0) and alias another
    // token. json_object_to_vocab must reject it at parse time, not corrupt the vocab.
    let json = parse_json(r#"{"[PAD]": 4294967296}"#).unwrap();
    assert!(
        json_object_to_vocab(&json).is_err(),
        "a vocab id past u32::MAX must be rejected, not wrapped"
    );
}

#[test]
fn test_vocab_id_at_u32_max_accepted() {
    // u32::MAX itself is in range and must be accepted (not rejected) — locks the
    // try_from boundary against an off-by-one that would reject the largest valid id.
    let json = parse_json(r#"{"x": 4294967295}"#).unwrap();
    let vocab = json_object_to_vocab(&json).expect("u32::MAX is a valid id");
    assert_eq!(vocab.get("x"), Some(&u32::MAX));
}

#[test]
fn test_invert_vocab_rejects_disproportionate_sparse_id() {
    // A vocabulary whose largest id vastly exceeds its entry count would force a giant
    // dense-table allocation (a single id of 4_294_967_295 -> ~100 GB) and abort the
    // process at load. invert_vocab caps the table at 16x the entry count and rejects.
    // Here: 1 entry, id 50 -> 51 slots, well past the 16x cap.
    let mut vocab = HashMap::new();
    vocab.insert("a".to_string(), 50u32);
    assert!(
        invert_vocab(&vocab).is_err(),
        "a single sparse id far past the entry count must be rejected"
    );
    // A normal gapped vocab (within the cap) still inverts fine — no regression.
    let mut dense = HashMap::new();
    dense.insert("a".to_string(), 0u32);
    dense.insert("b".to_string(), 3u32);
    assert!(invert_vocab(&dense).is_ok());
}

#[test]
fn test_invert_vocab_cap_boundary() {
    // The cap is `max_id >= len*16`. For a single entry (len 1, cap 16): id 15 -> 16
    // slots is the largest accepted table; id 16 trips the cap. Locks the off-by-one.
    let mut at_limit = HashMap::new();
    at_limit.insert("a".to_string(), 15u32);
    assert!(invert_vocab(&at_limit).is_ok(), "max_id == len*16 - 1 fits");
    let mut over_limit = HashMap::new();
    over_limit.insert("a".to_string(), 16u32);
    assert!(
        invert_vocab(&over_limit).is_err(),
        "max_id == len*16 must trip the cap"
    );
}

#[test]
fn test_added_token_id_overflowing_u32_skipped() {
    // parse_added_tokens is lenient: an id past u32::MAX is skipped, not wrapped into a
    // colliding id. A well-formed sibling entry is still parsed.
    let root = parse_json(
        r#"{"added_tokens":[{"content":"<bad>","id":4294967296},{"content":"<ok>","id":7}]}"#,
    )
    .unwrap();
    let tokens = parse_added_tokens(&root);
    assert_eq!(tokens.get("<ok>"), Some(&7));
    assert!(
        !tokens.contains_key("<bad>"),
        "an added-token id past u32::MAX must be skipped, not wrapped to a colliding id"
    );
}

#[test]
fn test_push_eos_preserving_limit_replaces_tail() {
    let mut ids = vec![10, 11];
    push_eos_preserving_limit(&mut ids, 99, 2);
    assert_eq!(ids, vec![10, 99]);

    push_eos_preserving_limit(&mut ids, 99, 0);
    assert!(ids.is_empty());
}

#[test]
fn test_parse_post_processor_template_special_ids() {
    // Synthetic TemplateProcessing where the template uses [CLS]/[SEP]
    // (e.g. BERT-style) but the model also happens to have <s>/</s> in vocab.
    // The IDs in special_tokens are the authoritative source for prefix/suffix.
    let raw = r#"{
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "[SEP]", "type_id": 0}}
                ],
                "special_tokens": {
                    "[CLS]": {"id": "[CLS]", "ids": [101], "tokens": ["[CLS]"]},
                    "[SEP]": {"id": "[SEP]", "ids": [102], "tokens": ["[SEP]"]}
                }
            }
        }"#;
    let root = parse_json(raw).unwrap();
    let pp = parse_post_processor_flags(&root);
    assert!(pp.add_bos, "template starts with SpecialToken → add_bos");
    assert!(pp.add_eos, "template ends with SpecialToken → add_eos");
    assert_eq!(pp.bos_id, Some(101), "[CLS] id authoritative");
    assert_eq!(pp.eos_id, Some(102), "[SEP] id authoritative");
}

#[test]
fn test_parse_post_processor_xlm_roberta_style() {
    // XLM-RoBERTa-style: <s>/</s> in template AND in special_tokens.
    let raw = r#"{
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "</s>", "type_id": 0}}
                ],
                "special_tokens": {
                    "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]},
                    "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]}
                }
            }
        }"#;
    let root = parse_json(raw).unwrap();
    let pp = parse_post_processor_flags(&root);
    assert_eq!(pp.bos_id, Some(0));
    assert_eq!(pp.eos_id, Some(2));
}

fn nested_arrays(depth: usize) -> String {
    format!("{}{}", "[".repeat(depth), "]".repeat(depth))
}

fn nested_objects(depth: usize) -> String {
    format!("{}1{}", r#"{"a":"#.repeat(depth), "}".repeat(depth))
}

fn assert_depth_refusal(result: Result<JsonValue, InferenceError>) {
    match result {
        Err(InferenceError::Tokenizer(msg)) => {
            assert!(
                msg.contains("depth limit of 64"),
                "unexpected message: {msg}"
            )
        }
        other => panic!("expected a tokenizer depth error, got {other:?}"),
    }
}

#[test]
fn test_parse_json_accepts_nesting_at_the_depth_limit() {
    assert!(parse_json(&nested_arrays(MAX_JSON_DEPTH)).is_ok());
    assert!(parse_json(&nested_objects(MAX_JSON_DEPTH)).is_ok());
}

#[test]
fn test_parse_json_refuses_nesting_one_past_the_depth_limit() {
    assert_depth_refusal(parse_json(&nested_arrays(MAX_JSON_DEPTH + 1)));
    assert_depth_refusal(parse_json(&nested_objects(MAX_JSON_DEPTH + 1)));
}

#[test]
fn test_parse_json_depth_counts_open_containers_not_siblings() {
    let siblings = format!("[{}]", vec![nested_arrays(MAX_JSON_DEPTH - 1); 8].join(","));
    assert!(parse_json(&siblings).is_ok());
}

#[test]
fn test_tokenizer_from_json_str_refuses_deep_nesting_on_a_default_stack() {
    let outcomes = std::thread::spawn(|| {
        [nested_arrays(100_000), nested_objects(100_000)].map(|text| match tokenizer_from_json_str(
            &text, 512,
        ) {
            Err(InferenceError::Tokenizer(msg)) => msg.contains("depth limit of 64"),
            _ => false,
        })
    })
    .join()
    .expect("parser thread panicked");
    assert_eq!(outcomes, [true, true]);
}

#[test]
fn token_cache_reuses_the_map_key_on_hits_and_replacements() {
    let cache = TokenCache::new(8);
    let text = "λ".repeat(8_192);
    let first: Arc<str> = Arc::from(text.as_str());
    let old = cache.insert(first.clone(), vec![1]);
    let replacement: Arc<str> = Arc::from(text.as_str());
    assert!(!Arc::ptr_eq(&first, &replacement));
    assert_eq!(cache.get(&replacement).unwrap().as_slice(), [1]);
    cache.insert(replacement, vec![2]);
    assert_eq!(cache.get_borrowed(text.as_str()).unwrap().as_slice(), [2]);
    assert_eq!(old.as_slice(), [1]);

    let state = cache.state.lock().unwrap();
    assert_eq!(state.order.len(), 4);
    assert!(state.order.iter().all(|(key, _)| Arc::ptr_eq(key, &first)));
}

#[test]
fn lru_hit_history_stays_bounded_by_configured_capacity() {
    let cache = ThreadSafeLruCache::<String, u32>::new(1);
    let key = "a".to_owned();
    cache.insert(key.clone(), 7);
    for _ in 0..10_000 {
        assert_eq!(cache.get(&key).as_deref(), Some(&7));
    }
    let state = cache.state.lock().unwrap();
    assert_eq!(state.map.len(), 1);
    assert!(
        state.order.len() <= 4 * cache.capacity(),
        "LRU history grew to {} for capacity {}",
        state.order.len(),
        cache.capacity()
    );
}

#[test]
fn lru_replacement_history_stays_bounded_by_configured_capacity() {
    let cache = ThreadSafeLruCache::<String, u32>::new(1);
    let key = "a".to_owned();
    for value in 0..10_000 {
        cache.insert(key.clone(), value);
    }
    assert_eq!(cache.get(&key).as_deref(), Some(&9_999));
    let state = cache.state.lock().unwrap();
    assert_eq!(state.map.len(), 1);
    assert!(
        state.order.len() <= 4 * cache.capacity(),
        "replacement history grew to {} for capacity {}",
        state.order.len(),
        cache.capacity()
    );
}

#[test]
fn lru_concurrent_hit_history_stays_bounded() {
    let cache = ThreadSafeLruCache::<String, u32>::new(1);
    let key = "a".to_owned();
    cache.insert(key.clone(), 7);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let cache = &cache;
            let key = &key;
            scope.spawn(move || {
                for _ in 0..2_500 {
                    assert_eq!(cache.get(key).as_deref(), Some(&7));
                }
            });
        }
    });
    let state = cache.state.lock().unwrap();
    assert_eq!(state.map.len(), 1);
    assert!(
        state.order.len() <= 4 * cache.capacity(),
        "concurrent hit history grew to {}",
        state.order.len()
    );
}

#[test]
fn lru_empty_and_zero_capacity_do_not_retain_history() {
    let key = "a".to_owned();
    let empty = ThreadSafeLruCache::<String, u32>::new(1);
    assert!(empty.get(&key).is_none());
    let state = empty.state.lock().unwrap();
    assert!(state.map.is_empty());
    assert!(state.order.is_empty());
    drop(state);

    let disabled = ThreadSafeLruCache::<String, u32>::new(0);
    disabled.insert(key.clone(), 7);
    assert!(disabled.get(&key).is_none());
    let state = disabled.state.lock().unwrap();
    assert!(state.map.is_empty());
    assert!(state.order.is_empty());
}

#[test]
fn lru_frequently_hit_entry_survives_next_eviction() {
    let cache = ThreadSafeLruCache::<String, u32>::new(2);
    let a = "a".to_owned();
    let b = "b".to_owned();
    let c = "c".to_owned();
    cache.insert(a.clone(), 1);
    cache.insert(b.clone(), 2);
    for _ in 0..10_000 {
        assert_eq!(cache.get(&a).as_deref(), Some(&1));
    }
    cache.insert(c.clone(), 3);
    assert!(cache.get(&b).is_none());
    assert_eq!(cache.get(&a).as_deref(), Some(&1));
    assert_eq!(cache.get(&c).as_deref(), Some(&3));
}

#[test]
fn lru_history_stays_bounded_across_many_keys_and_preserves_recency() {
    let cache = ThreadSafeLruCache::<String, u32>::new(64);
    let keys: Vec<String> = (0..64).map(|i| format!("key_{i}")).collect();
    for (i, key) in keys.iter().enumerate() {
        cache.insert(key.clone(), i as u32);
    }
    for _ in 0..200 {
        for (i, key) in keys.iter().enumerate() {
            assert_eq!(cache.get(key).as_deref(), Some(&(i as u32)));
        }
    }
    {
        let state = cache.state.lock().unwrap();
        assert_eq!(state.map.len(), 64);
        assert!(
            state.order.len() <= 4 * cache.capacity(),
            "multi-key history grew to {}",
            state.order.len()
        );
    }
    for key in &keys[1..] {
        assert!(cache.get(key).is_some());
    }
    assert_eq!(cache.get(&keys[0]).as_deref(), Some(&0));
    cache.insert("new".to_owned(), 64);
    assert!(cache.get(&keys[1]).is_none(), "oldest key must be evicted");
    assert_eq!(cache.get(&keys[0]).as_deref(), Some(&0));
    assert_eq!(cache.get(&keys[2]).as_deref(), Some(&2));
    assert_eq!(cache.get(&"new".to_owned()).as_deref(), Some(&64));
}

#[test]
fn roberta_family_position_cap_excludes_the_padding_rows() {
    let usable = |text: &str| {
        let json = parse_json(text).unwrap();
        usable_positions(&json, &["max_position_embeddings"], 514)
    };
    assert_eq!(
        usable(r#"{"model_type":"xlm-roberta","pad_token_id":1}"#),
        Some(512)
    );
    assert_eq!(
        usable(r#"{"model_type":"roberta","pad_token_id":1}"#),
        Some(512)
    );
    assert_eq!(
        usable(r#"{"model_type":"bert","pad_token_id":0}"#),
        Some(514)
    );
    assert_eq!(usable(r#"{"pad_token_id":1}"#), Some(514));
    assert_eq!(usable(r#"{"model_type":"xlm-roberta"}"#), None);
    let json = parse_json(r#"{"model_type":"xlm-roberta","pad_token_id":1}"#).unwrap();
    assert_eq!(
        usable_positions(&json, &["model_max_length"], 512),
        Some(512)
    );
}
