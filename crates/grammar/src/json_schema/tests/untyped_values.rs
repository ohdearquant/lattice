//! An untyped subschema (`{}` or `true`) accepts any JSON value, containers
//! included, nested to any depth the matcher's stack holds.

use super::*;
use serde_json::json;

fn grammar(schema: &Value) -> CompiledGrammar {
    compile(schema).unwrap_or_else(|error| panic!("{schema} must compile: {error}"))
}

fn nested(depth: usize, open: &str, inner: &str, close: &str) -> String {
    format!("{}{inner}{}", open.repeat(depth), close.repeat(depth))
}

#[test]
fn an_untyped_property_accepts_non_empty_objects_and_arrays() {
    let grammar = grammar(&json!({"type":"object","properties":{"meta":{}},"required":["meta"]}));
    for input in [
        &b"{\"meta\":1}"[..],
        b"{\"meta\":{\"a\":1}}",
        b"{\"meta\":[1]}",
        b"{\"meta\":{\"a\":[1,{\"c\":null}],\"b\":\"x\"}}",
        b"{\"meta\": [ 1 , \"a\" , true ] }",
        b"{\"meta\":{}}",
        b"{\"meta\":[]}",
    ] {
        assert!(
            accepts(&grammar, input),
            "refused {:?}",
            String::from_utf8_lossy(input)
        );
    }
    for input in [
        &b"{\"meta\":{\"a\":}}"[..],
        b"{\"meta\":[1,]}",
        b"{\"meta\":{1:2}}",
        b"{\"meta\":{\"a\" 1}}",
        b"{\"meta\":[1 2]}",
        b"{\"meta\":[1}",
    ] {
        assert!(
            rejects(&grammar, input),
            "accepted {:?}",
            String::from_utf8_lossy(input)
        );
    }
}

#[test]
fn every_untyped_position_accepts_containers() {
    for schema in [
        json!({}),
        json!(true),
        json!({"type":"array","items":{}}),
        json!({"type":"array"}),
        json!({"type":"array","prefixItems":[{}]}),
        json!({"anyOf":[{}, {"type":"integer"}]}),
    ] {
        let grammar = grammar(&schema);
        let array = matches!(schema.get("type"), Some(Value::String(t)) if t == "array");
        for value in [&b"{\"a\":[1]}"[..], b"[{\"b\":null}]"] {
            let input = if array {
                [b"[".as_slice(), value, b"]"].concat()
            } else {
                value.to_vec()
            };
            assert!(
                accepts(&grammar, &input),
                "{schema} refused {:?}",
                String::from_utf8_lossy(&input)
            );
        }
    }
}

#[test]
fn untyped_values_nest_to_any_depth() {
    let root = grammar(&json!({}));
    let property = grammar(&json!({"type":"object","properties":{"meta":{}},"required":["meta"]}));
    for (open, close) in [("[", "]"), ("{\"k\":", "}")] {
        for depth in [9, 64, 512] {
            for inner in ["1", "[]", "{}", "[1,{\"a\":null}]"] {
                let value = nested(depth, open, inner, close);
                assert!(
                    accepts(&root, value.as_bytes()),
                    "refused {depth} levels of {open} around {inner}"
                );
                let wrapped = format!("{{\"meta\":{value}}}");
                assert!(
                    accepts(&property, wrapped.as_bytes()),
                    "property refused {depth} levels of {open} around {inner}"
                );
            }
            let extra_close = format!("{}1{}", open.repeat(depth), close.repeat(depth + 1));
            assert!(
                rejects(&root, extra_close.as_bytes()),
                "accepted {depth} levels with an extra close"
            );
            let unclosed = format!("{}1{}", open.repeat(depth), close.repeat(depth - 1));
            assert!(
                rejects(&root, unclosed.as_bytes()),
                "accepted {depth} levels with one left open"
            );
        }
    }
}

/// Past the matcher's stack, generation ends with an error from both
/// `mask_logits` and `advance`: the limit is never reported as a rejection,
/// and no mask is produced for a state the matcher cannot classify.
#[test]
fn nesting_past_the_matcher_stack_is_an_error_not_a_rejection() {
    use crate::{GrammarEngine, GrammarSpec};

    let vocab = vec![b"[".to_vec(), b"]".to_vec(), b"1".to_vec()];
    let engine = GrammarEngine::new(&GrammarSpec::JsonSchema(json!({})), vocab)
        .unwrap_or_else(|error| panic!("`{{}}` must build an engine: {error}"));
    let mut state = engine.initial_state();
    let mut depth = 0usize;
    let (last_good, error) = loop {
        let before = state.clone();
        match engine.advance(&mut state, 0) {
            Ok(true) => depth += 1,
            Ok(false) => panic!("`[` rejected after {depth} levels"),
            Err(error) => break (before, error),
        }
        assert!(
            depth <= crate::pda::MAX_PDA_DEPTH,
            "no limit after {depth} levels"
        );
    };
    assert!(depth >= 4_000, "limit reached after only {depth} levels");
    assert!(
        error.to_string().contains("too deeply nested"),
        "advance: {error}"
    );

    let mut state = last_good;
    let mut logits = vec![0.0f32; 3];
    let mask = engine.mask_logits(&mut state, &mut logits);
    assert!(
        mask.as_ref()
            .is_err_and(|error| error.to_string().contains("too deeply nested")),
        "mask at {depth} levels: {mask:?}"
    );
}
