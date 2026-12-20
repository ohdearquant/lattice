//! An untyped subschema (`{}` or `true`) accepts any JSON value, containers
//! included, up to `UNTYPED_VALUE_NESTING` nested containers.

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
fn nesting_past_the_bound_admits_only_empty_containers() {
    let grammar = grammar(&json!({}));
    for (open, close) in [("[", "]"), ("{\"k\":", "}")] {
        let n = UNTYPED_VALUE_NESTING;
        for (input, accepted) in [
            (nested(n, open, "1", close), true),
            (nested(n, open, "[]", close), true),
            (nested(n, open, "{}", close), true),
            (nested(n + 1, open, "1", close), false),
            (nested(n, open, "[1]", close), false),
        ] {
            assert_eq!(accepts(&grammar, input.as_bytes()), accepted, "{input}");
        }
    }
}
