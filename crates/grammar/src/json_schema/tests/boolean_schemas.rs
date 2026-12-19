//! Boolean schemas: `true` accepts any value and `false` accepts none, wherever
//! they appear as a subschema.

use super::*;
use serde_json::json;

fn grammar(schema: &Value) -> CompiledGrammar {
    compile(schema).unwrap_or_else(|error| panic!("{schema} must compile: {error}"))
}

fn check(schema: &Value, accepted: &[&[u8]], refused: &[&[u8]]) {
    let grammar = grammar(schema);
    for input in accepted {
        assert!(
            accepts(&grammar, input),
            "{schema} refused {:?}",
            String::from_utf8_lossy(input)
        );
    }
    for input in refused {
        assert!(
            rejects(&grammar, input),
            "{schema} accepted {:?}",
            String::from_utf8_lossy(input)
        );
    }
}

fn assert_accepts_nothing(schema: &Value) {
    let error = compile(schema).expect_err("a schema that accepts no value must not compile");
    assert!(error.0.contains("unsatisfiable"), "{schema}: {error}");
}

#[test]
fn false_items_allow_only_the_empty_array() {
    check(
        &json!({"type":"array","items":false}),
        &[b"[]", b"[ ]"],
        &[b"[1]", b"[null]", b"[[]]"],
    );
    assert_accepts_nothing(&json!({"type":"array","items":false,"minItems":1}));
}

#[test]
fn false_items_after_a_prefix_allow_only_the_prefix() {
    check(
        &json!({"type":"array","prefixItems":[{"const":1}],"items":false}),
        &[b"[]", b"[1]"],
        &[b"[1,2]", b"[1,1]", b"[2]"],
    );
}

#[test]
fn a_false_prefix_position_ends_the_array_before_it() {
    check(
        &json!({"type":"array","prefixItems":[{"const":1},false,{"const":3}]}),
        &[b"[]", b"[1]"],
        &[b"[1,2]", b"[1,3]", b"[1,2,3]"],
    );
    assert_accepts_nothing(&json!({"type":"array","prefixItems":[false],"minItems":1}));
}

#[test]
fn a_required_false_property_accepts_no_object() {
    assert_accepts_nothing(&json!({"type":"object","properties":{"x":false},"required":["x"]}));
}

#[test]
fn an_optional_false_property_may_only_be_omitted() {
    check(
        &json!({"type":"object","properties":{"x":false}}),
        &[b"{}"],
        &[b"{\"x\":1}", b"{\"x\":null}"],
    );
    check(
        &json!({"type":"object","properties":{"x":false,"y":{"type":"integer"}},"required":["y"]}),
        &[b"{\"y\":1}"],
        &[b"{\"x\":1,\"y\":1}", b"{\"y\":1,\"x\":1}", b"{}"],
    );
}

#[test]
fn a_false_branch_drops_out_of_a_union() {
    let union = |keyword: &str, branches: Value| {
        Value::Object(serde_json::Map::from_iter([(
            keyword.to_string(),
            branches,
        )]))
    };
    for keyword in ["anyOf", "oneOf"] {
        check(
            &union(keyword, json!([false, {"type":"integer"}])),
            &[b"1", b"-7"],
            &[b"\"a\"", b"null", b"{}"],
        );
        assert_accepts_nothing(&union(keyword, json!([false, false])));
    }
}

#[test]
fn a_false_root_is_refused_by_name() {
    let error = compile(&json!(false)).expect_err("a false root accepts no value");
    assert_eq!(
        error.0,
        "the root schema is `false`, which accepts no value"
    );
}

#[test]
fn true_accepts_what_an_empty_schema_accepts() {
    let inputs: [&[u8]; 12] = [
        b"1",
        b"\"a\"",
        b"null",
        b"true",
        b"[]",
        b"{}",
        b"[1]",
        b"[1,\"a\"]",
        b"{\"k\":[]}",
        b"{\"x\":1}",
        b"",
        b"[1,]",
    ];
    let in_position = |sub: Value| {
        [
            sub.clone(),
            json!({"type":"array","items":sub.clone()}),
            json!({"type":"array","prefixItems":[sub.clone()]}),
            json!({"type":"object","properties":{"x":sub.clone()},"required":["x"]}),
            json!({"anyOf":[sub, {"type":"integer"}]}),
        ]
    };
    for (with_true, with_empty) in in_position(json!(true)).iter().zip(in_position(json!({}))) {
        let (with_true, with_empty) = (grammar(with_true), grammar(&with_empty));
        for input in inputs {
            for wrapped in [input.to_vec(), [b"[".as_slice(), input, b"]"].concat()] {
                assert_eq!(
                    accepts(&with_true, &wrapped),
                    accepts(&with_empty, &wrapped),
                    "`true` and `{{}}` differ on {:?}",
                    String::from_utf8_lossy(&wrapped)
                );
            }
        }
    }
    check(
        &json!(true),
        &[b"1", b"\"a\"", b"null", b"[]", b"{}"],
        &[b""],
    );
    check(
        &json!({"type":"object","properties":{"x":true},"required":["x"]}),
        &[b"{\"x\":1}", b"{\"x\":\"a\"}"],
        &[b"{}"],
    );
}
