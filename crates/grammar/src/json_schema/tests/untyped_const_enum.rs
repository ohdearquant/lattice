//! An untyped `enum` with a non-string member and a sibling `const` accepts
//! only the members equal to the `const`.

use super::*;
use serde_json::json;

fn check(schema: &Value, accepted: &[&[u8]], refused: &[&[u8]]) {
    let grammar = compile(schema).unwrap_or_else(|error| panic!("{schema} must compile: {error}"));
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

#[test]
fn a_const_narrows_an_untyped_non_string_enum() {
    check(&json!({"const": 1, "enum": [1, 2]}), &[b"1"], &[b"2"]);
    check(
        &json!({"const": true, "enum": [true, false, null]}),
        &[b"true"],
        &[b"false", b"null"],
    );
    check(
        &json!({"const": null, "enum": [0, null, false]}),
        &[b"null"],
        &[b"0", b"false"],
    );
    check(
        &json!({"const": [1], "enum": [[1], [2]]}),
        &[b"[1]"],
        &[b"[2]"],
    );
    check(
        &json!({"const": {"a": 1}, "enum": [{"a": 1}, {"a": 2}]}),
        &[br#"{"a":1}"#],
        &[br#"{"a":2}"#],
    );
}

#[test]
fn a_const_narrows_a_mixed_enum() {
    check(
        &json!({"const": "a", "enum": ["a", 1]}),
        &[br#""a""#],
        &[b"1"],
    );
    check(
        &json!({"const": 1, "enum": ["a", 1]}),
        &[b"1"],
        &[br#""a""#],
    );
}

#[test]
fn a_const_keeps_an_enum_member_equal_by_value() {
    check(&json!({"const": 1, "enum": [1.0, 2]}), &[b"1.0"], &[b"2"]);
}

#[test]
fn a_const_outside_the_enum_accepts_nothing() {
    let schema = json!({"const": 3, "enum": [1, 2]});
    let result = compile(&schema);
    if let Ok(grammar) = &result {
        for input in [b"1".as_slice(), b"2", b"3"] {
            assert!(
                rejects(grammar, input),
                "{schema} accepted {:?}",
                String::from_utf8_lossy(input)
            );
        }
    }
    let error = result.expect_err("a const outside the enum must not compile");
    assert_eq!(error.0, "unsatisfiable schema: no finite JSON value");

    check(
        &json!({"anyOf": [{"const": 3, "enum": [1, 2]}, {"type": "null"}]}),
        &[b"null"],
        &[b"1", b"2", b"3"],
    );
    check(
        &json!({"type": "object", "properties": {"k": {"const": 3, "enum": [1, 2]}}}),
        &[b"{}"],
        &[br#"{"k":1}"#, br#"{"k":3}"#],
    );
}

#[test]
fn a_narrowed_enum_holds_in_nested_positions() {
    check(
        &json!({
            "type": "object",
            "properties": {"k": {"const": true, "enum": [true, false]}},
            "required": ["k"]
        }),
        &[br#"{"k":true}"#],
        &[br#"{"k":false}"#],
    );
    check(
        &json!({"anyOf": [{"const": 1, "enum": [1, 2]}, {"type": "string"}]}),
        &[b"1", br#""x""#],
        &[b"2"],
    );
    check(
        &json!({"type": "array", "items": {"const": 2, "enum": [1, 2, 3]}}),
        &[b"[2,2]", b"[]"],
        &[b"[1]", b"[2,3]"],
    );
}

#[test]
fn a_const_does_not_lift_the_enum_member_cap() {
    let members: Vec<Value> = (0..=MAX_STRING_LITERALS).map(Value::from).collect();
    for schema in [
        json!({"const": 0, "enum": members}),
        json!({"type": "integer", "const": 0, "enum": members}),
        json!({"type": ["integer", "null"], "const": 0, "enum": members}),
    ] {
        let error = compile(&schema).expect_err("the cap applies to the enum as written");
        assert!(error.0.contains("enum value count"), "{error}");
    }
}

#[test]
fn an_untyped_enum_without_a_const_is_unchanged() {
    check(
        &json!({"enum": [1, "a", null, true]}),
        &[b"1", br#""a""#, b"null", b"true"],
        &[b"2", b"false"],
    );
}
