//! A compile error for a member that accepts no value names where that member
//! sits in the instance.

use super::*;
use serde_json::json;

fn refusal(schema: &Value) -> String {
    compile(schema).expect_err("the schema must not compile").0
}

fn names(schema: Value, path: &str) {
    assert_eq!(
        refusal(&schema),
        format!("unsatisfiable schema: `{path}` accepts no value"),
        "{schema}"
    );
}

#[test]
fn a_required_property_is_named() {
    names(
        json!({"type":"object","properties":{"a":{"type":"integer","const":"x"}},"required":["a"]}),
        "$.a",
    );
}

#[test]
fn nested_properties_are_named_outermost_first() {
    names(
        json!({
            "type":"object",
            "properties":{"outer":{"type":"object","properties":{"inner":false},"required":["inner"]}},
            "required":["outer"]
        }),
        "$.outer.inner",
    );
}

#[test]
fn array_elements_are_named_by_index() {
    names(
        json!({"type":"array","items":{"type":"integer","const":"x"},"minItems":1}),
        "$[0]",
    );
    names(
        json!({"type":"array","prefixItems":[{"const":1},false],"minItems":2}),
        "$[1]",
    );
    names(
        json!({"type":"array","prefixItems":[{"const":1}],"items":false,"minItems":2}),
        "$[1]",
    );
}

#[test]
fn the_first_position_that_cannot_be_filled_is_named() {
    names(
        json!({"type":"array","prefixItems":[{"const":1},false,false],"minItems":3}),
        "$[1]",
    );
}

#[test]
fn objects_and_arrays_combine_in_one_path() {
    names(
        json!({
            "type":"object",
            "properties":{"list":{
                "type":"array",
                "prefixItems":[{"type":"object","properties":{"k":{"type":"boolean","enum":[1]}},"required":["k"]}],
                "minItems":1
            }},
            "required":["list"]
        }),
        "$.list[0].k",
    );
}

#[test]
fn a_property_name_that_is_not_an_identifier_is_quoted() {
    names(
        json!({"type":"object","properties":{"a b":false},"required":["a b"]}),
        "$[\"a b\"]",
    );
    names(
        json!({"type":"object","properties":{"1x":false},"required":["1x"]}),
        "$[\"1x\"]",
    );
}

#[test]
fn a_member_behind_a_ref_is_named_relative_to_the_ref_target() {
    let schema = json!({
        "$defs":{"D":{"type":"object","properties":{"d":false},"required":["d"]}},
        "anyOf":[{"$ref":"#/$defs/D"},{"const":7}]
    });
    assert_eq!(
        refusal(&schema),
        "unsatisfiable schema: `$.d` accepts no value (`$` is the schema at `#/$defs/D`)"
    );
}

#[test]
fn a_member_behind_a_ref_with_sibling_keywords_is_named_relative_to_the_ref_target() {
    let schema = json!({
        "$defs":{"D":{"type":"object","properties":{"d":false}}},
        "anyOf":[{"$ref":"#/$defs/D","required":["d"]},{"const":7}]
    });
    assert_eq!(
        refusal(&schema),
        "unsatisfiable schema: `$.d` accepts no value (`$` is the schema at `#/$defs/D`)"
    );
}

#[test]
fn a_root_that_accepts_no_value_keeps_its_message() {
    assert_eq!(
        refusal(&json!({"type":"integer","const":"x"})),
        UNSATISFIABLE_TYPED_LITERAL
    );
    assert_eq!(
        refusal(&json!({"anyOf":[false,false]})),
        UNSATISFIABLE_TYPED_LITERAL
    );
}

#[test]
fn an_optional_member_that_accepts_no_value_is_still_omitted() {
    let grammar = compile(
        &json!({"type":"object","properties":{"a":false,"b":{"const":1}},"required":["b"]}),
    )
    .unwrap();
    assert!(accepts(&grammar, br#"{"b":1}"#));
    assert!(rejects(&grammar, br#"{"a":1,"b":1}"#));
}
