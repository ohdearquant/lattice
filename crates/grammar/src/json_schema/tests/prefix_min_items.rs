//! `minItems` above the `prefixItems` length: the elements after the prefix
//! come from `items`, the first `minItems - prefixItems.len()` of them are
//! required and the rest are bounded by `maxItems`.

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

fn refusal(schema: &Value) -> String {
    compile(schema).expect_err("the schema must not compile").0
}

#[test]
fn items_supply_the_elements_minitems_requires_after_the_prefix() {
    check(
        &json!({"type":"array","prefixItems":[{"const":1}],"items":{"const":2},"minItems":2}),
        &[b"[1,2]", b"[1,2,2]", b"[1,2,2,2,2]"],
        &[b"[1]", b"[]", b"[1,1]", b"[2,2]", b"[1,2,1]"],
    );
}

#[test]
fn exactly_minitems_one_more_and_one_fewer() {
    check(
        &json!({"type":"array","prefixItems":[{"const":1}],"items":{"const":2},"minItems":3}),
        &[b"[1,2,2]", b"[1,2,2,2]"],
        &[b"[1,2]", b"[1]"],
    );
}

#[test]
fn maxitems_bounds_the_elements_after_the_required_run() {
    check(
        &json!({"type":"array","prefixItems":[{"const":1}],"items":{"const":2},"minItems":2,"maxItems":3}),
        &[b"[1,2]", b"[1,2,2]"],
        &[b"[1]", b"[1,2,2,2]"],
    );
    check(
        &json!({"type":"array","prefixItems":[{"const":1},{"const":3}],"items":{"const":2},"minItems":4,"maxItems":4}),
        &[b"[1,3,2,2]"],
        &[b"[1,3,2]", b"[1,3,2,2,2]", b"[1,3]"],
    );
}

#[test]
fn the_required_run_uses_the_prefix_separator_and_whitespace_rules() {
    check(
        &json!({"type":"array","prefixItems":[{"const":1}],"items":{"const":2},"minItems":3}),
        &[b"[ 1 , 2 , 2 ]", b"[1 ,2, 2]", b"[\n1,\n2,\n2\n]"],
        &[b"[1,2,2,]", b"[1,,2,2]", b"[1 2 2]", b"[1,2 2]"],
    );
}

#[test]
fn false_items_cannot_reach_minitems_above_the_prefix() {
    let error =
        refusal(&json!({"type":"array","prefixItems":[{"const":1}],"items":false,"minItems":2}));
    assert!(error.contains("unsatisfiable"), "{error}");
}

#[test]
fn an_unsatisfiable_prefix_position_cannot_reach_minitems_above_the_prefix() {
    let error = refusal(&json!({
        "type":"array",
        "prefixItems":[{"const":1},false],
        "items":{"const":2},
        "minItems":3
    }));
    assert!(error.contains("unsatisfiable"), "{error}");
}

#[test]
fn maxitems_below_minitems_stays_an_error() {
    let error = refusal(&json!({
        "type":"array",
        "prefixItems":[{"const":1}],
        "items":{"const":2},
        "minItems":3,
        "maxItems":2
    }));
    assert!(error.contains("maxItems (2) < minItems (3)"), "{error}");
}

#[test]
fn minitems_above_the_prefix_without_items_is_refused_by_name() {
    let error = refusal(&json!({"type":"array","prefixItems":[{"const":1}],"minItems":2}));
    assert!(
        error.contains("minItems (2) > prefixItems length (1) needs an `items` schema"),
        "{error}"
    );
}
