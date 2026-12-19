//! An untyped subschema (`{}` or `true`) accepts any JSON value, including
//! non-empty objects and arrays nested to any depth.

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

#[test]
fn an_untyped_property_accepts_non_empty_containers() {
    check(
        &json!({"type":"object","properties":{"meta":{}},"required":["meta"]}),
        &[
            br#"{"meta":{"a":1}}"#,
            br#"{"meta":[1]}"#,
            br#"{"meta":{"a":1,"b":"x","c":null}}"#,
            br#"{"meta":[1,"a",true,null,{},[]]}"#,
            br#"{"meta":{"a":{"b":[1,{"c":[null]}]}}}"#,
            br#"{"meta": { "a" : 1 , "b" : [ 2 , 3 ] } }"#,
            br#"{"meta":{}}"#,
            br#"{"meta":[]}"#,
        ],
        &[
            br#"{"meta":{"a":1,}}"#,
            br#"{"meta":{a:1}}"#,
            br#"{"meta":{"a"}}"#,
            br#"{"meta":{"a":}}"#,
            br#"{"meta":{,}}"#,
            br#"{"meta":[1,]}"#,
            br#"{"meta":[,1]}"#,
            br#"{"meta":[1 2]}"#,
            br#"{"meta":{"a":1}"#,
            br#"{"meta":{"a":1]}"#,
        ],
    );
}

#[test]
fn every_untyped_position_accepts_nested_values() {
    let value = br#"{"a":[1,{"b":[]}],"c":{"d":null}}"#.as_slice();
    let list = br#"[[1],[2,[3,{"e":4}]]]"#.as_slice();
    for sub in [json!({}), json!(true)] {
        check(&sub, &[value, list], &[b"[[1],]", b"{\"a\":[}"]);
        check(
            &json!({"type":"array","items":sub.clone()}),
            &[&[b"[".as_slice(), value, b",", list, b"]"].concat()],
            &[b"[[1],]"],
        );
        check(
            &json!({"type":"array","prefixItems":[sub.clone()]}),
            &[
                &[b"[".as_slice(), value, b"]"].concat(),
                &[b"[".as_slice(), list, b"]"].concat(),
            ],
            &[&[b"[".as_slice(), value, b",", list, b"]"].concat()],
        );
        check(
            &json!({"type":"object","properties":{"x":sub.clone()},"required":["x"]}),
            &[
                &[b"{\"x\":".as_slice(), value, b"}"].concat(),
                &[b"{\"x\":".as_slice(), list, b"}"].concat(),
            ],
            &[b"{\"x\":{\"a\":}}"],
        );
        check(
            &json!({"anyOf":[sub, {"type":"integer"}]}),
            &[value, list, b"7"],
            &[b"{\"a\" 1}"],
        );
    }
}

#[test]
fn an_untyped_array_nests_its_elements() {
    check(
        &json!({"type":"array"}),
        &[b"[[1]]", br#"[{"a":1}]"#, br#"[[],[[]],{"b":[{}]}]"#],
        &[b"[[1],]", br#"[{"a":1,}]"#],
    );
    check(
        &json!({"type":"array","minItems":1,"maxItems":2}),
        &[b"[[1]]", br#"[{"a":[1]},2]"#],
        &[b"[]", b"[1,2,[3]]"],
    );
}

#[test]
fn deep_nesting_is_accepted() {
    let depth = 200;
    let arrays = ["[".repeat(depth), "1".to_string(), "]".repeat(depth)].concat();
    let objects = ["{\"k\":".repeat(depth), "1".to_string(), "}".repeat(depth)].concat();
    check(
        &json!({}),
        &[arrays.as_bytes(), objects.as_bytes()],
        &[&arrays.as_bytes()[..arrays.len() - 1]],
    );
}

/// The untyped grammar and `serde_json` agree on which documents are JSON.
#[test]
fn untyped_root_matches_serde_json_on_containers() {
    let documents: [&[u8]; 24] = [
        br#"{}"#,
        br#"[]"#,
        br#"{ }"#,
        br#"[ ]"#,
        br#"{"a":1}"#,
        br#"{"a":1,"a":2}"#,
        br#"{"":[]}"#,
        br#"{"a\"b":"c\nd"}"#,
        br#"[1,[2,[3,[4]]]]"#,
        br#"[{"a":[{"b":{}}]}]"#,
        br#"{"a" : [ 1 , 2 ] , "b" : { } }"#,
        br#"["x",-1.5,true,false,null]"#,
        br#"{"a":1,}"#,
        br#"[1,]"#,
        br#"[,]"#,
        br#"{,}"#,
        br#"{"a"}"#,
        br#"{"a":}"#,
        br#"{1:2}"#,
        br#"[1 2]"#,
        br#"{"a":1 "b":2}"#,
        br#"[[]"#,
        br#"{"a":[}"#,
        br#"[1]]"#,
    ];
    let grammar = grammar(&json!({}));
    for document in documents {
        assert_eq!(
            accepts(&grammar, document),
            serde_json::from_slice::<Value>(document).is_ok(),
            "grammar and serde_json disagree on {:?}",
            String::from_utf8_lossy(document)
        );
    }
}
