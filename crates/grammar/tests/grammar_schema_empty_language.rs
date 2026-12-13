use lattice_grammar::json_schema::compile_json_schema;
use lattice_grammar::pda::{CompiledGrammar, GrammarState, StepResult, Symbol, advance_byte};
use serde_json::{Value, json};

fn impossible() -> Value {
    json!({"type": "string", "enum": [1, 2]})
}

fn compile(schema: &Value) -> CompiledGrammar {
    let grammar = compile_json_schema(schema).expect("productive schema must compile");
    let mut seen = vec![false; grammar.rules.len()];
    let mut pending = vec![0];
    while let Some(id) = pending.pop() {
        if seen[id] {
            continue;
        }
        seen[id] = true;
        let rule = &grammar.rules[id];
        assert!(
            !rule.alts.is_empty(),
            "reachable zero-alternative rule: {}",
            rule.name
        );
        for alt in &rule.alts {
            for symbol in alt {
                if let Symbol::NonTerminal(target) = symbol {
                    assert!(*target < grammar.rules.len());
                    pending.push(*target);
                }
            }
        }
    }
    grammar
}

fn accepts(grammar: &CompiledGrammar, input: &str) -> bool {
    let mut state = GrammarState::initial();
    for byte in input.bytes() {
        match advance_byte(&mut state, grammar, byte) {
            StepResult::Accepted => {}
            StepResult::Rejected => return false,
            StepResult::StackLimitExceeded => panic!("PDA limit while matching {input:?}"),
        }
    }
    state.is_complete()
}

fn assert_empty(schema: &Value) {
    let error = compile_json_schema(schema).expect_err("empty root must not become epsilon");
    assert!(error.0.contains("unsatisfiable"), "{error}");
}

#[test]
fn boolean_schemas_preserve_literals_and_member_paths() {
    let bad = |schema: Value| compile_json_schema(&schema).unwrap_err().0;
    assert_eq!(
        bad(json!(false)),
        "unsatisfiable schema: false accepts no value"
    );
    assert!(accepts(&compile(&json!(true)), "1"));
    for literal in [json!({"const":false}), json!({"enum":[false]})] {
        let g = compile(&literal);
        assert!(accepts(&g, "false") && !accepts(&g, "true"));
    }
    let g = compile(&json!({"type":"boolean","default":false}));
    assert!(accepts(&g, "false") && accepts(&g, "true"));

    for live in [false, true] {
        let mut schema = json!({"type":"object","properties":{"x":live}});
        let g = compile(&schema);
        assert!(accepts(&g, "{}"));
        assert_eq!(accepts(&g, r#"{"x":1}"#), live);
        schema["required"] = json!(["x"]);
        let required = compile_json_schema(&schema);
        assert_eq!(
            required.as_ref().is_ok_and(|g| accepts(g, r#"{"x":1}"#)),
            live
        );
        assert!(!required.as_ref().is_ok_and(|g| accepts(g, "{}")));
        if !live {
            assert_eq!(
                required.unwrap_err().0,
                r#"unsatisfiable schema: member properties["x"] accepts no value"#
            );
        }
    }
    let closed =
        compile(&json!({"type":"object","properties":{"x":true},"additionalProperties":false}));
    assert!(accepts(&closed, r#"{"x":false}"#) && !accepts(&closed, r#"{"y":1}"#));
    let nested = json!({"type":"array","items":false,"minItems":1});
    assert_eq!(
        bad(json!({"anyOf":[false, nested, false]})),
        "unsatisfiable schema: member items accepts no value"
    );
    assert!(bad(json!({"anyOf":[false,{"$ref":"#/$defs/missing"}]})).contains("$ref"));
}

#[test]
fn boolean_items_bound_arrays_and_stop_at_gaps() {
    for live in [false, true] {
        let g = compile(&json!({"type":"array","items":live}));
        assert!(accepts(&g, "[]"));
        assert_eq!(accepts(&g, "[1]"), live);
        let mut tuple =
            json!({"type":"array","prefixItems":[{"const":1},live,{"const":3}],"maxItems":4});
        let omitted = compile(&tuple);
        tuple["items"] = json!(false);
        let capped = compile(&tuple);
        assert_eq!(capped.rules.len(), omitted.rules.len());
        for (a, b) in capped.rules.iter().zip(&omitted.rules) {
            assert_eq!((&a.name, &a.alts), (&b.name, &b.alts));
        }
        assert!(accepts(&capped, "[1]"));
        assert_eq!(accepts(&capped, "[1,2,3]"), live);
        assert!(!accepts(&capped, "[1,2,3,4]"));
        tuple["minItems"] = json!(2);
        if live {
            assert!(accepts(&compile(&tuple), "[1,2]"));
        } else {
            assert_eq!(
                compile_json_schema(&tuple).unwrap_err().0,
                "unsatisfiable schema: member prefixItems[1] accepts no value"
            );
        }
    }
}

#[test]
fn boolean_branches_drop_but_false_references_still_fail() {
    for key in ["anyOf", "oneOf"] {
        let g = compile(&json!({key:[false, {"type":"integer"}]}));
        assert!(accepts(&g, "1") && !accepts(&g, r#""a""#));
        assert_empty(&json!({key:[false,false]}));
        assert!(accepts(&compile(&json!({key:[false,true]})), r#""a""#));
        for live in [false, true] {
            let schema =
                json!({"$defs":{"x":live},key:[{"$ref":"#/$defs/x","type":"string"},{"const":4}]});
            assert_eq!(compile_json_schema(&schema).is_ok(), live, "{schema}");
        }
    }
    for live in [false, true] {
        let defs = json!({"x":live, "alias":{"$ref":"#/$defs/x"}});
        let field = json!({"$ref":"#/$defs/alias"});
        for schema in [
            json!({"$defs":defs,"anyOf":[field,{"const":4}]}),
            json!({"$defs":defs,"type":"object","properties":{"x":field}}),
        ] {
            assert_eq!(compile_json_schema(&schema).is_ok(), live, "{schema}");
        }
    }
}

#[test]
fn impossible_roots_fail_compilation() {
    for schema in [
        impossible(),
        json!({"type": "string", "enum": []}),
        json!({"type": "string", "enum": ["x"], "const": "y"}),
        json!({"anyOf": [impossible(), impossible()]}),
    ] {
        assert_empty(&schema);
    }
    let empty_string = compile(&json!({"const": ""}));
    assert!(accepts(&empty_string, r#""""#));
    assert!(!accepts(&empty_string, ""));
    assert!(!accepts(&empty_string, "null"));
}

#[test]
fn required_impossible_values_fail_compilation() {
    assert_empty(&json!({
        "type": "object", "properties": {"a": impossible()}, "required": ["a"]
    }));
    for min_items in [1, 2] {
        assert_empty(&json!({"type": "array", "items": impossible(), "minItems": min_items}));
    }
    assert_empty(
        &json!({"type": "array", "minItems": 2, "prefixItems": [{"const": true}, impossible()]}),
    );
}

#[test]
fn optional_impossible_property_preserves_omission() {
    for additional in [false, true] {
        let grammar = compile(&json!({
            "type": "object", "properties": {"a": impossible(), "b": {"const": true}},
            "additionalProperties": additional
        }));
        for input in ["{}", "{ }", r#"{"b":true}"#] {
            assert!(accepts(&grammar, input), "{input}");
        }
        for input in [
            r#"{"a":}"#,
            r#"{"a":null}"#,
            r#"{"a":""}"#,
            r#"{"a":,"b":true}"#,
        ] {
            assert!(!accepts(&grammar, input), "{input}");
        }
    }
}

#[test]
fn impossible_items_preserve_only_empty_arrays() {
    for max_items in [None, Some(0), Some(1), Some(3)] {
        let mut schema = json!({"type": "array", "items": impossible(), "minItems": 0});
        if let Some(max_items) = max_items {
            schema["maxItems"] = json!(max_items);
        }
        let grammar = compile(&schema);
        for input in ["[]", "[ ]"] {
            assert!(accepts(&grammar, input), "{input}");
        }
        for input in ["[,]", "[ , ]", "[null]", r#"[""]"#] {
            assert!(!accepts(&grammar, input), "{input}");
        }
    }
}

#[test]
fn tuple_continuations_respect_both_bounds_and_position() {
    let forms = [
        "[]",
        "[1]",
        "[1,2]",
        "[1,2,3]",
        "[1,2,3,4]",
        "[1,2,3,4,4]",
        "[1,2,3,4,4,4]",
    ];
    for min in 0..=5 {
        for max in [Some(3), Some(4), Some(5), None] {
            let mut schema = json!({
                "type":"array", "minItems":min,
                "prefixItems":[{"const":1},{"const":2},{"const":3}], "items":{"const":4}
            });
            if let Some(bound) = max {
                schema["maxItems"] = json!(bound);
                if bound < min {
                    assert!(compile_json_schema(&schema).is_err(), "{schema}");
                    continue;
                }
            }
            let grammar = compile(&schema);
            for (len, input) in forms.iter().enumerate() {
                let valid = len >= min && max.is_none_or(|bound| len <= bound);
                assert_eq!(accepts(&grammar, input), valid, "{schema}: {input}");
            }
            for input in [
                "[,1]",
                "[1,]",
                "[1,,2]",
                "[1,3]",
                "[2]",
                "[1,2,4]",
                "[1,2,3,]",
                "[1,2,3,3]",
                "[1,2,3,4,3]",
                "[1,2,3,4,]",
                "[1,2,3,,4]",
                "[1,2,34,4]",
            ] {
                assert!(!accepts(&grammar, input), "{schema}: {input}");
            }
        }
    }
}

#[test]
fn required_tuple_tail_uses_the_items_schema() {
    let mut schema = json!({"type":"array","prefixItems":[{"const":1}],"minItems":2});
    assert!(compile_json_schema(&schema).is_err());
    for invalid in [json!(false), Value::Null, json!({"$ref":"#/$defs/missing"})] {
        schema["items"] = invalid;
        assert!(compile_json_schema(&schema).is_err(), "{schema}");
    }
    schema["items"] = impossible();
    assert_empty(&schema);
    schema["items"] = json!({"type":"integer","const":"x"});
    let error = compile_json_schema(&schema).unwrap_err();
    assert!(error.0.contains("member items accepts no value"), "{error}");
    schema["items"] = json!({"const":2});
    let grammar = compile(&schema);
    for valid in ["[1,2]", "[1,2,2]", "[ 1 \t,\r2 \n, 2 ]"] {
        assert!(accepts(&grammar, valid), "{valid}");
    }
    for invalid in ["[1]", "[1,1]", "[1,2,1]", "[1 2]", "[1,2,]"] {
        assert!(!accepts(&grammar, invalid), "{invalid}");
    }
    schema["items"] = json!(true);
    assert!(accepts(&compile(&schema), "[1,null]"));
    schema["minItems"] = json!(4097);
    assert!(
        compile_json_schema(&schema)
            .unwrap_err()
            .0
            .contains("limit")
    );
}

#[test]
fn impossible_position_ends_a_tuple_without_skipping_to_a_later_item() {
    for dead in [
        impossible(),
        json!({"$ref":"#/$defs/Dead"}),
        json!({"type":"integer","const":"x"}),
    ] {
        let mut schema = json!({
            "$defs":{"Dead":impossible()}, "type":"array",
            "prefixItems":[{"const":1}, dead, {"const":3}], "items":{"const":4}
        });
        let grammar = compile(&schema);
        for input in ["[]", "[ 1 ]"] {
            assert!(accepts(&grammar, input), "{schema}: {input}");
        }
        for input in ["[1,]", "[1,3]", "[1,4]", "[1,2,3]"] {
            assert!(!accepts(&grammar, input), "{schema}: {input}");
        }
        schema["minItems"] = json!(1);
        let grammar = compile(&schema);
        assert!(accepts(&grammar, "[1]"));
        assert!(!accepts(&grammar, "[]"));
        schema["minItems"] = json!(2);
        assert_empty(&schema);
    }
}

#[test]
fn tuple_continuations_start_at_zero_and_nest_independently() {
    let empty = compile(&json!({
        "type":"array", "prefixItems":[{"type":"integer","const":"x"},{"const":1}], "items":{"const":2}
    }));
    assert!(accepts(&empty, "[]"));
    for input in ["[1]", "[2]", "[,1]", "[1,2]"] {
        assert!(!accepts(&empty, input));
    }
    let nested = compile(&json!({
        "type":"array", "prefixItems":[
            {"type":"array", "prefixItems":[{"const":1}]},
            {"type":"array", "prefixItems":[{"const":2}]}
        ]
    }));
    for input in ["[]", "[[]]", "[[1]]", "[[], [2]]", "[[1], []]"] {
        assert!(accepts(&nested, input), "{input}");
    }
    for input in ["[[2]]", "[[1], [1]]", "[[],]", "[[1], 2]"] {
        assert!(!accepts(&nested, input), "{input}");
    }
}

#[test]
fn impossible_tuple_tail_preserves_shorter_tuples() {
    for tail in [impossible(), json!(false)] {
        let grammar = compile(&json!({
            "type": "array", "prefixItems": [{"const": true}],
            "items": tail, "maxItems": 3
        }));
        assert!(accepts(&grammar, "[ ]"));
        assert!(accepts(&grammar, "[true]"));
        for input in ["[true,]", "[true, ,]", "[true,null]"] {
            assert!(!accepts(&grammar, input), "{input}");
        }
    }
}

#[test]
fn alternatives_drop_impossible_containers_and_keep_live_values() {
    for keyword in ["anyOf", "oneOf"] {
        let mut schema = json!({});
        schema[keyword] = json!([
            {"type": "object", "properties": {"a": impossible()}, "required": ["a"]},
            {"type": "array", "items": impossible(), "minItems": 2},
            {"const": true}
        ]);
        let grammar = compile(&schema);
        assert!(accepts(&grammar, "true"));
        for input in [r#"{"a":}"#, "[,]", "[]", "false", ""] {
            assert!(!accepts(&grammar, input), "{keyword}: {input}");
        }
    }
    let overlap = json!({"oneOf": [impossible(), {"const": true}, {"const": true}]});
    assert!(
        compile_json_schema(&overlap)
            .unwrap_err()
            .0
            .contains("oneOf")
    );
}

#[test]
fn impossible_refs_and_aliases_preserve_context() {
    for reference in ["#/$defs/Empty", "#/$defs/Alias"] {
        let defs = json!({"Empty": impossible(), "Alias": {"$ref": "#/$defs/Empty"}});
        let field = json!({"$ref": reference});
        assert_empty(&json!({"$defs": defs, "$ref": reference}));
        assert_empty(&json!({
            "$defs": defs, "type": "object", "properties": {"a": field}, "required": ["a"]
        }));
        let optional = compile(&json!({
            "$defs": defs, "type": "object", "properties": {"a": field}
        }));
        assert!(accepts(&optional, "{}"));
        assert!(!accepts(&optional, r#"{"a":}"#));
        let array = compile(&json!({"$defs": defs, "type": "array", "items": field}));
        assert!(accepts(&array, "[]"));
        assert!(!accepts(&array, "[,]"));
    }
}

#[test]
fn shared_empty_definition_keeps_only_optional_branch() {
    let grammar = compile(&json!({
        "$defs": {"Empty": impossible()},
        "anyOf": [
            {"type": "object", "properties": {"optional": {"$ref": "#/$defs/Empty"}}},
            {"type": "object", "properties": {"required": {"$ref": "#/$defs/Empty"}},
             "required": ["required"]}
        ]
    }));
    assert!(accepts(&grammar, "{}"));
    assert!(!accepts(&grammar, r#"{"optional":}"#));
    assert!(!accepts(&grammar, r#"{"required":}"#));
}

#[test]
fn productive_object_and_array_recursion_survives() {
    let object = compile(&json!({
        "$defs": {"Node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}},
        "$ref": "#/$defs/Node"
    }));
    for input in ["{}", r#"{"next":{}}"#, r#"{"next":{"next":{}}}"#] {
        assert!(accepts(&object, input), "{input}");
    }
    assert!(!accepts(&object, r#"{"next":}"#));
    let array = compile(&json!({
        "$defs": {"Node": {"type": "array", "items": {"$ref": "#/$defs/Node"}}},
        "$ref": "#/$defs/Node"
    }));
    for input in ["[]", "[[]]", "[[],[[]]]"] {
        assert!(accepts(&array, input), "{input}");
    }
    assert!(!accepts(&array, "[,]"));
}

#[test]
fn productive_recursive_alternative_survives() {
    let grammar = compile(&json!({
        "$defs": {"Node": {"anyOf": [
            {"const": null},
            {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}, "required": ["next"]}
        ]}},
        "$ref": "#/$defs/Node"
    }));
    for input in ["null", r#"{"next":null}"#, r#"{"next":{"next":null}}"#] {
        assert!(accepts(&grammar, input), "{input}");
    }
    for input in ["{}", r#"{"next":}"#] {
        assert!(!accepts(&grammar, input), "{input}");
    }
}

#[test]
fn unproductive_recursive_roots_fail_compilation() {
    for defs in [
        json!({"Node": {"$ref": "#/$defs/Node"}}),
        json!({"Node": {"$ref": "#/$defs/Other"}, "Other": {"$ref": "#/$defs/Node"}}),
        json!({"Node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}, "required": ["next"]}}),
        json!({"Node": {"type": "array", "items": {"$ref": "#/$defs/Node"}, "minItems": 1}}),
    ] {
        assert_empty(&json!({"$defs": defs, "$ref": "#/$defs/Node"}));
    }
}

#[test]
fn repeated_reference_occurrences_remain_productive() {
    let grammar = compile(&json!({
        "$defs": {"Word": {"enum": ["x"]}}, "type": "array",
        "prefixItems": [{"$ref": "#/$defs/Word"}, {"$ref": "#/$defs/Word"}]
    }));
    assert!(accepts(&grammar, "[]"));
    assert!(accepts(&grammar, r#"["x"]"#));
    assert!(accepts(&grammar, r#"["x","x"]"#));
    assert!(accepts(&grammar, r#"[ "x" , "x" ]"#));
    assert!(!accepts(&grammar, r#"["x",]"#));
    assert!(!accepts(&grammar, r#"["x","y"]"#));
}
