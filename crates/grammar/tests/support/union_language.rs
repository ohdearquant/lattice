use crate::support::full_accept;
use lattice_grammar::json_schema::compile_json_schema;
use serde_json::Value;

pub fn assert_language(schema: Value, accepted: &[&str], rejected: &[&str]) {
    let grammar = compile_json_schema(&schema)
        .unwrap_or_else(|error| panic!("union must compile: {error}; schema={schema}"));
    for value in ["true", "false"] {
        assert!(
            full_accept(&grammar, value.as_bytes()),
            "boolean peer lost {value:?}; schema={schema}"
        );
    }
    for &value in accepted {
        assert!(
            full_accept(&grammar, value.as_bytes()),
            "missing complete value {value:?}; schema={schema}"
        );
    }
    for &value in rejected {
        assert!(
            !full_accept(&grammar, value.as_bytes()),
            "unexpected complete value {value:?}; schema={schema}"
        );
    }
}
