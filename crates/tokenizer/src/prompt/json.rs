//! JSON text as Python's `json.dumps(value, ensure_ascii=False)` writes it.
//!
//! Conversation formats quote tool schemas and tool arguments in that spelling, so the same value
//! has to give the same bytes here: a space after each comma and colon, members in the
//! order they were given, integers of any length unchanged and Python's spelling of a float.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt;

use lattice_inference_core::InferenceError;
use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};
use serde_json::value::RawValue;

/// Nesting past this depth is refused.
const MAX_DEPTH: usize = 128;

/// The members of a JSON object in the order their names first appear. A name that appears again
/// replaces the value and keeps the place, as in a Python `dict`.
pub struct Members<'a>(pub Vec<(String, &'a RawValue)>);

impl<'de> Deserialize<'de> for Members<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct InOrder;

        impl<'de> Visitor<'de> for InOrder {
            type Value = Members<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut members: Vec<(String, &'de RawValue)> = Vec::new();
                let mut places: HashMap<String, usize> = HashMap::new();
                while let Some((name, value)) = map.next_entry::<String, &'de RawValue>()? {
                    match places.entry(name.clone()) {
                        Entry::Occupied(place) => members[*place.get()].1 = value,
                        Entry::Vacant(place) => {
                            place.insert(members.len());
                            members.push((name, value));
                        }
                    }
                }
                Ok(Members(members))
            }
        }

        deserializer.deserialize_map(InOrder)
    }
}

/// `text` read as `T`.
///
/// # Errors
///
/// Returns [`InferenceError::InvalidInput`] when `text` is not JSON of that shape.
pub fn parse<'a, T: Deserialize<'a>>(text: &'a str) -> Result<T, InferenceError> {
    serde_json::from_str(text).map_err(|error| invalid(&error.to_string()))
}

/// The JSON value `text` in Python's spelling.
///
/// # Errors
///
/// Returns [`InferenceError::InvalidInput`] when `text` is not JSON or is nested too deeply.
pub fn dumps(text: &str) -> Result<String, InferenceError> {
    let mut out = String::with_capacity(text.len());
    write_value(parse::<&RawValue>(text)?.get(), 0, &mut out)?;
    Ok(out)
}

fn write_value(text: &str, depth: usize, out: &mut String) -> Result<(), InferenceError> {
    if depth > MAX_DEPTH {
        return Err(invalid(&format!(
            "the value is nested deeper than {MAX_DEPTH} levels"
        )));
    }
    match text.as_bytes().first() {
        Some(b'{') => {
            out.push('{');
            for (index, (name, value)) in parse::<Members<'_>>(text)?.0.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_string(name, out)?;
                out.push_str(": ");
                write_value(value.get(), depth + 1, out)?;
            }
            out.push('}');
        }
        Some(b'[') => {
            out.push('[');
            for (index, value) in parse::<Vec<&RawValue>>(text)?.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_value(value.get(), depth + 1, out)?;
            }
            out.push(']');
        }
        Some(b'"') => write_string(&parse::<String>(text)?, out)?,
        Some(b'-' | b'0'..=b'9') => write_number(text, out)?,
        // `true`, `false` or `null`.
        _ => out.push_str(text),
    }
    Ok(())
}

fn write_string(value: &str, out: &mut String) -> Result<(), InferenceError> {
    out.push_str(&serde_json::to_string(value).map_err(|error| invalid(&error.to_string()))?);
    Ok(())
}

fn write_number(text: &str, out: &mut String) -> Result<(), InferenceError> {
    if !text.contains(['.', 'e', 'E']) {
        out.push_str(if text == "-0" { "0" } else { text });
        return Ok(());
    }
    let value: f64 = text
        .parse()
        .map_err(|_| invalid(&format!("{text} is not a number")))?;
    if value.is_infinite() {
        out.push_str(if value > 0.0 { "Infinity" } else { "-Infinity" });
        return Ok(());
    }
    // `Debug` and Python change to an exponent at the same magnitudes and both write the fewest
    // digits that read back as the same value. Python signs the exponent and pads it to two digits.
    let shortest = format!("{value:?}");
    match shortest.split_once('e') {
        None => out.push_str(&shortest),
        Some((digits, exponent)) => {
            let (sign, exponent) = match exponent.strip_prefix('-') {
                Some(exponent) => ('-', exponent),
                None => ('+', exponent),
            };
            out.push_str(&format!("{digits}e{sign}{exponent:0>2}"));
        }
    }
    Ok(())
}

fn invalid(reason: &str) -> InferenceError {
    InferenceError::InvalidInput(format!("tool JSON: {reason}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_spelled_as_python_spells_them() {
        for (text, expected) in [
            ("0", "0"),
            ("-0", "0"),
            ("-0.0", "-0.0"),
            ("1.0", "1.0"),
            ("1E5", "100000.0"),
            ("0.0001", "0.0001"),
            ("0.00001", "1e-05"),
            ("1.50e-7", "1.5e-07"),
            ("123456789012345.6", "123456789012345.6"),
            ("9999999999999998.0", "9999999999999998.0"),
            ("1e16", "1e+16"),
            ("-2.5e+300", "-2.5e+300"),
            ("5e-324", "5e-324"),
            ("0.1", "0.1"),
            ("1e999", "Infinity"),
            ("-1e999", "-Infinity"),
            (
                "123456789012345678901234567890",
                "123456789012345678901234567890",
            ),
        ] {
            assert_eq!(dumps(text).unwrap(), expected, "{text}");
        }
    }

    #[test]
    fn deep_nesting_is_an_error_and_not_a_stack_overflow() {
        let nested = |depth: usize| "[".repeat(depth) + &"]".repeat(depth);
        // The outermost value is at level 0.
        let deepest = nested(MAX_DEPTH + 1);
        assert_eq!(dumps(&deepest).unwrap(), deepest);
        assert!(dumps(&nested(MAX_DEPTH + 2)).is_err());
        let error = dumps(&nested(200_000)).unwrap_err().to_string();
        assert!(error.contains("nested deeper than 128"), "{error}");
    }
}
