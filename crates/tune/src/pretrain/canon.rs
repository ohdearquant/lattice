//! Canonical compact JSON for the pre-training ledgers and manifests.
//!
//! A value has one byte form: UTF-8 with no whitespace, object keys unique and sorted
//! by their UTF-8 bytes, integers as unsigned decimals, strings escaping only the
//! quote, the backslash and U+0000 to U+001F (the controls as lowercase `\u00xx`),
//! and one final LF. [`Canon::parse`] accepts only bytes that render back to
//! themselves, so a duplicate key, another key order, other spacing, another escape
//! or a number that is not an unsigned integer is refused rather than normalized.

use std::collections::BTreeMap;

use serde_json::Value;

/// A JSON value in the subset the canonical form writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Canon {
    /// A string.
    Str(String),
    /// An unsigned integer.
    Int(u64),
    /// A list.
    List(Vec<Canon>),
    /// An object; the map keeps the keys in byte order.
    Object(BTreeMap<String, Canon>),
}

/// Why bytes are not a canonical value of the expected shape.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CanonError {
    /// The bytes do not parse as JSON followed by one LF.
    #[error("not JSON followed by one LF")]
    NotJson,
    /// The bytes parse but are not the value's one byte form.
    #[error("not in canonical form: {0}")]
    NotCanonical(&'static str),
    /// The value does not have the expected shape.
    #[error("unexpected shape: {0}")]
    Shape(&'static str),
}

impl Canon {
    /// A string value.
    pub fn str(value: impl Into<String>) -> Self {
        Self::Str(value.into())
    }

    /// A list of strings.
    pub fn strs(values: &[String]) -> Self {
        Self::List(values.iter().cloned().map(Self::Str).collect())
    }

    /// Bytes as lowercase hex digits.
    pub fn hex(bytes: &[u8]) -> Self {
        Self::Str(hex(bytes))
    }

    /// An object of the given fields.
    pub fn object<const N: usize>(fields: [(&str, Canon); N]) -> Self {
        Self::Object(
            fields
                .into_iter()
                .map(|(key, value)| (key.to_owned(), value))
                .collect(),
        )
    }

    /// The canonical bytes, final LF included.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = String::new();
        self.render(&mut out);
        out.push('\n');
        out.into_bytes()
    }

    /// Parse bytes that must be a value's canonical form.
    pub fn parse(bytes: &[u8]) -> Result<Self, CanonError> {
        let body = bytes.strip_suffix(b"\n").ok_or(CanonError::NotJson)?;
        let value: Value = serde_json::from_slice(body).map_err(|_| CanonError::NotJson)?;
        let canon = Self::from_value(value)?;
        if canon.to_bytes() != bytes {
            return Err(CanonError::NotCanonical(
                "the bytes are not the value's one form",
            ));
        }
        Ok(canon)
    }

    fn from_value(value: Value) -> Result<Self, CanonError> {
        Ok(match value {
            Value::Null | Value::Bool(_) => {
                return Err(CanonError::NotCanonical("a null or a boolean"));
            }
            Value::Number(number) => Self::Int(number.as_u64().ok_or(CanonError::NotCanonical(
                "a number that is not an unsigned integer",
            ))?),
            Value::String(text) => Self::Str(text),
            Value::Array(items) => Self::List(
                items
                    .into_iter()
                    .map(Self::from_value)
                    .collect::<Result<_, _>>()?,
            ),
            Value::Object(map) => Self::Object(
                map.into_iter()
                    .map(|(key, value)| Ok((key, Self::from_value(value)?)))
                    .collect::<Result<_, CanonError>>()?,
            ),
        })
    }

    fn render(&self, out: &mut String) {
        match self {
            Self::Str(text) => push_string(out, text),
            Self::Int(value) => out.push_str(&value.to_string()),
            Self::List(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    item.render(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (index, (key, value)) in map.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    push_string(out, key);
                    out.push(':');
                    value.render(out);
                }
                out.push('}');
            }
        }
    }

    /// The object's fields, which must be exactly `keys`.
    pub fn fields(&self, keys: &[&str]) -> Result<Fields<'_>, CanonError> {
        let Self::Object(map) = self else {
            return Err(CanonError::Shape("not an object"));
        };
        if map.len() != keys.len() || !keys.iter().all(|key| map.contains_key(*key)) {
            return Err(CanonError::Shape(
                "an object does not hold exactly its keys",
            ));
        }
        Ok(Fields { map })
    }

    /// The string.
    pub fn as_str(&self) -> Result<&str, CanonError> {
        match self {
            Self::Str(text) => Ok(text),
            _ => Err(CanonError::Shape("not a string")),
        }
    }

    /// The integer.
    pub fn as_int(&self) -> Result<u64, CanonError> {
        match self {
            Self::Int(value) => Ok(*value),
            _ => Err(CanonError::Shape("not an integer")),
        }
    }

    /// The list.
    pub fn as_list(&self) -> Result<&[Canon], CanonError> {
        match self {
            Self::List(items) => Ok(items),
            _ => Err(CanonError::Shape("not a list")),
        }
    }
}

/// The fields of one object whose key set has been checked.
#[derive(Debug, Clone, Copy)]
pub struct Fields<'a> {
    map: &'a BTreeMap<String, Canon>,
}

impl<'a> Fields<'a> {
    /// The value of `key`.
    pub fn get(&self, key: &str) -> Result<&'a Canon, CanonError> {
        self.map.get(key).ok_or(CanonError::Shape("a missing key"))
    }

    /// The string at `key`.
    pub fn str(&self, key: &str) -> Result<&'a str, CanonError> {
        self.get(key)?.as_str()
    }

    /// The integer at `key`.
    pub fn int(&self, key: &str) -> Result<u64, CanonError> {
        self.get(key)?.as_int()
    }

    /// The list at `key`.
    pub fn list(&self, key: &str) -> Result<&'a [Canon], CanonError> {
        self.get(key)?.as_list()
    }

    /// The list of strings at `key`.
    pub fn strs(&self, key: &str) -> Result<Vec<String>, CanonError> {
        self.list(key)?
            .iter()
            .map(|item| item.as_str().map(str::to_owned))
            .collect()
    }

    /// The 32 bytes written as 64 lowercase hex digits at `key`.
    pub fn digest(&self, key: &str) -> Result<[u8; 32], CanonError> {
        unhex32(self.str(key)?).ok_or(CanonError::Shape("not 64 lowercase hex digits"))
    }
}

/// Lowercase hex digits of `bytes`.
pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0xf)]));
    }
    out
}

/// Exactly 64 lowercase hex digits as 32 bytes.
pub fn unhex32(text: &str) -> Option<[u8; 32]> {
    unhex(text)
}

/// Exactly `2N` lowercase hex digits.
pub(super) fn unhex<const N: usize>(text: &str) -> Option<[u8; N]> {
    let digit = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    };
    let raw = text.as_bytes();
    if raw.len() != 2 * N {
        return None;
    }
    let mut out = [0u8; N];
    for (slot, pair) in out.iter_mut().zip(raw.chunks_exact(2)) {
        *slot = (digit(pair[0])? << 4) | digit(pair[1])?;
    }
    Some(out)
}

pub(super) fn push_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            ch if u32::from(ch) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(ch))),
            ch => out.push(ch),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_has_one_byte_form() {
        let value = Canon::object([
            ("b", Canon::Int(18_446_744_073_709_551_615)),
            ("a", Canon::str("q\"\\\u{1}\u{1f}\u{7f}\u{e9}\n")),
            (
                "c",
                Canon::List(vec![Canon::Int(0), Canon::strs(&["x".to_owned()])]),
            ),
        ]);
        let bytes = value.to_bytes();
        assert_eq!(
            String::from_utf8(bytes.clone()).expect("utf8"),
            "{\"a\":\"q\\\"\\\\\\u0001\\u001f\u{7f}\u{e9}\\u000a\",\"b\":18446744073709551615,\"c\":[0,[\"x\"]]}\n"
        );
        assert_eq!(Canon::parse(&bytes), Ok(value));
    }

    #[test]
    fn bytes_outside_the_one_form_are_refused() {
        let good = "{\"a\":\"x\",\"b\":[1,2]}\n";
        assert!(Canon::parse(good.as_bytes()).is_ok());
        let bad = [
            "{\"b\":[1,2],\"a\":\"x\"}\n",
            "{\"a\":\"x\",\"a\":\"x\",\"b\":[1,2]}\n",
            "{\"a\": \"x\",\"b\":[1,2]}\n",
            "{\"a\":\"x\",\"b\":[1,2]}",
            "{\"a\":\"x\",\"b\":[1,2]}\n\n",
            "{\"a\":\"\\u0078\",\"b\":[1,2]}\n",
            "{\"a\":\"x\\u001F\",\"b\":[1,2]}\n",
            "{\"a\":\"x\\/\",\"b\":[1,2]}\n",
            "{\"a\":\"x\",\"b\":[1,2.0]}\n",
            "{\"a\":\"x\",\"b\":[1,-2]}\n",
            "{\"a\":\"x\",\"b\":[1,1e2]}\n",
            "{\"a\":\"x\",\"b\":[1,18446744073709551616]}\n",
            "{\"a\":\"x\",\"b\":[1,true]}\n",
            "{\"a\":\"x\",\"b\":[1,null]}\n",
            "{\"a\":\"x\",\"b\":[1,02]}\n",
        ];
        for text in bad {
            assert!(Canon::parse(text.as_bytes()).is_err(), "{text:?}");
        }
    }

    #[test]
    fn fields_must_be_exactly_the_keys() {
        let value = Canon::object([("a", Canon::Int(1)), ("b", Canon::Int(2))]);
        assert!(value.fields(&["a", "b"]).is_ok());
        assert!(value.fields(&["a"]).is_err());
        assert!(value.fields(&["a", "b", "c"]).is_err());
        assert!(value.fields(&["a", "c"]).is_err());
        let fields = value.fields(&["a", "b"]).expect("fields");
        assert_eq!(fields.int("a"), Ok(1));
        assert!(fields.str("a").is_err());
        assert_eq!(unhex32(&hex(&[0xab; 32])), Some([0xab; 32]));
        assert_eq!(unhex32(&hex(&[0xab; 32]).to_uppercase()), None);
        assert_eq!(unhex32(&hex(&[0xab; 31])), None);
        assert_eq!(unhex32(&format!("{}g", "0".repeat(63))), None);
    }
}
