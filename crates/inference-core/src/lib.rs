//! Shared base types for Lattice inference crates.
//!
//! This crate holds [`InferenceError`], the error type returned across the
//! inference, tokenizer, and model-loading boundaries.

mod error;
mod events;
#[doc(hidden)]
pub mod fx;
#[doc(hidden)]
pub mod pool;
mod routing;
#[doc(hidden)]
pub mod slots;
mod time;
mod turns;

pub use error::InferenceError;
pub use routing::routing_sigmoid;
#[doc(hidden)]
pub use time::rfc3339_utc;
#[cfg(feature = "tracing")]
#[doc(hidden)]
pub use tracing;
#[doc(hidden)]
pub use turns::Turns;

/// Encode bytes as lowercase, two-digit hex for model and cache identities.
#[doc(hidden)]
pub fn hex_lower(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        text.push(char::from(DIGITS[usize::from(b >> 4)]));
        text.push(char::from(DIGITS[usize::from(b & 15)]));
    }
    text
}

#[cfg(test)]
#[test]
fn every_byte_preserves_both_hex_digits() {
    for x in 0..=u8::MAX {
        assert_eq!(hex_lower(&[x]), format!("{x:02x}"));
    }
    assert_eq!(hex_lower(&[0, 1, 16, 171, 255]), "000110abff");
    assert_eq!(hex_lower(&[]), "");
}
