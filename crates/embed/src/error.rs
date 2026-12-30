//! Errors returned by embedding, model configuration, and prepared SIMD-dispatch operations.
//!
//! See `docs/service.md` for error boundaries and caller recovery guidance.

use std::fmt;

/// **Stable**: external consumers may depend on this; breaking changes require a SemVer bump.
///
/// Errors that can occur during embedding operations.
#[derive(Debug)]
#[non_exhaustive]
pub enum EmbedError {
    /// Model not loaded (needs initialization).
    ModelNotLoaded(String),

    /// Wrong model loaded (concurrent model switch in progress).
    ///
    /// This can happen when multiple tasks request different models concurrently.
    /// The caller should retry with backoff.
    WrongModelLoaded {
        /// Model that was expected.
        expected: String,
        /// Model that was actually loaded.
        actual: String,
    },

    /// Model initialization failed.
    ModelInitialization(String),

    /// Embedding inference failed.
    InferenceFailed(String),

    /// Blocking task failed (panic or cancellation).
    ///
    /// The model cache may be lost; next call will reinitialize.
    TaskFailed(String),

    /// Invalid input provided.
    InvalidInput(String),

    /// Input text exceeds maximum allowed length.
    TextTooLong {
        /// Actual length in UTF-8 bytes.
        length: usize,
        /// Maximum allowed length in UTF-8 bytes.
        max: usize,
    },

    /// Dimension mismatch between expected and actual.
    DimensionMismatch {
        /// Expected dimension.
        expected: usize,
        /// Actual dimension.
        actual: usize,
    },

    /// Model not supported by this service.
    UnsupportedModel(String),

    /// Operation not implemented by this service.
    ///
    /// Returned by the default bodies of trait methods that an implementation has not
    /// overridden. The message names the service and the operation.
    Unsupported(String),

    /// Internal logic error (count mismatch, unexpected state).
    Internal(String),

    /// A prepared SIMD operation received data at a different quantization tier.
    /// See [`docs/design.md`](../docs/design.md#prepared-dispatch-errors) for recovery and failure semantics.
    TierMismatch {
        /// Name of the operation where the mismatch was detected.
        op: &'static str,
        /// Tier the operation required.
        expected: crate::simd::QuantizationTier,
        /// Tier actually supplied.
        actual: crate::simd::QuantizationTier,
    },
}

impl std::error::Error for EmbedError {}

impl fmt::Display for EmbedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ModelNotLoaded(name) => write!(f, "model not loaded: {name}"),
            Self::WrongModelLoaded { expected, actual } => {
                write!(f, "wrong model loaded: expected {expected}, got {actual}")
            }
            Self::ModelInitialization(msg) => write!(f, "model initialization failed: {msg}"),
            Self::InferenceFailed(msg) => write!(f, "embedding inference failed: {msg}"),
            Self::TaskFailed(msg) => write!(f, "task execution failed: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::TextTooLong { length, max } => write!(
                f,
                "text too long: {length} bytes exceeds maximum {max} bytes"
            ),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::UnsupportedModel(name) => write!(f, "model not supported: {name}"),
            Self::Unsupported(msg) => write!(f, "operation not supported: {msg}"),
            Self::Internal(msg) => write!(f, "internal error: {msg}"),
            Self::TierMismatch {
                op,
                expected,
                actual,
            } => write!(
                f,
                "tier mismatch in {op}: expected {expected:?}, got {actual:?}"
            ),
        }
    }
}

impl From<crate::simd::SimdError> for EmbedError {
    fn from(err: crate::simd::SimdError) -> Self {
        match err {
            crate::simd::SimdError::TierMismatch {
                op,
                expected,
                actual,
            } => Self::TierMismatch {
                op,
                expected,
                actual,
            },
            crate::simd::SimdError::DimensionMismatch {
                expected, actual, ..
            } => Self::DimensionMismatch { expected, actual },
            crate::simd::SimdError::Internal(msg) => Self::Internal(msg),
            other @ crate::simd::SimdError::PackedLengthMismatch { .. } => {
                Self::InvalidInput(other.to_string())
            }
            other => Self::Internal(other.to_string()),
        }
    }
}

/// **Stable**: result type alias for embedding operations.
pub type Result<T> = std::result::Result<T, EmbedError>;

#[cfg(test)]
mod tests {
    use super::EmbedError as E;
    use crate::simd::{QuantizationTier as Tier, SimdError as S};
    use std::error::Error;

    fn check(error: &impl Error, message: &str) {
        assert_eq!(error.to_string(), message);
        assert!(error.source().is_none());
    }

    #[test]
    fn simd_error_converts_to_the_matching_embed_variant() {
        let op = "probe";
        let (expected, actual) = (Tier::Int8, Tier::Int4);
        let tier = S::TierMismatch {
            op,
            expected,
            actual,
        };
        let message = "tier mismatch in probe: expected Int8, got Int4";
        check(&tier, message);
        let err = E::from(tier);
        check(&err, message);
        assert!(matches!(
            err,
            E::TierMismatch {
                op: "probe",
                expected: Tier::Int8,
                actual: Tier::Int4
            }
        ));

        let (expected, actual) = (384, 768);
        let dim = S::DimensionMismatch {
            op,
            expected,
            actual,
        };
        check(&dim, "dimension mismatch in probe: expected 384, got 768");
        let err = E::from(dim);
        check(&err, "dimension mismatch: expected 384, got 768");
        assert!(matches!(
            err,
            E::DimensionMismatch {
                expected: 384,
                actual: 768
            }
        ));

        let internal = S::Internal("count".into());
        check(&internal, "internal error: count");
        let err = E::from(internal);
        check(&err, "internal error: count");
        assert!(matches!(err, E::Internal(ref msg) if msg == "count"));
    }

    #[test]
    fn packed_length_converts_to_invalid_input() {
        let packed = S::PackedLengthMismatch {
            op: "probe",
            dims: 64,
            required_bytes: 8,
            actual_bytes: 4,
        };
        let message = "packed length mismatch in probe: 64 dimensions need 8 bytes, got 4";
        check(&packed, message);
        let err = E::from(packed);
        check(&err, &format!("invalid input: {message}"));
        assert!(matches!(err, E::InvalidInput(ref msg) if msg == message));
    }

    #[test]
    fn test_error_variants() {
        check(&E::ModelNotLoaded("test".into()), "model not loaded: test");
        let expected = "small".into();
        let actual = "large".into();
        check(
            &E::WrongModelLoaded { expected, actual },
            "wrong model loaded: expected small, got large",
        );
        check(
            &E::ModelInitialization("failed".into()),
            "model initialization failed: failed",
        );
        check(
            &E::InferenceFailed("oom".into()),
            "embedding inference failed: oom",
        );
        check(
            &E::TaskFailed("panic".into()),
            "task execution failed: panic",
        );
        check(&E::InvalidInput("empty".into()), "invalid input: empty");
        check(
            &E::TextTooLong {
                length: 50000,
                max: 32768,
            },
            "text too long: 50000 bytes exceeds maximum 32768 bytes",
        );
        check(
            &E::UnsupportedModel("gpt4".into()),
            "model not supported: gpt4",
        );
        check(
            &E::Unsupported("probe does not implement count_tokens".into()),
            "operation not supported: probe does not implement count_tokens",
        );
    }
}
