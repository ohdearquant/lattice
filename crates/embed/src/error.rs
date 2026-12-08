//! Errors returned by embedding, model configuration, and prepared SIMD-dispatch operations.
//!
//! See `docs/service.md` for error boundaries and caller recovery guidance.

use thiserror::Error;

/// **Stable**: external consumers may depend on this; breaking changes require a SemVer bump.
///
/// Errors that can occur during embedding operations.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum EmbedError {
    /// Model not loaded (needs initialization).
    #[error("model not loaded: {0}")]
    ModelNotLoaded(String),

    /// Wrong model loaded (concurrent model switch in progress).
    ///
    /// This can happen when multiple tasks request different models concurrently.
    /// The caller should retry with backoff.
    #[error("wrong model loaded: expected {expected}, got {actual}")]
    WrongModelLoaded {
        /// Model that was expected.
        expected: String,
        /// Model that was actually loaded.
        actual: String,
    },

    /// Model initialization failed.
    #[error("model initialization failed: {0}")]
    ModelInitialization(String),

    /// Embedding inference failed.
    #[error("embedding inference failed: {0}")]
    InferenceFailed(String),

    /// Blocking task failed (panic or cancellation).
    ///
    /// The model cache may be lost; next call will reinitialize.
    #[error("task execution failed: {0}")]
    TaskFailed(String),

    /// Invalid input provided.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Input text exceeds maximum allowed length.
    #[error("text too long: {length} bytes exceeds maximum {max} bytes")]
    TextTooLong {
        /// Actual length in UTF-8 bytes.
        length: usize,
        /// Maximum allowed length in UTF-8 bytes.
        max: usize,
    },

    /// Dimension mismatch between expected and actual.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected dimension.
        expected: usize,
        /// Actual dimension.
        actual: usize,
    },

    /// Model not supported by this service.
    #[error("model not supported: {0}")]
    UnsupportedModel(String),

    /// Operation not implemented by this service.
    ///
    /// Returned by the default bodies of trait methods that an implementation has not
    /// overridden. The message names the service and the operation.
    #[error("operation not supported: {0}")]
    Unsupported(String),

    /// Internal logic error (count mismatch, unexpected state).
    #[error("internal error: {0}")]
    Internal(String),

    /// A prepared SIMD operation received data at a different quantization tier.
    /// See [`docs/design.md`](../docs/design.md#prepared-dispatch-errors) for recovery and failure semantics.
    #[error("tier mismatch in {op}: expected {expected:?}, got {actual:?}")]
    TierMismatch {
        /// Name of the operation where the mismatch was detected.
        op: &'static str,
        /// Tier the operation required.
        expected: crate::simd::QuantizationTier,
        /// Tier actually supplied.
        actual: crate::simd::QuantizationTier,
    },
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
    use super::*;

    #[test]
    fn simd_error_converts_to_the_matching_embed_variant() {
        use crate::simd::{QuantizationTier, SimdError};

        let err: EmbedError = SimdError::TierMismatch {
            op: "probe",
            expected: QuantizationTier::Int8,
            actual: QuantizationTier::Int4,
        }
        .into();
        assert!(matches!(
            err,
            EmbedError::TierMismatch {
                op: "probe",
                expected: QuantizationTier::Int8,
                actual: QuantizationTier::Int4,
            }
        ));

        let err: EmbedError = SimdError::DimensionMismatch {
            op: "probe",
            expected: 384,
            actual: 768,
        }
        .into();
        assert!(matches!(
            err,
            EmbedError::DimensionMismatch {
                expected: 384,
                actual: 768,
            }
        ));

        let err: EmbedError = SimdError::Internal("count".into()).into();
        assert!(matches!(err, EmbedError::Internal(ref msg) if msg == "count"));

        let err: EmbedError = SimdError::PackedLengthMismatch {
            op: "probe",
            dims: 64,
            required_bytes: 8,
            actual_bytes: 4,
        }
        .into();
        assert!(matches!(
            err,
            EmbedError::InvalidInput(ref msg)
                if msg == "packed length mismatch in probe: 64 dimensions need 8 bytes, got 4"
        ));
    }

    #[test]
    fn test_error_display() {
        let err = EmbedError::DimensionMismatch {
            expected: 384,
            actual: 768,
        };
        assert_eq!(err.to_string(), "dimension mismatch: expected 384, got 768");
    }

    #[test]
    fn test_error_variants() {
        let err = EmbedError::ModelNotLoaded("test".into());
        assert_eq!(err.to_string(), "model not loaded: test");

        let err = EmbedError::WrongModelLoaded {
            expected: "small".into(),
            actual: "large".into(),
        };
        assert!(err.to_string().contains("expected small"));

        let err = EmbedError::ModelInitialization("failed".into());
        assert!(err.to_string().contains("initialization"));

        let err = EmbedError::InferenceFailed("oom".into());
        assert!(err.to_string().contains("inference"));

        let err = EmbedError::TaskFailed("panic".into());
        assert!(err.to_string().contains("task"));

        let err = EmbedError::InvalidInput("empty".into());
        assert!(err.to_string().contains("invalid input"));

        let err = EmbedError::UnsupportedModel("gpt4".into());
        assert!(err.to_string().contains("not supported"));

        let err = EmbedError::Unsupported("probe does not implement count_tokens".into());
        assert_eq!(
            err.to_string(),
            "operation not supported: probe does not implement count_tokens"
        );

        let err = EmbedError::Internal("bug".into());
        assert!(err.to_string().contains("internal"));

        let err = EmbedError::TextTooLong {
            length: 50000,
            max: 32768,
        };
        assert!(err.to_string().contains("50000"));
        assert!(err.to_string().contains("32768"));
    }
}
