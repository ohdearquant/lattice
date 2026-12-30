//! Errors returned by prepared quantized-tier operations.

use crate::QuantizationTier;
use std::fmt;

/// **Unstable**: error returned by a prepared quantized-tier operation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SimdError {
    /// Internal logic error (count mismatch, unexpected state).
    Internal(String),

    /// A prepared SIMD operation received data at a different quantization tier.
    /// See [`docs/simd.md`](../docs/simd.md#prepared-queries-and-tier-matching) for recovery and failure semantics.
    TierMismatch {
        /// Name of the operation where the mismatch was detected.
        op: &'static str,
        /// Tier the operation required.
        expected: QuantizationTier,
        /// Tier actually supplied.
        actual: QuantizationTier,
    },

    /// A prepared SIMD operation received a query and stored data of the same tier with
    /// different dimension counts.
    DimensionMismatch {
        /// Name of the operation where the mismatch was detected.
        op: &'static str,
        /// Dimension count of the stored data.
        expected: usize,
        /// Dimension count of the prepared query.
        actual: usize,
    },

    /// A prepared SIMD operation received a packed vector whose buffer is shorter than its
    /// dimension count requires.
    PackedLengthMismatch {
        /// Name of the operation where the mismatch was detected.
        op: &'static str,
        /// Declared dimension count of the vector.
        dims: usize,
        /// Bytes the packed format needs for `dims` dimensions.
        required_bytes: usize,
        /// Bytes actually present in the buffer.
        actual_bytes: usize,
    },
}

impl std::error::Error for SimdError {}

impl fmt::Display for SimdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Internal(message) => write!(f, "internal error: {message}"),
            Self::TierMismatch {
                op,
                expected,
                actual,
            } => write!(
                f,
                "tier mismatch in {op}: expected {expected:?}, got {actual:?}"
            ),
            Self::DimensionMismatch {
                op,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {op}: expected {expected}, got {actual}"
            ),
            Self::PackedLengthMismatch {
                op,
                dims,
                required_bytes,
                actual_bytes,
            } => write!(
                f,
                "packed length mismatch in {op}: {dims} dimensions need {required_bytes} bytes, got {actual_bytes}"
            ),
        }
    }
}

/// **Unstable**: result type alias for prepared quantized-tier operations.
pub type Result<T> = std::result::Result<T, SimdError>;
