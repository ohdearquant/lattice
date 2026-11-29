//! Inference error type, display/error implementations, and I/O error conversion.
use std::fmt::{Display, Formatter};

/// **Stable**: primary error type consumed by `lattice-embed`. The enum is
/// `#[non_exhaustive]`, so downstream matches need a wildcard arm and adding a
/// variant is not SemVer-breaking; removing or renaming a variant, or changing a
/// variant's fields, is.
#[derive(Debug)]
#[non_exhaustive]
pub enum InferenceError {
    ModelNotFound(String),
    UnsupportedModel(String),
    InvalidSafetensors(String),
    MissingTensor(String),
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    Tokenizer(String),
    Download(String),
    ChecksumMismatch {
        file: String,
        expected: String,
        actual: String,
    },
    Io(std::io::Error),
    Inference(String),
    /// Caller-supplied input was invalid (empty prompt, token ID out of
    /// range, etc.) — distinct from a missing model or runtime failure.
    InvalidInput(String),
    /// Prefix cache operation failed (restore, promote, lock poisoned, or
    /// geometry mismatch).
    PrefixCache(String),
    /// Grammar-constrained decoding blocked every candidate token at some
    /// step (#611): the mask left no legal continuation. Distinct from
    /// [`InferenceError::InvalidInput`] (which also covers unrelated
    /// caller-input problems) so downstream consumers -- e.g. the serve
    /// binaries' `blocked_constraint` HTTP machine code -- can classify this
    /// specific condition by type instead of pattern-matching the message
    /// text.
    GrammarConstraintBlocked(String),
    /// A LoRA adapter with an input-side module was loaded onto a QuaRot-rotated base
    /// without that base's pre-fusion RMSNorm weights (ADR-045 Amendment 1). The
    /// rotation alone would drop the `(1 + γ)` scale the converter folded into the
    /// base weights, so the load is refused.
    QuarotPrefusionNormsMissing {
        layer: usize,
        module: String,
    },
}

impl Display for InferenceError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ModelNotFound(msg) => write!(f, "Model not found: {msg}"),
            Self::UnsupportedModel(msg) => write!(f, "Unsupported model: {msg}"),
            Self::InvalidSafetensors(msg) => write!(f, "Invalid safetensors file: {msg}"),
            Self::MissingTensor(name) => write!(f, "Missing tensor: {name}"),
            Self::ShapeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "Shape mismatch for tensor {name}: expected {expected:?}, got {actual:?}"
            ),
            Self::Tokenizer(msg) => write!(f, "Tokenizer error: {msg}"),
            Self::Download(msg) => write!(f, "Download failed: {msg}"),
            Self::ChecksumMismatch {
                file,
                expected,
                actual,
            } => write!(
                f,
                "Checksum mismatch for {file}: expected {expected}, got {actual}"
            ),
            Self::Io(err) => write!(f, "IO error: {err}"),
            Self::Inference(msg) => write!(f, "Inference error: {msg}"),
            Self::InvalidInput(msg) => write!(f, "Invalid input: {msg}"),
            Self::PrefixCache(msg) => write!(f, "Prefix cache error: {msg}"),
            Self::GrammarConstraintBlocked(msg) => {
                write!(f, "Grammar constraint blocked: {msg}")
            }
            Self::QuarotPrefusionNormsMissing { layer, module } => write!(
                f,
                "QuaRot base has no pre-fusion norm weights for LoRA module '{module}' on \
                 layer {layer}: reconvert the base with a converter that records \
                 prefusion_norms in quantize_index.json, or load the adapter with the \
                 unconverted checkpoint's norm weights through the explicit pre-fusion entry \
                 point"
            ),
        }
    }
}

impl std::error::Error for InferenceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for InferenceError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_input_display() {
        let e = InferenceError::InvalidInput("Empty prompt".into());
        assert_eq!(e.to_string(), "Invalid input: Empty prompt");
    }

    #[test]
    fn quarot_prefusion_norms_missing_display_names_module_and_both_remedies() {
        let e = InferenceError::QuarotPrefusionNormsMissing {
            layer: 3,
            module: "q_proj".into(),
        };
        let text = e.to_string();
        assert!(
            text.contains("'q_proj'") && text.contains("layer 3"),
            "{text}"
        );
        assert!(text.contains("reconvert"), "{text}");
        assert!(text.contains("explicit pre-fusion entry point"), "{text}");
    }
}
