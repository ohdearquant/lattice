//! Stands in for `declared_split` in a build without the `declared-patterns` feature.

use lattice_inference_core::InferenceError;

/// A declared `Split` pattern. This build cannot run one, so no value exists.
#[derive(Debug)]
pub(super) enum DeclaredSplit {}

impl DeclaredSplit {
    pub(super) fn compile(pattern: &str) -> Result<Self, InferenceError> {
        Err(crate::common::needs_declared_patterns("BPE Split", pattern))
    }

    pub(super) fn pattern(&self) -> &str {
        match *self {}
    }

    pub(super) fn split(&self, _text: &str) -> Vec<String> {
        match *self {}
    }
}
