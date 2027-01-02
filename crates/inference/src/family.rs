//! Decoder families from `lattice-arch` (ADR-103 Amendment 21 item 3).
//!
//! With the `qwen35` feature the registry offers the Qwen3.5 CPU decoder.
//! Use `lattice-embed` for text embedding services.

pub use lattice_arch::decoder::{DecoderModel, SessionRequest, TextDecoder, TextStream};
pub use lattice_arch::family::{
    Backend, DecoderLoader, FamilyDescriptor, LoadRequest, Registry, RegistryError, ResolveKey,
};

#[cfg(all(test, feature = "qwen35"))]
use crate::error::InferenceError;

#[cfg(feature = "qwen35")]
#[doc(inline)]
pub use lattice_model_qwen35::family::{QWEN35, Qwen35CpuDecoder};

/// The decoder descriptors enabled in this build.
///
/// # Errors
///
/// Propagates the conflicts checked by [`Registry::new`].
pub fn registry() -> Result<Registry, RegistryError> {
    Registry::new(&[
        #[cfg(feature = "qwen35")]
        &QWEN35,
    ])
}

#[cfg(test)]
mod tests;
