//! Adapter identity for prefix reuse across turns.

/// Adapter ID for LoRA-aware prefix namespacing.
///
/// `AdapterId(0)` is the base model with no adapter. Non-zero values are the
/// adapter content hashes supplied by the adapter-loading path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AdapterId(pub u64);

impl AdapterId {
    /// Base model / no adapter namespace.
    pub const BASE: Self = Self(0);

    /// Create an adapter namespace from a caller-supplied content hash.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }
}
