//! Normalization shared by the embedding models and their space descriptors.

/// Normalization applied to the pooled vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Normalization {
    /// The vector is returned as pooled.
    None,
    /// The model's original L2 normalization.
    L2,
    /// L2 normalization with an ordered binary64 sum and binary64 division.
    L2OrderedF64V1,
}

impl Normalization {
    /// The normalization policy in a stored embedding space descriptor.
    /// Prefix models select their output width before normalizing.
    pub const fn policy_name(self, after_prefix_dimension: bool) -> &'static str {
        match (self, after_prefix_dimension) {
            (Self::None, _) => "none",
            (Self::L2, false) => "l2",
            (Self::L2, true) => "l2-after-prefix-dimension",
            (Self::L2OrderedF64V1, false) => "l2-ordered-f64-v1",
            (Self::L2OrderedF64V1, true) => "l2-ordered-f64-v1-after-prefix-dimension",
        }
    }
}
