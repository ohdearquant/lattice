//! KV cache for autoregressive transformer decoding.
//!
//! `FlatKVCache` stores contiguous per-layer keys and values. `AdapterId` separates
//! adapter namespaces and `cross_turn` plans reuse across turns.
//!
//! **Compatibility path.** This module keeps the pre-split `lattice-inference` paths compiling; the
//! code it names lives in the crates that own it. These low-level paths are not a stable API and
//! will be removed at 1.0.

pub(crate) mod cross_turn;
pub(crate) mod flat;
pub(crate) mod prefix;

pub use cross_turn::{
    CrossTurnPrefixEntry, CrossTurnPrefixMetadata, CrossTurnSlotId, KvPrefixHandle,
    PrefixRestorePlan, PrefixReuseMode, checkpoint_survives_save, longest_common_token_prefix,
    plan_prefix_reuse_for_slot,
};
pub use flat::{FlatKVCache, FlatKVCacheConfig};
pub use prefix::AdapterId;
