//! KV cache for autoregressive transformer decoding.
//!
//! `FlatKVCache` stores contiguous per-layer keys and values. `AdapterId` separates
//! adapter namespaces and `cross_turn` plans reuse across turns.

pub mod cross_turn;
pub mod flat;
pub mod prefix;

pub use cross_turn::{
    CrossTurnPrefixEntry, CrossTurnPrefixMetadata, CrossTurnSlotId, KvPrefixHandle,
    PrefixRestorePlan, PrefixReuseMode, checkpoint_survives_save, longest_common_token_prefix,
    plan_prefix_reuse_for_slot, turn_checkpoint_boundary,
};
pub use flat::{FlatKVCache, FlatKVCacheConfig};
pub use prefix::AdapterId;
