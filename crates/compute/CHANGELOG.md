# Changelog

All notable changes to this crate will be documented in this file. All lattice crates share one
workspace version; the workspace release notes are in
[`docs/releases/`](https://github.com/ohdearquant/lattice/tree/main/docs/releases).

## [Unreleased]

### Fixed

- A NaN in the input of a product over `Q8_0` or ternary weights gives NaN in every output. Before, the NaN counted as zero and the product returned ordinary numbers. Finite inputs keep their results.

### Removed

- **Breaking:** the paged key/value cache in `kv_cache` (`PagedKVCache`, `PagedKVCacheConfig`, `PagePool`, `PageTable`, `CacheType`, `EvictionPolicy`, `PrefixPageCache`, `PrefixPageCacheConfig`, `PrefixKey`, `PrefixEntry` and `SharedPageRef`). Only the batch scheduler used it. `FlatKVCache`, `AdapterId` and the reuse of a conversation's cache between turns stay. A program that used the paged cache stays on 0.25 or takes `FlatKVCache`.
- **Breaking:** the module `batch`. The continuous batching engine (`BatchWorker`, `FifoScheduler`, `Sequence`, `SequenceManager` and their settings) was never used by a server or a model of lattice. A program that used it stays on 0.25 or runs the steps of its sequences itself. The hidden helper `__internal::paged_cache_try_floats_per_page` goes with it.
