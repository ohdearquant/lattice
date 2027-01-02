# Changelog

All notable changes to this crate will be documented in this file. All lattice crates share one
workspace version; the workspace release notes are in
[`docs/releases/`](https://github.com/ohdearquant/lattice/tree/main/docs/releases).

## [Unreleased]

### Removed

- **Breaking:** the module `batch`. The continuous batching engine (`BatchWorker`, `FifoScheduler`, `Sequence`, `SequenceManager` and their settings) was never used by a server or a model of lattice. A program that used it stays on 0.25 or runs the steps of its sequences itself. The hidden helper `__internal::paged_cache_try_floats_per_page` goes with it.
