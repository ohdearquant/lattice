# Changelog

All notable changes to this crate will be documented in this file. All lattice crates share one
workspace version; the workspace release notes are in
[`docs/releases/`](https://github.com/ohdearquant/lattice/tree/main/docs/releases).

## [Unreleased]

### Removed

- **Breaking:** removed `lattice_weights::q3_weights`, including its block and tensor types, file readers, writers, converters and reference kernels. No checkpoint loader selected this format.
