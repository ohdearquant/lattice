# Changelog

All notable changes to this crate will be documented in this file. All lattice crates share one
workspace version; the workspace release notes are in
[`docs/releases/`](https://github.com/ohdearquant/lattice/tree/main/docs/releases).

## [Unreleased]

### Removed

- **Breaking:** removed the Q3 weight buffers, mapping code and Metal kernels `gemv_q3_decode` and `gemm_q3_tiled`. The engine initialized these kernels without using them for inference.
