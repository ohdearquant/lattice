# Changelog

All notable changes to this crate will be documented in this file. All lattice crates share one
workspace version; the workspace release notes are in
[`docs/releases/`](https://github.com/ohdearquant/lattice/tree/main/docs/releases).

## [Unreleased]

### Changed

- **Behavior change:** a seed gives another text than before. The seed of a request is mixed with one step of SplitMix64 before the first random draw. Before, every seed from 1 to 1,023 started with the most likely word at any temperature, and the seeds a little above with one of the likeliest. The same seed still gives the same text each time, and requests that choose greedily are not affected (#4221).

### Fixed

- With `LATTICE_COMPACT_TOPK` set, a list of scores with a NaN or an infinite maximum no longer moves the random state. The text that follows is the one the path over all scores gives for the same seed (#4216).

### Removed

- **Breaking:** removed the Q3 weight buffers, mapping code and Metal kernels `gemv_q3_decode` and `gemm_q3_tiled`. The engine initialized these kernels without using them for inference.
