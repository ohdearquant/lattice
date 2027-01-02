# Changelog

All notable changes to this crate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). All lattice crates share one
workspace version; the workspace release notes are in
[`docs/releases/`](https://github.com/ohdearquant/lattice/tree/main/docs/releases).

## [Unreleased]

### Removed

- **Breaking:** the separate crate `lattice-transport` (Sinkhorn solvers, barycenters and drift measures between two sets of vectors) is no longer part of this workspace and gets no release after 0.25.0. It depends on no other lattice crate, so a project that uses it can stay on `lattice-transport = "0.25.0"`. The check of this crate's vectors against its frozen baselines stays and compares each vector by cosine; only the additional Sinkhorn check on BGE-small is gone (#4205).
- **Breaking:** the modules `migration` and `backfill`, with `MigrationController` and `BackfillCoordinator`. They kept counts and settings for a move of stored vectors to another model and read or wrote no store themselves, so a program that used them does that in its own store code. [The steps](docs/design.md#changing-the-model-of-a-live-index) are in the design notes (#4218, closes #4134 and #4135).
- **Breaking:** the `local` feature, a no-op that enabled nothing. A manifest that lists `features = ["local"]` for `lattice-embed` drops it (#3098).

### Added

- Text reports can name the processor that ran the batch. See `EmbeddingsWithReport::backend` and the optional `backend` field of `embed --json --token-counts`. `embed --help --json` lists the model families this binary can run.
- The README says how to turn on the GPU for EmbeddingGemma 2 and Qwen3-Embedding on a Mac (`features = ["metal-gpu"]`) and why the feature is off by default (#4217).
- With `metal-gpu`, the GPU path of EmbeddingGemma 2 also builds for iOS (`aarch64-apple-ios`). It compiles and was not run on a device yet (#4197).

### Fixed

- A vector with a NaN or an infinity is an error that names its text (`EmbedError::InferenceFailed`, in the browser an exception). `NativeEmbeddingService` used to return it as a result. The loaders already refuse weights that are not finite, so this is left for a model whose finite weights overflow during the calculation (closes #4159).
- With the `metal-gpu` feature on macOS, threads that embed with one Qwen3-Embedding model use the GPU in the order in which they came. One thread with call after call could keep the others waiting, because a thread that releases a lock can take it again before those that wait for it (#4238).
- Saved Qwen3-Embedding vectors carry the full identity of the model that made them, so vectors of another checkpoint or another configuration are no longer read back. Vectors saved by earlier versions are computed again once; the old `embed_qwen3-embedding-*.bin` files can be deleted (#4219).
- `Int4Vector::from_f32` and `Int4Params::from_vector` keep the quantization levels of finite inputs whose largest magnitude exceeds `f32::MAX / 2`. The scale used to overflow to zero there and every value quantized to the same level. `Int4Vector::to_f32` dequantizes such a vector to finite values within `[-max_abs, max_abs]`. Inputs below that bound quantize and dequantize exactly as before (#3045).
- `approximate_cosine_distance_prepared` returns `SimdError::PackedLengthMismatch` for a binary vector whose packed buffer is shorter than its dimension count needs, where it used to return a distance far above 2.0 as a result. `EmbedError` converts it to `InvalidInput` (#3038).
- The prepared INT4 operations (`approximate_cosine_distance_prepared`, `approximate_dot_product_prepared`, `approximate_int4_batch_prepared` and `approximate_int4_batch_prepared_into`) return `SimdError::PackedLengthMismatch` for an INT4 vector whose packed buffer is shorter than its dimension count needs, where they used to return a cosine distance of 1.0 or a dot product of 0.0 as a result (#3184).

### Changed

- **Breaking:** each model family has its own feature: `embeddinggemma2`, `bert`, `qwen3-embedding` and `qwen35-vision`. The default features hold `embeddinggemma2` and `bert`. A program that loads Qwen3-Embedding with the default features, or uses `lattice_embed::vision`, adds `qwen3-embedding` or `qwen35-vision`; `native` still turns all four on. Loading a model of a family that is not in the build returns an error that names the feature. `image`, `download`, `metal-gpu` and the `gemm` features no longer turn `native` on (#4204).
- A text may have 1,048,576 bytes instead of 32,768. The old limit refused English prose above about 5,930 tokens, and EmbeddingGemma 2 reads 8,192. `MAX_TEXT_BYTES` has the new value. A text within it that is longer than the model reads is cut, and `embed_with_report` says so.
- **Breaking for stored vectors:** EmbeddingGemma 2 text runs on the CPU through `lattice-encoder-embeddinggemma2`, and its vectors belong to the space `embeddinggemma2-native-text-v2`. Stored vectors of `embeddinggemma2-native-text-v1` have to be computed again. The CPU path takes the published shape of the model only and refuses any other checkpoint (#4203). The mean of the output rows is summed in `f64` and rounded once, on the CPU and on Metal. In `f32` that sum alone moved single components of a long, repetitive text by up to 9.3e-6.
- **Breaking for stored vectors:** vectors of the BERT-family models belong to `bert-native-output-v3`. Stored vectors of `bert-native-output-v2` have to be computed again.
- `EmbedError` and `SimdError` now implement the standard error traits directly. Both crates drop `thiserror` while preserving error messages and conversions.
- The crate's normal dependency graph is smaller. With `default-features = false, features = ["native"]` a macOS or Linux build has 21 external packages instead of 78, and with the default features 72 instead of 112 on macOS and 65 instead of 108 on Linux (distinct package versions in `cargo tree -e normal`).
- Rayon is behind the new `parallel` feature, which is on by default. **A build with `default-features = false` runs on the calling thread until it names `parallel`.** On macOS Accelerate still uses its own threads.
- Log events are behind the new `tracing` feature, which is on by default. **A build with `default-features = false` has no log events until it names `tracing`.** `docs/service.md` lists what only a warning says.
- `NativeEmbeddingService` loads its model on a thread of its own instead of a `tokio` blocking task, so it works under any async runtime. Callers that arrive during the load share that one thread. A load that panics still returns `EmbedError::ModelInitialization`; the text of that error is different.
- The crate no longer depends on `chrono`, `lru`, `parking_lot` or `tokio`. `ModelProvenance::loaded_at_iso` keeps its exact text, so `ModelProvenance::hash` is unchanged for the same instant. A crate that relied on this one to enable other `tokio` features must now request them itself.
- Loading a BERT-family model from a managed cache directory now checks a `config.json` already in that directory against the model's pinned digest, for every managed model, and refuses the load when it does not match. The tokenizer's sequence-length cap there comes from `config.json` alone: a `tokenizer_config.json` beside it is no longer read, and without a `config.json` the cap is 512 tokens (#3064).
- With the `metal-gpu` feature on macOS, the native embedding service runs EmbeddingGemma 2 text batches on Metal. A batch that fails on Metal is logged and runs again on the CPU as a whole, and when the Metal state does not build at load the CPU serves every batch. Batches from several threads use the GPU one at a time. When it is taken, a small batch of `NativeEmbeddingService` (at most nine texts of up to 12 tokens, or as much work in longer texts of fewer than 256) runs on the CPU, at most two at once, and further ones wait in the order in which they came. Both share one copy of the layers' weights and return the same bits, except for a text of 256 to 2,048 tokens on a GPU with matrix units (Metal 4). There a faster form runs and gives other last bits. In the texts measured, no number of a vector with 512 dimensions was further than 1.21e-6 from the one of the CPU, and the limit for text is 2e-6. Vectors with other dimensions come from the same form without that limit. `lattice embed` with one short sentence peaks at 331 MB on Metal on an Apple M6, where version 0.24 took 1,116 MB. In the default full identity mode, `embed_identified` reports for each EmbeddingGemma 2 vector whether Metal or the CPU produced it (#3163, #4203).
- On Apple targets, model downloads (the default `download` feature) run over the system TLS library, Security.framework through `native-tls`, instead of rustls and ring. They still trust only the Mozilla root certificates, not the system keychain. The release `embed` binary for Apple silicon is 1,041,344 bytes smaller stripped (6,373,552 to 5,332,208). Other targets keep rustls (#3189).
- EmbeddingGemma 2 text takes less memory, with the same bits. On an Apple M6, loaded from the published checkpoint, the peak of a process that embeds 32 texts of 12 tokens on the CPU falls from 304 to 293 MiB, and its first text of 12 tokens takes 4.5 ms instead of 7.8. On Metal, 32 texts of 100 tokens peak at 333 MiB instead of 340, and one text of 2,048 tokens at 380 instead of 384.

## [0.13.0] - 2026-10-18

No changes in this crate; the version follows the workspace.

## [0.12.1] - 2026-10-14

Documentation and package metadata only; no code changes.

### Documentation

- crates.io keywords and categories; docs.rs builds the documentation with the `x86-gemm` feature (#1936).
- README install snippets pin `0.12` (#1936).

## [0.12.0] - 2026-10-13

### Added

- `x86-gemm` feature, forwarded to `lattice-inference` (#1934).

### Changed

- Builds on `lattice-inference` 0.12.0, whose SentencePiece tokenizer takes about a third of the memory for multilingual models (#1933).

## 0.2.0 to 0.11.1

These releases are described in the workspace release notes, `docs/releases/v<version>.md`.
The entries below were recorded in this file under the Unreleased heading until 2026-08-11
and shipped in releases up to and including 0.10.0.

### Added

- `EmbeddingModel::max_instruction_bytes` returns the byte length of the model's
  longest retrieval instruction, and zero for symmetric models that take no
  prefix. A length guard that runs on already-prepared text sizes itself with
  this; a guard on caller text uses `MAX_TEXT_BYTES` unchanged.
- `EmbeddingService::embed_with_role` is the single entry point for role-aware
  embedding. It has a default body, so existing implementations of the trait
  continue to compile and behave as before without being edited.

### Changed

- The published text-length cap is now checked against the text the caller
  supplied, before the retrieval instruction is prepended. Previously a caller
  submitting text at exactly `MAX_TEXT_BYTES` could be rejected for bytes the
  service itself added. `embed_query` and `embed_passage` are now thin wrappers
  over `embed_with_role`, so all three role paths share one ordering decision.
- `CachedEmbeddingService` keys the caller's text together with the role tag
  rather than keying prepared text. This is equivalent, because the instruction
  is a function of the role and model configuration already present in the key.
- `TextTooLong` now reports the bound that actually rejected the input, so the
  reported maximum is one the caller can relate to their own input.
- The in-memory embedding cache key and `ModelProvenance::hash` are now derived
  with SHA-256 rather than BLAKE3, and the `blake3` dependency is dropped from
  the workspace. Both values keep their existing shape: a 32-byte cache key and
  a 64-character lowercase hex string.
  **This is a breaking change for `ModelProvenance::hash`.** `ModelProvenance`
  is documented as stable and is `Serialize`/`Deserialize`, and its `hash` is
  computed from its own persisted `model_id`, `loaded_at_iso`, and `model`
  fields via a published formula, so a consumer holding a serialized record
  can recompute the digest independently and compare it against `hash`.
  Recomputing with SHA-256 verifies records produced from this release
  onward. A record produced by an earlier release carries a BLAKE3 digest,
  which SHA-256 recomputation does not reproduce, and the serialized struct
  carries no explicit algorithm or version field.
  A consumer that keeps both formulas is not blocked by that: because all
  three inputs are themselves persisted fields, it can recompute both
  digests over the documented input and compare each against `hash`. For an
  intact record the matching formula is the one that produced it, so the
  record is classified without any external release metadata. If neither
  matches, the record was altered or came from some formula other than
  these two, which is a verification failure rather than a classification.
  A consumer that supports SHA-256 alone cannot verify older records, and
  has to track which release produced each record out of band, re-derive
  the affected records, or stop verifying the older ones.
  The embedding cache key is not affected by that compatibility concern.
  Its construction is published (see "Key construction" in
  `crates/embed/docs/model.md`, repeated in `crates/embed/docs/design.md`),
  but the cache itself lives in memory for the life of the process, and its
  key scheme is explicitly documented as unstable and not to be persisted
  across sessions or process versions. A changed key therefore invalidates
  no cache-owned data and breaks no supported cross-version contract.
  Nothing stops an external caller from storing the public 32-byte key
  itself, but such a key is outside the documented contract and a stored
  one may simply miss after an upgrade.

#### Compatibility note for external implementors

The default `embed_with_role` reaches the backend by calling `embed`, and the
text it passes there is the prepared text, longer than the caller's by up to
`EmbeddingModel::max_instruction_bytes`. An external implementation that
enforces the exact `MAX_TEXT_BYTES` cap inside its own `embed` will therefore
still reject caller text at the cap.

This behavior is not new. `embed_query` and `embed_passage` have always applied
the instruction and then called `embed`, so such an implementation received
lengthened text in prior releases too, and nothing about that path changes here.
What changes is that the situation is now nameable and fixable: size the guard
with `max_instruction_bytes`, or override `embed_with_role` to reach the backend
directly. Both implementations in this crate override it.

Keeping `embed` the sole abstract method is a deliberate backward-compatibility
choice. Making `embed_with_role` abstract would deliver the cap unconditionally
but would break every existing implementor at compile time.

### Deprecated

### Removed

### Fixed

### Security

## [0.1.0] - 2024-12-16

Initial release.

- Initial implementation of embedding generation
- SIMD-accelerated vector operations
- Local embedding support via fastembed (BGE-small default)
- LRU caching for embedding results with blake3 hashing
- Async embedding generation with Tokio runtime
- Benchmarks for SIMD operations and embedding performance
