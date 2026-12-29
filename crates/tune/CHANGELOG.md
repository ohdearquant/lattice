# Changelog

All notable changes to this crate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). All lattice crates share one
workspace version; the workspace release notes are in
[`docs/releases/`](https://github.com/ohdearquant/lattice/tree/main/docs/releases).

## [Unreleased]

### Changed

- **Breaking:** the crate no longer depends on `chrono` or `parking_lot`. Its timestamps are
  `std::time::SystemTime` where they were `chrono::DateTime<Utc>`: `ExampleMetadata::timestamp`
  and `labeled_at` and the builder methods of the same names, `RegisteredModel::registered_at`
  and `updated_at`, `RollbackRecord::timestamp`, the `started_at`, `completed_at` and
  `cancelled_at` fields of `ShadowState`, and `Checkpoint::created_at`. With the `serde` feature
  they serialize as the same RFC 3339 UTC text ending in `Z`, and reading accepts any offset, so
  records written before read back unchanged. The SQLite store keeps whole microseconds since
  the Unix epoch. Rust callers that pass or read these fields as chrono values convert at the
  boundary: `SystemTime::from(datetime)` going in and `DateTime::<Utc>::from(system_time)`
  coming out.
- **Breaking:** `AdamState::step` with `decoupled = false` applies `weight_decay` as L2
  regularization: the gradient becomes `g + weight_decay * param` before the moments are
  updated. It used to ignore `weight_decay` in that mode. A caller that passed a non-zero
  `weight_decay` without `decoupled` and expected plain Adam passes `0.0`.
- **Breaking:** the full driver's training state is version 3 and binds the base checkpoint's
  weight contents, a SHA-256 of every shard it loads, besides the shard names and lengths.
  Resuming against a checkpoint whose weights differ, such as a fine-tune with the same shard
  layout, is refused. A version 2 state is refused with a message to start a new run, since it
  carries no content digest to check. The shards are read once when a run starts or resumes.

### Fixed

- `train_micro_lora` trains a layer window that holds GDN layers and no GQA layer when GDN
  training is on, where it refused the window before; only a window with neither refuses.
- The full driver refuses `--gradcheck` with `--probe 0`, which compared no entry and
  reported a pass.

## [0.13.0] - 2026-10-18

### Changed

- **Breaking:** `LRSchedule` is `#[non_exhaustive]`. A `match` on it outside the crate needs a
  wildcard arm; building a schedule from its variants is unchanged.

## [0.12.1] - 2026-10-14

Documentation and package metadata only; no code changes.

### Documentation

- crates.io keywords and categories; docs.rs builds the documentation with every feature enabled (#1936).
- README install snippets pin `0.12` (#1936).

## [0.12.0] - 2026-10-13

### Fixed

- `train_grad_full --gradcheck` refuses `--load` and `--save`, which it used to accept and ignore (#1894).

## 0.1.0 to 0.11.1

These releases are described in the workspace release notes, `docs/releases/v<version>.md`.
The entries below were recorded in this file under the Unreleased heading until 2026-08-11
and shipped in releases up to and including 0.10.0.

### Changed

- **Breaking (#1366):** `LoraConfig` gained a required public field, `dtype: String`,
  the tensor dtype label the adapter's in-memory `f32` buffers were converted from
  (e.g. `"f32"`, `"f16"`, `"bf16"`), matching the shared
  `lattice_fann::lora::LoraDescriptor::dtype` this crate now round-trips through.
  Since `lattice-tune` has not published a `0.9.0` release (the latest published
  version is `0.8.0`), this is a permitted break under `0.x` semver rather than a
  violation, but any `struct LoraConfig { .. }` literal written against `0.8.0`
  will not compile against `0.9.0` without adding the new field — there is no
  `Default` impl and the struct is not `#[non_exhaustive]`. Add
  `dtype: "f32".into()` (or the actual source dtype label) to each literal to
  migrate. Code built from a [`lattice_fann::lora::LoraDescriptor`] via
  `LoraConfig::from_descriptor` is unaffected.
