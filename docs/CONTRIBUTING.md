# Contributing

## Requirements

- Rust 1.93 or later. CI uses the toolchain pinned in the workflow files.
- No system Python, ONNX Runtime, or external ML library required.

## Building

```sh
git clone https://github.com/ohdearquant/lattice
cd lattice
cargo build
```

## Running Tests

```sh
cargo test --workspace
```

Tests that require downloaded model weights are marked `#[ignore]`:

```sh
# Run including model-dependent tests (downloads weights on first run)
cargo test --workspace -- --include-ignored
```

## Running CI Locally

The full CI check sequence:

```sh
# Format
cargo fmt --all --check

# Lint (all lints must pass — correctness is set to deny)
cargo clippy --workspace --all-features -- -D warnings

# Tests
cargo test --workspace

# Doc tests
cargo test --doc --workspace
```

Or if a `Makefile` is present:

```sh
make ci
```

### Documentation checks

`make lint-docs` checks the format of tracked Markdown with Deno, and runs the capability-fixture,
path and source-marker checks. It also runs `scripts/check-docs-current.py`, which fails when a model,
crate, command or route in the code is missing from the documentation. The source-marker check needs ripgrep (`rg`) and fails without it.
Without Deno the command runs the other checks and names the skipped ones in its last line. Set
`LATTICE_REQUIRE_DENO=1` to fail instead of skipping, as CI does. `./scripts/lint-docs.sh --format`
rewrites the Markdown and always needs Deno.

## Code Style

**Formatting**: `cargo fmt`. No exceptions. The CI check is `--check` mode.

**Lints**: `cargo clippy -D warnings`. The workspace `Cargo.toml` denies the entire
`correctness` lint group. `type_complexity`, `too_many_arguments`, and `large_enum_variant`
are warnings. Fix or add a targeted `#[allow]` with a comment explaining why.

**`unsafe` blocks**: Every unsafe block must have a comment immediately above it stating
the safety invariant being upheld. PRs that add unsafe without a justifying comment will
not be merged. See `docs/safety.md` for the full policy.

**BLAS-style function signatures**: `lattice-inference` kernel functions sometimes have
more than 7 arguments because grouping them into structs would require heap allocation in
hot paths. `#![allow(clippy::too_many_arguments)]` is set crate-wide for this reason.
Avoid adding many-argument functions outside the kernel layer.

**No stubs.** Do not merge placeholder implementations. If a function's body is not
ready, do not open the PR.

## Pre-commit Hook

To run the format and lint checks before every commit:

```sh
# .git/hooks/pre-commit
#!/bin/sh
cargo fmt --all --check && cargo clippy --workspace -- -D warnings
```

## PR Process

1. Fork and create a branch from `main`.
2. Keep PRs focused — one logical change per PR.
3. Run `cargo test --workspace` and `cargo fmt --all --check` locally before pushing.
4. PRs touching any `unsafe` block require a second reviewer (label: `unsafe-review`).
5. Update the README and `docs/` in the same PR if the change affects a public API, a supported
   model, a command, an HTTP route or a benchmark.
6. Squash fixup commits before requesting review.

### Refresh crate READMEs before merging an integration branch

After the last code change to `integration/<theme>`, check the [README refresh](../.github/workflows/crate-readme.yml).
Squash its documentation PR from `bot/readme-refresh-integration/<theme>` into that same integration branch before
opening the final PR to `main`. Keep the whole theme path, including nested slashes. For example, the bot for
`integration/embedding-0.24` uses `bot/readme-refresh-integration/embedding-0.24`. The main bot already owns the
ref `bot/readme-refresh`, so Git cannot put another ref underneath it.

The job that holds the write token checks out nothing from the branch and runs only the steps written in the workflow file. That file is read from the pushed commit, so a change to it on an integration branch is reviewed like a change to it on `main`.

Check the base commit and the `perf-baselines` commit in the PR. If there is no App token, open the comparison
from the run summary. If the READMEs are current there is nothing to squash. For an older integration branch,
merge the updated `main` into it first. A push uses the workflow on the pushed branch. Run it manually on that
branch if the latest change missed the path filters.

### Studio checks on integration branches

[Integration CI](../.github/workflows/integration-ci.yml) runs when a PR targeting `integration/**` opens, updates its head
or reopens. This includes drafts. Linux compares the merge commit with its first parent. Any change under `apps/macos/`
selects the Swift release build and test suite on a Mac.

On that same Mac, the [control script](../scripts/swift-line-removal-controls.sh) uses the fresh release suite
to check every named test across all added, modified or type-changed `apps/macos/Tests/arms/*.tsv` files before the
first edit. Each edit must build and fail the named assertion. The script restores the source and checks its
checksum after each edit. The summary requires the selected checks to report success. Locally, pass a single TSV
to the script to build and run a filtered baseline before its edits.

## Adding a New SIMD Kernel

SIMD kernels live in:

- `crates/simd/src/` — distance ops (cosine, dot product, euclidean, normalize, binary, quantized)
- `crates/compute/src/forward/cpu/` — matmul, activation, norm, softmax, tiled variants
- `crates/inference/src/forward/neon.rs` — NEON-specific paths
- `crates/inference/src/forward/metal.rs` — Metal GPU dispatch

Steps:

1. Write the scalar fallback first and test it.
2. Add the SIMD path behind a runtime feature check (check `src/tier.rs` in `simd`
   or the `cfg(target_arch)` patterns in `inference/forward/`).
3. Add a unit test asserting the SIMD and scalar paths produce values within `1e-4` of each
   other on the same input.
4. Add a Criterion benchmark.
5. Document the `unsafe` block with its safety invariant.

## Adding a New Embedding Model

See [Adding a New Model](models.md#adding-a-new-model) for every kind of model. For an embedding
model:

1. Add its configuration and forward pass in a crate under `crates/models/`
2. Pin the Hugging Face ID, revision and checksums in `crates/model-io/src/download.rs`
3. Add the `EmbeddingModel` variant in `crates/embed/src/model.rs`
4. Implement all match arms (`dimensions`, `max_input_tokens`, `query_instruction`, `model_id`)
5. Wire the new variant into `NativeEmbeddingService` in `crates/embed/src/service/native.rs`
6. Add `FromStr` patterns and a `Display` arm
7. Add dimension and round-trip tests

## Workspace Structure

The crates and what each one holds are listed in [architecture.md](architecture.md#crates). Outside
`crates/`, `apps/macos/` is Lattice Studio, `docs/adr/` holds the decision records, `scripts/` the
checks and benchmark drivers, and `tests/` the Python tests of those scripts.

## License

MIT OR Apache-2.0. All contributions must be submitted under the same dual license.
