#!/bin/sh
# General-purpose local CI pipeline: fmt check, clippy, doc lint, full
# workspace test run, tokenizer parity gate, embedding parity vs HF, and a
# release build. Not the checkpoint-gated job -- opts the Gemma-4 e2e forward
# test into an explicit skip when its multi-GB checkpoint isn't present.
# Usage: scripts/ci.sh
set -e

: "${LATTICE_REQUIRE_FIXTURES:=1}"
export LATTICE_REQUIRE_FIXTURES

echo "=== Format Check ==="
cargo fmt --all -- --check

# `cargo fmt --all` covers workspace members only, so a tracked .rs outside every
# member is formatted by nothing. This names that set and rustfmt-checks it.
echo "=== Rust Format Coverage ==="
./scripts/lint-rust-fmt-coverage.sh --selftest
./scripts/lint-rust-fmt-coverage.sh

echo "=== Clippy ==="
cargo clippy --workspace -- -D warnings

echo "=== Doc Lint ==="
./scripts/lint-docs.sh

echo "=== Tests ==="
# gemma4_e2e_forward_test.rs fails closed by default on a missing checkpoint
# (deliberately -- see the test file's module docs): this general-purpose
# workspace test run is not the checkpoint-gated job, so it opts into the
# explicit, loudly-logged skip rather than failing every runner that lacks
# the multi-GB gemma-4-e2b-it checkpoint.
LATTICE_GEMMA4_GATE_SKIP=1 cargo test --workspace
# Example targets are compiled by the workspace run but their unit tests are
# not executed there, so the tests in the encoder examples run here.
cargo test -p lattice-model-bert --examples
# Other workspace members turn on the tokenizer's `declared-patterns` feature, so the workspace run
# never lints or tests the crate as an embedding-only build has it.
cargo clippy -p lattice-tokenizer --all-targets -- -D warnings
cargo clippy -p lattice-embed -- -D warnings
cargo test -p lattice-tokenizer
./scripts/check-embed-minimal.sh
if [ "$(uname -sm)" = "Linux x86_64" ]; then
    ./scripts/check-encoder-fma.sh
fi
# The workspace run counts the allocations of the default kernels. The `gemm` kernels exist only
# behind these features and only outside macOS.
if [ "$(uname -s)" = Linux ]; then
    cargo test --locked -p lattice-inference --features x86-gemm,aarch64-gemm --test x86_gemm_allocations -- --nocapture
fi

echo "=== Tokenizer Parity Gate ==="
tmp_tokenizer_log="$(mktemp)"
tmp_cmd_log="$(mktemp)"
trap 'rm -f "$tmp_tokenizer_log" "$tmp_cmd_log"' EXIT

if ! cargo test -p lattice-inference --test audit_tokenizer_parity -- --nocapture >"$tmp_cmd_log" 2>&1; then
    cat "$tmp_cmd_log"
    exit 1
fi
cat "$tmp_cmd_log"
cat "$tmp_cmd_log" >> "$tmp_tokenizer_log"

if ! cargo test -p lattice-embed --test tokenizer_parity_e2e -- --nocapture >"$tmp_cmd_log" 2>&1; then
    cat "$tmp_cmd_log"
    exit 1
fi
cat "$tmp_cmd_log"
cat "$tmp_cmd_log" >> "$tmp_tokenizer_log"

if grep -E 'SKIP|LATTICE_.*SKIPPED' "$tmp_tokenizer_log"; then
    echo "Tokenizer parity gate: unexpected skip detected — tokenizer tests must all run" >&2
    exit 1
fi

echo "=== Embedding Parity vs HF (weights optional) ==="
cargo test -p lattice-embed --test embed_parity_vs_hf -- --nocapture

echo "=== Build (release) ==="
cargo build --workspace --release

echo "=== CI Passed ==="
