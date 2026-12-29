#!/bin/sh
set -eu

echo "=== Pretraining ==="
cargo clippy --locked -p lattice-tune --all-targets --features pretrain,safetensors -- -D warnings
# A successful test command can still match zero tests. Check only its own summary.
pretrain_log=$(cargo test --locked -p lattice-tune --lib --features pretrain,safetensors pretrain::) || {
    printf '%s\n' "$pretrain_log"
    exit 1
}
printf '%s\n' "$pretrain_log"
if ! printf '%s\n' "$pretrain_log" | grep -Eq '^test result: ok\. [1-9][0-9]* passed; 0 failed;'; then
    echo "Pretraining gate: no passing pretrain:: tests" >&2
    exit 1
fi
