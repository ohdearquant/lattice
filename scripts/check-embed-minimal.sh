#!/bin/sh
# lattice-embed with `native` alone is the smallest build that embeds text. Other workspace members
# turn its optional features on, so a workspace run never compiles it that way. This lints it so,
# checks that no new outside package reaches it, runs the BERT encoder's tests without the thread
# pool, and checks that its vectors are the same with the pool.
set -eu

expected=21

cd "$(dirname "$0")/.."
set -- --locked -p lattice-embed --no-default-features --features native
cargo clippy "$@" -- -D warnings
for target in aarch64-apple-darwin x86_64-unknown-linux-gnu; do
    tree=$(cargo tree "$@" --target "$target" -e normal --prefix none)
    packages=$(echo "$tree" | awk '!/^lattice-/ { print $1, $2 }' | sort -u)
    count=$(echo "$packages" | wc -l)
    if [ "$count" -ne "$expected" ]; then
        echo "$packages"
        echo "lattice-embed with native alone has $count outside packages on $target, expected $expected" >&2
        exit 1
    fi
done
echo "lattice-embed with native alone: $expected outside packages"

cargo test --locked -p lattice-model-bert --no-default-features --features std
vectors() {
    output=$(cargo test --locked -p lattice-model-bert --no-default-features --features "$1" \
        --test calling_thread -- --nocapture 2>&1) || { echo "$output" >&2; return 1; }
    echo "$output" | sed -n 's/.*\(threads [0-9]\)/\1/p' >&2
    echo "$output" | grep -o 'vectors [0-9a-f]* [0-9a-f]*'
}
alone=$(vectors std)
pooled=$(vectors std,parallel)
if [ "$alone" != "$pooled" ]; then
    echo "the parallel feature changes the vectors: $alone without it, $pooled with it" >&2
    exit 1
fi
echo "the parallel feature does not change the $alone"
