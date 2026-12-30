#!/bin/sh
# On x86-64 the encoder has one forward pass for processors with AVX2 and FMA, and one for all
# others. A function that is not inlined into the first is built without those features and calls
# the C library for each fused multiply-add. The results stay the same, so no test fails. This
# looks in the assembly for such a call outside the pass for other processors.
set -eu

source=$(cd "$(dirname "$0")/.." && pwd)/crates/encoder/src/lib.rs
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Inlining depends on how the crate is divided: 16 units is the default, 1 is common in releases.
for units in 1 16; do
    mkdir "$tmp/$units"
    rustc --edition 2024 --target x86_64-unknown-linux-gnu --crate-name lattice_encoder \
        --crate-type rlib -C opt-level=3 -C codegen-units=$units --emit asm \
        --out-dir "$tmp/$units" "$source"
    cat "$tmp/$units"/*.s | awk -v units="$units" '
        /^_(ZN|R)/ { name = $1 }
        /fmaf/ {
            if (name ~ /5lanes7forward(17h[0-9a-f]+E)?(\.llvm\.[0-9]+)?:$/) other++
            else { print "C library fused multiply-add in " name; bad = 1 }
        }
        /vfmadd/ && name ~ /5lanes7forward5fused/ { fused++ }
        END {
            if (!other || !fused) { print "The two forward passes were not found"; bad = 1 }
            if (!bad) print "Encoder with AVX2 and FMA, " units " codegen units: " fused " fused instructions, no library calls"
            exit bad
        }'
done
