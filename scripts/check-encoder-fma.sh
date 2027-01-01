#!/bin/sh
# On x86-64 the encoder has one forward pass for processors with AVX2 and FMA, and one for all
# others. A function that is not inlined into the first is built without those features and calls
# the C library for each fused multiply-add. The results stay the same, so no test fails. This
# looks in the assembly for such a call outside the pass for other processors.
set -eu

# The test of the AVX2 tiles returns early on a processor without them, which reads as a pass.
for flag in avx2 fma; do
    grep -qw "$flag" /proc/cpuinfo || {
        echo "This processor has no $flag, so the encoder tests skipped the AVX2 tiles" >&2
        exit 1
    }
done

root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

compile() {
    rustc --edition 2024 --target x86_64-unknown-linux-gnu --crate-type rlib -C opt-level=3 \
        -C codegen-units="$units" --emit asm,metadata --out-dir "$tmp/$units" "$@"
}

# The two passes of a model are compiled with the crate of that model. Inlining depends on how a
# crate is divided: 16 units is the default, 1 is common in releases.
for units in 1 16; do
    mkdir "$tmp/$units"
    compile --crate-name lattice_encoder "$root/crates/encoder/src/lib.rs"
    compile --crate-name lattice_encoder_e5_small \
        --extern lattice_encoder="$tmp/$units/liblattice_encoder.rmeta" \
        "$root/crates/models/bert/encoder/src/lib.rs"
    awk -v units="$units" '
        # A symbol owns the lines from its label to its .size line.
        FNR == 1 || $1 == ".size" { name = "" }
        /^[A-Za-z_$][^ \t:]*:/ { name = $1; sub(/:.*/, "", name); sub(/\.llvm\.[0-9]+$/, "", name) }
        /fmaf/ {
            if (name ~ /^_[RZ]N.*15lattice_encoder5lanes8dispatch(17h[0-9a-f]+E)?$/) other++
            else { print "C library fused multiply-add in " (name ? name : "unknown code: " $0); bad = 1 }
        }
        $1 ~ /^vfmadd/ && name ~ /^_[RZ]N.*15lattice_encoder5lanes8dispatch5fused(17h[0-9a-f]+E)?$/ { fused++ }
        END {
            if (!other || !fused) { print "The two forward passes were not found"; bad = 1 }
            if (!bad) print "Encoder with AVX2 and FMA, " units " codegen units: " fused " fused instructions, no fmaf outside the pass for other processors"
            exit bad
        }' "$tmp/$units"/*.s
done
