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
        -C codegen-units="$units" --emit asm,metadata "$@"
}

# Keep the shared assembly in the scan for unexpected calls. Only the selected model can
# satisfy its own two instruction counts, even when both models use the same shared build.
check_model() {
    case "$model" in
        lattice-encoder-e5-small) crate=lattice_encoder_e5_small; family=bert ;;
        lattice-encoder-embeddinggemma2) crate=lattice_encoder_embeddinggemma2; family=embeddinggemma2 ;;
        *) echo "Unknown encoder $model" >&2; exit 2 ;;
    esac
    mkdir "$dir/$model"
    compile --out-dir "$dir/$model" --crate-name "$crate" \
        --extern lattice_encoder="$dir/liblattice_encoder.rmeta" \
        "$root/crates/models/$family/encoder/src/lib.rs"
    awk -v encoder="$model" -v units="$units" '
        # A symbol owns the lines from its label to its .size line.
        FNR == 1 || $1 == ".size" { name = "" }
        /^[A-Za-z_$][^ \t:]*:/ { name = $1; sub(/:.*/, "", name); sub(/\.llvm\.[0-9]+$/, "", name) }
        /fmaf/ {
            if (name !~ /^_[RZ]N.*15lattice_encoder5lanes8dispatch(17h[0-9a-f]+E)?$/) {
                print encoder " has C library fused multiply-add in " (name ? name : "unknown code: " $0)
                bad = 1
            } else if (own) other++
        }
        own && $1 ~ /^vfmadd/ && name ~ /^_[RZ]N.*15lattice_encoder5lanes8dispatch5fused(17h[0-9a-f]+E)?$/ { fused++ }
        END {
            if (!other || !fused) { print encoder " lacks one or both forward passes"; bad = 1 }
            if (!bad) print encoder " with AVX2 and FMA, " units " codegen units: " fused " fused instructions, no fmaf outside the pass for other processors"
            exit bad
        }' "$dir"/*.s own=1 "$dir/$model"/*.s
}

if [ "$#" -eq 0 ]; then
    set -- lattice-encoder-e5-small lattice-encoder-embeddinggemma2
fi
# Inlining depends on how a crate is divided. Check both a single unit and the default 16.
for units in 1 16; do
    dir=$tmp/$units
    mkdir "$dir"
    compile --out-dir "$dir" --crate-name lattice_encoder "$root/crates/encoder/src/lib.rs"
    for model do
        check_model
    done
done
