#!/bin/sh
# On x86-64 the encoder has one forward pass for processors with AVX2 and FMA, and one for all
# others. A function that is not inlined into the first is built without those features and calls
# the C library (`fmaf`) for each fused multiply-add. The results stay the same, so no test fails.
# This builds the crates with the first pass alone and looks for such a call in the assembly.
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

# Write the assembly of the shared crate and of each model to a new directory.
build() {
    dir=$tmp/$1 units=$2 only=$3
    mkdir "$dir"
    compile "$dir" lattice_encoder "$root/crates/encoder/src/lib.rs"
    for model in $models; do
        case "$model" in
            lattice-encoder-e5-small) family=bert ;;
            lattice-encoder-embeddinggemma2) family=embeddinggemma2 ;;
            *) echo "Unknown encoder $model" >&2; exit 2 ;;
        esac
        mkdir "$dir/$model"
        compile "$dir/$model" "$(echo "$model" | tr - _)" "$root/crates/models/$family/encoder/src/lib.rs" \
            --extern lattice_encoder="$dir/liblattice_encoder.rmeta"
    done
}

compile() {
    out=$1 name=$2 source=$3
    shift 3
    # shellcheck disable=SC2086 # `$only` is empty or two words.
    rustc --edition 2024 --target x86_64-unknown-linux-gnu --crate-type rlib -C opt-level=3 \
        -C codegen-units="$units" --emit asm,metadata $only --out-dir "$out" --crate-name "$name" "$source" "$@"
}

models=${*:-lattice-encoder-e5-small lattice-encoder-embeddinggemma2}

# The complete build holds the pass for other processors, so the search has to find its calls.
build complete 16 ""
for model in $models; do
    grep -q fmaf "$dir/$model"/*.s || { echo "The search for fmaf finds nothing in $model" >&2; exit 1; }
done

# Inlining depends on how a crate is divided. Check both a single unit and the default 16.
for units in 1 16; do
    build "$units" "$units" "--cfg encoder_fused_only"
    if grep -n fmaf "$dir"/*.s "$dir"/*/*.s; then
        echo "The pass for AVX2 and FMA calls the C library, $units codegen units" >&2
        exit 1
    fi
    for model in $models; do
        grep -q vfmadd "$dir/$model"/*.s || { echo "$model has no fused instruction" >&2; exit 1; }
        echo "$model with AVX2 and FMA, $units codegen units: no call of the C library"
    done
done
