#!/bin/sh
# Run the scoped gate against a stand-in Cargo. No checkout or build is needed.
set -eu

gate=$(cd "$(dirname "$0")" && pwd)/ci-scoped.sh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
mkdir scripts
for tool in lint-rust-fmt-coverage.sh lint-docs.sh check-embed-minimal.sh; do
    printf '#!/bin/sh\nexit 0\n' >"scripts/$tool"
done
cat >scripts/uname <<'EOF'
#!/bin/sh
case "$1" in
    -sm) if [ "$CASE" = arm ]; then echo Darwin arm64; else echo Linux x86_64; fi ;;
    *) echo Linux ;;
esac
EOF
cat >scripts/check-encoder-fma.sh <<'EOF'
#!/bin/sh
printf '|%s' "$@" >>seen
[ "$CASE" != fma ] || exit 21
EOF
cat >scripts/python3 <<'EOF'
#!/bin/sh
case "$2" in
    --contract-tests) echo "--test contract" ;;
    *) echo "$SCOPE" ;;
esac
EOF
cat >scripts/cargo <<'EOF'
#!/bin/sh
case "$*" in
    "clippy --locked -p lattice-tune --all-targets --features pretrain,safetensors -- -D warnings")
        printf c >>seen
        [ "$CASE" != clippy ] || exit 19 ;;
    "test --locked -p lattice-tune --lib --features pretrain,safetensors pretrain::")
        printf t >>seen
        echo "test result: ok. $COUNT passed; 0 failed; 3 ignored; 0 measured; 206 filtered out;"
        [ "$CASE" != cargo ] || exit 17 ;;
    "test -p lattice-tune"|"test --workspace")
        # The default suite must never satisfy the pretraining gate.
        echo "test result: ok. 206 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out;" ;;
esac
EOF
chmod +x scripts/*
export PATH="$tmp/scripts:$PATH"

check() {
    : >seen
    status=pass
    SCOPE=$1 CASE=$2 COUNT=$3 sh "$gate" base head >result 2>&1 || status=fail
    if [ "$status" != "$4" ] || [ "$(cat seen)" != "$5" ]; then
        cat result >&2
        echo "Unexpected result for $1 ($2, $3 passed)" >&2
        exit 1
    fi
}

check '-p lattice-tune' normal 1 pass ct
check '-p lattice-backward -p lattice-tune' normal 9 pass ct
check '--workspace' normal 108 pass 'ct|lattice-encoder-e5-small|lattice-encoder-embeddinggemma2'
check '-p lattice-tune' zero 0 fail ct
grep -Fq 'Pretraining gate: no passing pretrain:: tests' result
check '-p lattice-tune' cargo 108 fail ct
check '-p lattice-tune' clippy 108 fail c
check '-p lattice-tune-extra' unrelated 0 pass ''
check NONE unrelated 0 pass ''
check STUDIO unrelated 0 pass ''
check '-p lattice-encoder-e5-small' normal 0 pass '|lattice-encoder-e5-small'
check '-p lattice-encoder-embeddinggemma2' normal 0 pass '|lattice-encoder-embeddinggemma2'
check '-p lattice-encoder-embeddinggemma2' fma 0 fail '|lattice-encoder-embeddinggemma2'
check '-p lattice-encoder-embeddinggemma2' arm 0 pass ''
check '-p lattice-encoder-embeddinggemma2-extra' normal 0 pass ''
