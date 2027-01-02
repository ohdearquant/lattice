#!/usr/bin/env bash
# package-app.sh — Build and package Lattice.app + .dmg + .zip
#
# Usage:
#   ./scripts/package-app.sh [--out <dir>] [--skip-build] [--skip-cargo]
#                            [--print-version] [--print-target-release]
#
# Options:
#   --out <dir>       Output directory (default: apps/macos/dist/)
#   --skip-build      Skip `swift build -c release` (use existing .build/release/Lattice)
#   --skip-cargo      Skip cargo builds (use existing Cargo target binaries;
#                     `embed` has to be built with `--features native`)
#   --print-version   Print the workspace-derived app version and exit
#   --print-target-release
#                     Print the Cargo output directory of the dist profile and exit
#
# Idempotent: re-running overwrites dist/ cleanly.
#
# Signing: ad-hoc codesign only (no Developer ID required).
# For first launch, see step 2 in apps/macos/INSTALL.md.
# See DISTRIBUTION.md for the Developer ID upgrade path.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MACOS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"       # apps/macos/
REPO_ROOT="$(cd "$MACOS_DIR/../.." && pwd)"     # lattice/
OUT_DIR="$MACOS_DIR/dist"
SKIP_BUILD=false
SKIP_CARGO=false
PRINT_VERSION=false
PRINT_TARGET_RELEASE=false

# --- Parse args ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --out)   OUT_DIR="$2"; shift 2 ;;
        --skip-build)  SKIP_BUILD=true; shift ;;
        --skip-cargo)  SKIP_CARGO=true; shift ;;
        --print-version) PRINT_VERSION=true; shift ;;
        --print-target-release) PRINT_TARGET_RELEASE=true; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [[ -z "${CARGO_TARGET_DIR:-}" ]]; then
    CARGO_TARGET_DIR="$REPO_ROOT/target"
elif [[ "$CARGO_TARGET_DIR" != /* ]]; then
    CARGO_TARGET_DIR="$PWD/$CARGO_TARGET_DIR"
fi
export CARGO_TARGET_DIR
TARGET_RELEASE="$CARGO_TARGET_DIR/dist"

if [ "$PRINT_TARGET_RELEASE" = true ]; then
    printf '%s\n' "$TARGET_RELEASE"
    exit 0
fi

VERSION="$(
    cargo metadata \
        --no-deps \
        --format-version 1 \
        --manifest-path "$REPO_ROOT/Cargo.toml" |
        python3 -c '
import json
import sys

metadata = json.load(sys.stdin)
members = set(metadata["workspace_members"])
versions = {
    package["version"]
    for package in metadata["packages"]
    if package["id"] in members
}
if len(versions) != 1:
    raise SystemExit(
        f"workspace packages must share exactly one version, found: {sorted(versions)}"
    )
print(next(iter(versions)))
'
)"
if [[ -z "$VERSION" ]]; then
    echo "ERROR: workspace version resolved to an empty string" >&2
    exit 1
fi
if [ "$PRINT_VERSION" = true ]; then
    printf '%s\n' "$VERSION"
    exit 0
fi

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

APP_NAME="Lattice"
BUNDLE="$OUT_DIR/$APP_NAME.app"
BUNDLE_ID="ai.khive.lattice.studio"

echo "==> Package $APP_NAME v$VERSION"
echo "    Repo:   $REPO_ROOT"
echo "    Output: $OUT_DIR"

# --- Step 1: Swift release build ---
if [ "$SKIP_BUILD" = false ]; then
    echo ""
    echo "==> [1/6] swift build -c release"
    swift build -c release --package-path "$MACOS_DIR"
fi
SWIFT_BIN="$MACOS_DIR/.build/release/$APP_NAME"
if [ ! -x "$SWIFT_BIN" ]; then
    echo "ERROR: $SWIFT_BIN not found or not executable"
    exit 1
fi
echo "    Swift binary: $(du -sh "$SWIFT_BIN" | awk '{print $1}')"

# --- Step 2: Cargo release builds ---
if [ "$SKIP_CARGO" = false ]; then
    echo ""
    echo "==> [2/6] cargo build --profile dist (10 engine binaries)"
    # lattice-inference binaries (no extra features)
    echo "    cargo build --profile dist -p lattice-inference --bin qwen35_generate"
    cargo build --profile dist -p lattice-inference --bin qwen35_generate \
        --manifest-path "$REPO_ROOT/Cargo.toml"
    # lattice-serve: the lattice CLI and the two quantizers (no extra features)
    for BIN in lattice quantize_q4 quantize_quarot; do
        echo "    cargo build --profile dist -p lattice-serve --bin $BIN"
        cargo build --profile dist -p lattice-serve --bin "$BIN" \
            --manifest-path "$REPO_ROOT/Cargo.toml"
    done
    # lattice-tune: train_grad_full needs train-backward feature
    echo "    cargo build --profile dist -p lattice-tune --bin train_grad_full --features train-backward"
    cargo build --profile dist -p lattice-tune --bin train_grad_full \
        --features train-backward \
        --manifest-path "$REPO_ROOT/Cargo.toml"
    # lattice-tune: generate_lora needs safetensors,inference-hook
    echo "    cargo build --profile dist -p lattice-tune --bin generate_lora --features safetensors,inference-hook"
    cargo build --profile dist -p lattice-tune --bin generate_lora \
        --features "safetensors,inference-hook" \
        --manifest-path "$REPO_ROOT/Cargo.toml"
    # lattice-inference: eval_perplexity needs f16,metal-gpu (CPU bf16 + Metal Q4/QuaRot PPL)
    echo "    cargo build --profile dist -p lattice-inference --bin eval_perplexity --features f16,metal-gpu"
    cargo build --profile dist -p lattice-inference --bin eval_perplexity \
        --features "f16,metal-gpu" \
        --manifest-path "$REPO_ROOT/Cargo.toml"
    # lattice-inference: chat_metal is the GPU (Metal) generation path for Chat (bf16/Q4 + LoRA-on-Metal)
    echo "    cargo build --profile dist -p lattice-inference --bin chat_metal --features f16,metal-gpu"
    cargo build --profile dist -p lattice-inference --bin chat_metal \
        --features "f16,metal-gpu" \
        --manifest-path "$REPO_ROOT/Cargo.toml"
    # lattice-serve: lattice_serve is the OpenAI-format HTTP daemon for the tray (bench harnesses)
    echo "    cargo build --profile dist -p lattice-serve --bin lattice_serve --features f16,metal-gpu"
    cargo build --profile dist -p lattice-serve --bin lattice_serve \
        --features "f16,metal-gpu" \
        --manifest-path "$REPO_ROOT/Cargo.toml"
    # lattice-embed: embed CLI. The app selects Qwen3 text models and Qwen3.5 image embeddings, which
    # are not in the default features.
    echo "    cargo build --profile dist -p lattice-embed --bin embed --features native"
    cargo build --profile dist -p lattice-embed --bin embed \
        --features native \
        --manifest-path "$REPO_ROOT/Cargo.toml"
fi

for BIN in quantize_q4 quantize_quarot lattice qwen35_generate train_grad_full generate_lora eval_perplexity embed chat_metal lattice_serve; do
    if [ ! -x "$TARGET_RELEASE/$BIN" ]; then
        echo "ERROR: $TARGET_RELEASE/$BIN not found"
        exit 1
    fi
done
echo "    All 10 engine binaries present"

# --- Step 3: Construct .app bundle ---
echo ""
echo "==> [3/6] Construct $APP_NAME.app"
rm -rf "$BUNDLE"
mkdir -p "$BUNDLE/Contents/MacOS"
mkdir -p "$BUNDLE/Contents/Resources/bin"

# Executable
cp "$SWIFT_BIN" "$BUNDLE/Contents/MacOS/$APP_NAME"
chmod +x "$BUNDLE/Contents/MacOS/$APP_NAME"

# Engine binaries
for BIN in quantize_q4 quantize_quarot lattice qwen35_generate train_grad_full generate_lora eval_perplexity embed chat_metal lattice_serve; do
    cp "$TARGET_RELEASE/$BIN" "$BUNDLE/Contents/Resources/bin/$BIN"
    chmod +x "$BUNDLE/Contents/Resources/bin/$BIN"
done
echo "    Copied 10 engine binaries → Contents/Resources/bin/"

# App icon
ICNS_SRC="$MACOS_DIR/Resources/LatticeStudio.icns"
if [ -f "$ICNS_SRC" ]; then
    cp "$ICNS_SRC" "$BUNDLE/Contents/Resources/LatticeStudio.icns"
    echo "    Copied icon"
else
    echo "    WARNING: $ICNS_SRC not found, regenerating..."
    uv run "$MACOS_DIR/scripts/generate-icon.py" --out "$ICNS_SRC"
    cp "$ICNS_SRC" "$BUNDLE/Contents/Resources/LatticeStudio.icns"
fi

# --- Step 4: Info.plist ---
echo ""
echo "==> [4/6] Write Info.plist"
cat > "$BUNDLE/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key>
    <string>$BUNDLE_ID</string>
    <key>CFBundleName</key>
    <string>Lattice</string>
    <key>CFBundleDisplayName</key>
    <string>Lattice</string>
    <key>CFBundleExecutable</key>
    <string>$APP_NAME</string>
    <key>CFBundleShortVersionString</key>
    <string>$VERSION</string>
    <key>CFBundleVersion</key>
    <string>$VERSION</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleIconFile</key>
    <string>LatticeStudio</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.developer-tools</string>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
    <key>NSHumanReadableCopyright</key>
    <string>Copyright © 2026 khive AI. All rights reserved.</string>
</dict>
</plist>
PLIST
echo "    Info.plist written (bundle id: $BUNDLE_ID)"

# --- Step 5: Ad-hoc codesign ---
echo ""
echo "==> [5/6] Ad-hoc codesign"
codesign --force --deep --options runtime --sign - "$BUNDLE"
codesign --verify --deep --strict "$BUNDLE"
echo "    Codesign verified"

# --- Step 6: DMG + ZIP ---
echo ""
echo "==> [6/6] Create distributable artifacts"
DMG="$OUT_DIR/$APP_NAME.dmg"
ZIP="$OUT_DIR/$APP_NAME.zip"

# DMG
hdiutil create \
    -volname "Lattice" \
    -srcfolder "$BUNDLE" \
    -ov \
    -format UDZO \
    "$DMG" 2>&1 | grep -v "^hdiutil:"
echo "    DMG: $(du -sh "$DMG" | awk '{print $1}')  $DMG"

# ZIP fallback
(cd "$OUT_DIR" && zip -qr "$APP_NAME.zip" "$APP_NAME.app")
echo "    ZIP: $(du -sh "$ZIP" | awk '{print $1}')  $ZIP"

echo ""
echo "==> Done. Artifacts in $OUT_DIR/"
du -sh "$BUNDLE" "$DMG" "$ZIP"
echo ""
echo "For first launch, see step 2 in apps/macos/INSTALL.md."
