#!/usr/bin/env bash
# Draw the app's pages with sample data into PNG files, each in light and in dark.
# It needs no Xcode, no window and no login session: apps/macos/scripts/draw-pages.sh <output folder>
# With the Command Line Tools alone, point SDKROOT at a macOS 26 SDK. The SwiftUI macros of later SDKs ship with Xcode.
set -euo pipefail
[[ $# == 1 ]] || { echo "usage: $0 <output folder>" >&2; exit 2; }
mkdir -p "$1"
out=$(cd "$1" && pwd)
cd "$(dirname "$0")/.."
work=$(mktemp -d "${TMPDIR:-/tmp}/draw-pages.XXXXXX")
trap 'rm -rf "$work"' EXIT
# LatticeStudioApp.swift holds the app's own entry point.
find Sources/LatticeStudio -name '*.swift' ! -name LatticeStudioApp.swift -print0 |
    xargs -0 swiftc -swift-version 5 -parse-as-library -module-name Lattice -target "$(uname -m)-apple-macos14.0" \
        -module-cache-path "$work/modules" -o "$work/draw-pages" scripts/draw-pages.swift
# The sample models lie in a home folder of their own, so a drawn path reads as it does on a user's machine.
CFFIXED_USER_HOME="$work" "$work/draw-pages" "$out" "$work/.lattice/models"
