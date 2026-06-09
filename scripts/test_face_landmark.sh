#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/face/face_landmark_main"
INPUT="${1:-$ROOT/demo_dataset/face_dataset}"

if [[ ! -x "$BIN" ]]; then
    echo "请先编译: cd $BUILD_DIR && make -j face_landmark_main" >&2
    exit 1
fi

cd "$BUILD_DIR"
"$BIN" "$INPUT"
