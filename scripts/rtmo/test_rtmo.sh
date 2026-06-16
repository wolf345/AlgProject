#!/usr/bin/env bash
# RTMO bottom-up 姿态估计 PC 端测试（ncnn）
# 用法: ./scripts/rtmo/test_rtmo.sh <image> [output.jpg]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/pose/rtmo_main"
INPUT="${1:-$ROOT/demo_dataset/pose/sample.jpg}"

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j rtmo_main" >&2
    exit 1
fi

cd "$BUILD_DIR"
if [[ $# -ge 2 ]]; then
    "$BIN" "$@"
else
    OUT="${INPUT%.*}_rtmo.jpg"
    "$BIN" "$INPUT" "$OUT"
    echo "输出: $OUT"
fi
