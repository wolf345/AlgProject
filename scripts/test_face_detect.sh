#!/usr/bin/env bash
# PC 端人脸检测测试
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/face/face_detect_main"
INPUT="${1:-}"

if [[ -z "$INPUT" ]]; then
    echo "用法: $0 <图片或文件夹>" >&2
    exit 1
fi

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j face_detect_main" >&2
    exit 1
fi

cd "$BUILD_DIR"
"$BIN" "$INPUT"
