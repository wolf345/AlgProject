#!/usr/bin/env bash
# =============================================================================
# test_face_detect.sh — SCRFD 人脸检测 PC 端测试
#
# 功能：
#   调用 face_detect_main，对图片或文件夹做人脸检测，保存带框和 5 关键点的可视化图
#
# 用法：
#   ./scripts/face/test_face_detect.sh <图片或文件夹> [输出目录]
#
# 示例：
#   ./scripts/face/test_face_detect.sh demo_dataset/face_dataset/
#   ./scripts/face/test_face_detect.sh demo_dataset/face_dataset/ result_face
#
# 编译（若尚未编译）：
#   cd build_person && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j face_detect_main
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/face/face_detect_main"
INPUT="${1:-}"

if [[ -z "$INPUT" ]]; then
    echo "用法: $0 <图片或文件夹> [输出目录]" >&2
    echo "示例: $0 demo_dataset/face_dataset/" >&2
    exit 1
fi

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j face_detect_main" >&2
    exit 1
fi

cd "$BUILD_DIR"
if [[ $# -ge 2 ]]; then
    "$BIN" "$@"
else
    "$BIN" "$INPUT"
fi
