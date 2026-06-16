#!/usr/bin/env bash
# =============================================================================
# test_face_genderage.sh — 人脸性别年龄估计 PC 端测试
#
# 功能：
#   调用 face_genderage_main，检测人脸并预测性别（M/F）和年龄，保存标注图
#
# 用法：
#   ./scripts/face/test_face_genderage.sh <图片或文件夹> [输出目录]
#
# 示例：
#   ./scripts/face/test_face_genderage.sh demo_dataset/face_dataset/
#
# 编译：
#   cd build_person && make -j face_genderage_main
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/face/face_genderage_main"

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j face_genderage_main" >&2
    exit 1
fi

if [[ $# -lt 1 ]]; then
    echo "用法: $0 <图片或文件夹> [输出目录]" >&2
    echo "示例: $0 demo_dataset/face_dataset/" >&2
    exit 1
fi

cd "$BUILD_DIR"
"$BIN" "$@"
