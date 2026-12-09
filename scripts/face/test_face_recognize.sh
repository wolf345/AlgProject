#!/usr/bin/env bash
# =============================================================================
# test_face_recognize.sh — 人脸特征提取 / 1:1 比对 PC 端测试
#
# 功能：
#   调用 face_recognize_main
#   - 单图：打印最大人脸 512 维特征
#   - 双图：1:1 余弦相似度比对，保存拼接图
#   - 文件夹：两两比对，输出 pairs.csv
#
# 用法：
#   ./scripts/face/test_face_recognize.sh [--model mbf|r50] <图片或文件夹> [图片2] [输出目录]
#
# 示例：
#   ./scripts/face/test_face_recognize.sh demo_dataset/face_dataset/
#   ./scripts/face/test_face_recognize.sh --model r50 img_a.jpg img_b.jpg
#
# 编译：cd build_person && make -j face_recognize_main
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/face/face_recognize_main"

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j face_recognize_main" >&2
    exit 1
fi

if [[ $# -lt 1 ]]; then
    echo "用法: $0 <图片或文件夹> [图片2] [输出目录]" >&2
    echo "示例: $0 demo_dataset/face_dataset/" >&2
    exit 1
fi

cd "$BUILD_DIR"
"$BIN" "$@"
