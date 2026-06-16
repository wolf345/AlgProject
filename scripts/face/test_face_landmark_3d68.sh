#!/usr/bin/env bash
# =============================================================================
# test_face_landmark_3d68.sh — 68 点 3D 人脸关键点 / 姿态 PC 端测试
#
# 功能：
#   调用 face_landmark_3d68_main，检测人脸并预测 68 点 3D 关键点及 head pose
#
# 用法：
#   ./scripts/face/test_face_landmark_3d68.sh [图片或文件夹] [输出目录]
#
# 示例：
#   ./scripts/face/test_face_landmark_3d68.sh demo_dataset/face_dataset/
#
# 默认输入：demo_dataset/face_dataset
# 编译：cd build_person && make -j face_landmark_3d68_main
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/face/face_landmark_3d68_main"
INPUT="${1:-$ROOT/demo_dataset/face_dataset}"

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j face_landmark_3d68_main" >&2
    exit 1
fi

cd "$BUILD_DIR"
if [[ $# -ge 2 ]]; then
    "$BIN" "$@"
else
    "$BIN" "$INPUT"
fi
