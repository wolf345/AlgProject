#!/usr/bin/env bash
# =============================================================================
# test_face_liveness.sh — 静默活体 PC 端测试
#
# 功能：
#   调用 face_liveness_main，检测人脸并融合 MiniFASNetV2 / V1SE
#   标注 真人 / 打印 / 翻拍
#
# 用法：
#   ./scripts/face/test_face_liveness.sh <图片或文件夹> [输出目录]
#
# 示例：
#   ./scripts/face/test_face_liveness.sh demo_dataset/face_dataset/
#
# 编译：
#   cd build_person && make -j face_liveness_main
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/face/face_liveness_main"

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j face_liveness_main" >&2
    exit 1
fi

if [[ $# -lt 1 ]]; then
    echo "用法: $0 <图片或文件夹> [输出目录]" >&2
    echo "示例: $0 demo_dataset/face_dataset/" >&2
    exit 1
fi

cd "$BUILD_DIR"
"$BIN" "$@"
