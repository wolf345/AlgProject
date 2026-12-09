#!/usr/bin/env bash
# YOLO11-Pose PC demo 测试
# 用法: ./scripts/yolo11_pose/test_yolo11_pose.sh <image> [output.jpg]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/yolo11_pose/yolo11_pose_main"
INPUT="${1:-$ROOT/demo_dataset/pose/sample.jpg}"

MODEL_PARAM="$ROOT/models/yolo11_pose/deploy/yolo11n-pose.ncnn.param"
if [[ ! -f "$MODEL_PARAM" ]]; then
    echo "未找到模型，先下载:" >&2
    echo "  bash scripts/yolo11_pose/download_models.sh" >&2
    exit 1
fi

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j yolo11_pose_main" >&2
    exit 1
fi

cd "$BUILD_DIR"
if [[ $# -ge 2 ]]; then
    "$BIN" "$@"
else
    OUT="${INPUT%.*}_yolo11_pose.jpg"
    "$BIN" "$INPUT" "$OUT"
    echo "输出: $OUT"
fi
