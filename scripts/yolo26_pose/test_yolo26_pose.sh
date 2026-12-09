#!/usr/bin/env bash
# YOLO26-Pose PC demo 测试
# 用法: ./scripts/yolo26_pose/test_yolo26_pose.sh <image> [output.jpg]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/yolo26_pose/yolo26_pose_main"
INPUT="${1:-$ROOT/demo_dataset/pose/sample.jpg}"

MODEL_PARAM="$ROOT/models/yolo26_pose/deploy/yolo26n-pose.ncnn.param"
if [[ ! -f "$MODEL_PARAM" ]]; then
    echo "未找到模型，先下载:" >&2
    echo "  bash scripts/yolo26_pose/download_models.sh" >&2
    exit 1
fi

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j yolo26_pose_main" >&2
    exit 1
fi

cd "$BUILD_DIR"
if [[ $# -ge 2 ]]; then
    "$BIN" "$@"
else
    OUT="${INPUT%.*}_yolo26_pose.jpg"
    "$BIN" "$INPUT" "$OUT"
    echo "输出: $OUT"
fi
