#!/usr/bin/env bash
# =============================================================================
# test_pose.sh — 人体姿态估计 PC 端测试
#
# 功能：
#   调用 pose_main，支持单图、视频、摄像头等多种 demo 模式
#
# 用法：
#   ./scripts/pose/test_pose.sh <mode> <path> [output_path]
#
# 常用 mode：
#   1  — 单张图片 demo
#   2  — 视频全帧姿态（需 output_path）
#   10 — 摄像头实时预览（path 为摄像头 ID，如 0）
#
# 示例：
#   ./scripts/pose/test_pose.sh 1 demo_dataset/pose/sample.jpg
#   ./scripts/pose/test_pose.sh 2 input.mp4 output.mp4
#   ./scripts/pose/test_pose.sh 10 0
#
# 编译：cd build_person && make -j pose_main
# 详细说明：workspace/docs/README_multi_target.md
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/pose/pose_main"

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j pose_main" >&2
    exit 1
fi

if [[ $# -lt 2 ]]; then
    echo "用法: $0 <mode> <path> [output_path]" >&2
    echo "" >&2
    echo "常用 mode:" >&2
    echo "  1  — 单张图片 demo" >&2
    echo "  2  — 视频全帧姿态（需 output_path）" >&2
    echo "  3  — 视频主目标姿态" >&2
    echo "  7  — 视频多目标 topN" >&2
    echo "  8  — 视频多目标无延时版" >&2
    echo "  9  — 视频多目标 + 运动检测" >&2
    echo "  10 — 摄像头或视频实时预览" >&2
    echo "" >&2
    echo "示例: $0 1 demo_dataset/pose/sample.jpg" >&2
    exit 1
fi

cd "$BUILD_DIR"
"$BIN" "$@"
