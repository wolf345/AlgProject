#!/usr/bin/env bash
# =============================================================================
# test_frame_diff.sh — 经典帧差法 PC 端测试
#
# 功能：
#   调用 frame_diff_main，对相邻帧或双图做帧差，输出 motion/no_motion 分类拼接图
#
# 用法：
#   ./scripts/scene/test_frame_diff.sh <图片文件夹|视频|图片1> [图片2|阈值] [阈值|输出目录] [输出目录]
#
# 示例：
#   ./scripts/scene/test_frame_diff.sh demo_dataset/20260518-20260529/01012063
#   ./scripts/scene/test_frame_diff.sh demo_dataset/xxx 30
#   ./scripts/scene/test_frame_diff.sh img_a.jpg img_b.jpg 25 frame_diff_result
#   ./scripts/scene/test_frame_diff.sh input.mp4 25
#
# 环境变量（可选）：
#   FOLDER    测试文件夹（无参数时使用）
#   THRESHOLD 像素差分阈值，默认 25
#   OUT_DIR   输出目录
#
# 编译：cd build_person && make -j frame_diff_main
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/scene/frame_diff_main"

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j frame_diff_main" >&2
    exit 1
fi

cd "$BUILD_DIR"

if [[ $# -ge 1 ]]; then
    "$BIN" "$@"
else
    FOLDER="${FOLDER:-$ROOT/demo_dataset/20260518-20260529/01012063}"
    THRESHOLD="${THRESHOLD:-25}"
    OUT_DIR="${OUT_DIR:-frame_diff_result}"
    if [[ ! -d "$FOLDER" ]]; then
        FOLDER="$(find "$ROOT/demo_dataset" -mindepth 1 -maxdepth 2 -type d -print -quit 2>/dev/null)"
    fi
    if [[ -z "$FOLDER" || ! -d "$FOLDER" ]]; then
        echo "用法: $0 <图片文件夹|视频|图片1> [图片2|阈值] [阈值|输出目录] [输出目录]" >&2
        echo "或设置 FOLDER 环境变量" >&2
        exit 1
    fi
    "$BIN" "$FOLDER" "$THRESHOLD" "$OUT_DIR"
fi
