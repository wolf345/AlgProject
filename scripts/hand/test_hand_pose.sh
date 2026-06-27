#!/usr/bin/env bash
# test_hand_pose.sh — 手部检测 + 21 关键点 PC 端测试
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/hand/hand_pose_main"

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j hand_pose_main" >&2
    exit 1
fi

if [[ $# -lt 1 ]]; then
    echo "用法: $0 <图片或文件夹> [输出目录] [m|s]" >&2
    echo "示例: $0 demo_dataset/face_dataset/" >&2
    echo "      $0 demo_dataset/face_dataset/ result_hand_pose s" >&2
    exit 1
fi

VARIANT="m"
if [[ "${3:-}" == "m" || "${3:-}" == "s" ]]; then
    VARIANT="${3}"
elif [[ "${2:-}" == "m" || "${2:-}" == "s" ]]; then
    VARIANT="${2}"
fi

POSE_PARAM="$ROOT/models/hand/hand-pose-${VARIANT}-opt.param"
POSE_BIN="$ROOT/models/hand/hand-pose-${VARIANT}-opt.bin"
if [[ ! -f "$POSE_PARAM" || ! -f "$POSE_BIN" ]]; then
    echo "未找到 hand-pose-${VARIANT}-opt 模型，请先运行:" >&2
    if [[ "$VARIANT" == "m" ]]; then
        echo "  ./scripts/hand/convert_hand_pose_pnnx.sh m" >&2
    else
        echo "  ./scripts/hand/export_hand_pose_onnx.sh s [checkpoint.pth]" >&2
        echo "  ./scripts/hand/convert_hand_pose_pnnx.sh s" >&2
    fi
    exit 1
fi

cd "$BUILD_DIR"
ARGS=()
for arg in "$@"; do
    if [[ "$arg" != /* ]]; then
        ARGS+=("$ROOT/$arg")
    else
        ARGS+=("$arg")
    fi
done
"$BIN" "${ARGS[@]}"
