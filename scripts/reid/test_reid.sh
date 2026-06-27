#!/usr/bin/env bash
# test_reid.sh — Person ReID PC 端测试（NanoDet + yolo26{m,n}-reid）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/reid/reid_main"
REID_MODEL="${REID_MODEL:-n}"
JITTER_TRIALS="${JITTER_TRIALS:-5}"

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j reid_main" >&2
    exit 1
fi

DET_PARAM="$ROOT/models/people_counting/nanodet-plus-260529-op.param"
DET_BIN="$ROOT/models/people_counting/nanodet-plus-260529-op.bin"
if [[ ! -f "$DET_PARAM" || ! -f "$DET_BIN" ]]; then
    echo "未找到人体检测模型:" >&2
    echo "  $DET_PARAM" >&2
    echo "  $DET_BIN" >&2
    exit 1
fi

if [[ "$REID_MODEL" == "n" ]]; then
    REID_PARAM="$ROOT/models/reid/yolo26n-reid-opt.param"
    REID_BIN="$ROOT/models/reid/yolo26n-reid-opt.bin"
else
    REID_PARAM="$ROOT/models/reid/yolo26m-reid-opt.param"
    REID_BIN="$ROOT/models/reid/yolo26m-reid-opt.bin"
fi
if [[ ! -f "$REID_PARAM" || ! -f "$REID_BIN" ]]; then
    echo "未找到 ReID 模型 ($REID_MODEL):" >&2
    echo "  $REID_PARAM" >&2
    exit 1
fi

if [[ $# -lt 1 ]]; then
    echo "用法: REID_MODEL=m|n $0 <图片|文件夹> [输出目录]" >&2
    echo "示例: REID_MODEL=m $0 demo_dataset/face_dataset/ build_mediapipe/result_reid/" >&2
    exit 1
fi

cd "$BUILD_DIR"
ARGS=(--model "$REID_MODEL" --jitter-trials "$JITTER_TRIALS")
for arg in "$@"; do
    if [[ "$arg" != /* ]]; then
        ARGS+=("$ROOT/$arg")
    else
        ARGS+=("$arg")
    fi
done
"$BIN" "${ARGS[@]}"
