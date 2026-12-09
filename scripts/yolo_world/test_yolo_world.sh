#!/usr/bin/env bash
# YOLOv8-Worldv2 开放词汇检测测试
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="$ROOT/build_person"
BIN="$BUILD/bin/yolo_world/yolo_world_main"
IMAGE="${1:-/tmp/yolo26_pose_test/bus.jpg}"
CLASSES="${CLASSES:-person,car,bus}"

if [[ ! -x "$BIN" ]]; then
    echo "未找到可执行文件: $BIN" >&2
    echo "请先编译: cd build_person && cmake --build . --target yolo_world_main" >&2
    exit 1
fi

bash "$ROOT/scripts/yolo_world/download_models.sh"

echo "运行: $BIN $IMAGE \"\" $CLASSES"
"$BIN" "$IMAGE" "" "$CLASSES"
