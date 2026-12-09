#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN="$ROOT/build_person/bin/mobile_sam/mobile_sam_main"
IMAGE="${1:-/tmp/yolo26_pose_test/bus.jpg}"
PX="${PX:-500}"
PY="${PY:-375}"

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译 mobile_sam_main" >&2
    exit 1
fi

bash "$ROOT/scripts/mobile_sam/download_models.sh"
"$BIN" "$IMAGE" "" "$PX" "$PY"
