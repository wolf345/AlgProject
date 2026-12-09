#!/usr/bin/env bash
# 下载 YOLOv8s-Worldv2 基础 .pt（供 set_classes 融合导出）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE_DIR="$ROOT/models/yolo_world/base"
PT="$BASE_DIR/yolov8s-worldv2.pt"

mkdir -p "$BASE_DIR"

CONDA_ENV="${CONDA_ENV:-hand}"
if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
fi

if [[ -f "$PT" ]]; then
    echo "已存在: $PT"
    ls -lh "$PT"
    exit 0
fi

python3 - <<PY
from pathlib import Path
from ultralytics import YOLOWorld

out = Path("${PT}")
out.parent.mkdir(parents=True, exist_ok=True)
YOLOWorld("yolov8s-worldv2.pt")
src = Path("yolov8s-worldv2.pt")
if not src.is_file():
    raise SystemExit("download failed")
if src.resolve() != out.resolve():
    src.replace(out)
print("saved:", out, "size:", out.stat().st_size)
PY

ls -lh "$PT"
