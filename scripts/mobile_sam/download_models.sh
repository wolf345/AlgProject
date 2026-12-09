#!/usr/bin/env bash
# MobileSAM: 下载 .pt + 导出 ONNX + 转 MNN + 部署到 deploy/
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE="$ROOT/models/mobile_sam/base"
ONNX="$ROOT/models/mobile_sam/intermediate/onnx"
DEPLOY="$ROOT/models/mobile_sam/deploy"
PT="$BASE/mobile_sam.pt"

CONDA_ENV="${CONDA_ENV:-hand}"
IMGSZ="${IMGSZ:-1024}"

mkdir -p "$BASE" "$ONNX" "$DEPLOY"

if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
fi

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "缺少命令: $1" >&2
        exit 1
    fi
}
need_cmd python3

if [[ ! -f "$PT" ]]; then
    echo "[download] mobile_sam.pt ..."
    python3 - <<PY
from ultralytics import SAM
from pathlib import Path
out = Path("${PT}")
SAM("mobile_sam.pt")
src = Path("mobile_sam.pt")
if src.resolve() != out.resolve():
    src.replace(out)
print("saved", out)
PY
fi

echo "[export] ONNX + prompt weights ..."
python3 "$ROOT/models/mobile_sam/export_onnx.py" --pt "$PT" --imgsz "$IMGSZ"

echo "[mnn] encoder + decoder ..."
bash "$ROOT/scripts/mobile_sam/convert_mnn.sh"

echo "完成:"
ls -lh "$DEPLOY"/*.mnn "$DEPLOY"/mobile_sam_prompt_weights.bin
