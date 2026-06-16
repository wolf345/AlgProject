#!/usr/bin/env bash
# 调用 face/ 下转换脚本，并将产物拷贝到 AlgProject/models
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FACE_SCRIPT="$ROOT/../face/scripts/convert_w600k_mbf_pnnx.sh"

if [[ ! -f "$FACE_SCRIPT" ]]; then
    echo "未找到: $FACE_SCRIPT" >&2
    exit 1
fi

bash "$FACE_SCRIPT"

MODEL_SRC="$ROOT/../face/models/buffalo_s"
mkdir -p "$ROOT/models"
mkdir -p "$ROOT/models/face"
cp -f "$MODEL_SRC/w600k_mbf-opt.param" "$MODEL_SRC/w600k_mbf-opt.bin" "$ROOT/models/face/"
echo "已拷贝到 $ROOT/models/face/"
