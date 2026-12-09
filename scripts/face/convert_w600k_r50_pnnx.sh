#!/usr/bin/env bash
# buffalo_m/w600k_r50.onnx -> models/face/w600k_r50-opt（pnnx，conda hand 环境）
# 预处理与 w600k_mbf 相同：112x112 RGB，外部 (x-127.5)/127.5，输出 512 维。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FACE_ROOT="$(cd "$ROOT/.." && pwd)/face"
ZIP_PATH="${ZIP_PATH:-$FACE_ROOT/models/buffalo_m.zip}"
WORK_DIR="${WORK_DIR:-$ROOT/models/face/intermediate/w600k_r50}"
ONNX_NAME="w600k_r50.onnx"
INPUT_SHAPE="${INPUT_SHAPE:-[1,3,112,112]}"
CONDA_ENV="${CONDA_ENV:-hand}"
FP16="${FP16:-1}"
OPTLEVEL="${OPTLEVEL:-2}"

mkdir -p "$WORK_DIR"
ONNX_PATH="$WORK_DIR/$ONNX_NAME"

if [[ ! -f "$ONNX_PATH" ]]; then
    if [[ ! -f "$ZIP_PATH" ]]; then
        echo "未找到 ONNX 或 zip: $ZIP_PATH" >&2
        exit 1
    fi
    echo "[1/4] 从 buffalo_m.zip 解出 $ONNX_NAME ..."
    unzip -p "$ZIP_PATH" "buffalo_m/$ONNX_NAME" > "$ONNX_PATH"
else
    echo "[1/4] 已有 $ONNX_PATH"
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "未找到 conda" >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

if ! command -v pnnx >/dev/null 2>&1; then
    echo "conda 环境 [$CONDA_ENV] 中未找到 pnnx" >&2
    exit 1
fi

echo "[2/4] pnnx 转换 ..."
cd "$WORK_DIR"
pnnx "$ONNX_NAME" "inputshape=$INPUT_SHAPE" "fp16=$FP16" "optlevel=$OPTLEVEL"

NCNN_PARAM="$WORK_DIR/w600k_r50.ncnn.param"
NCNN_BIN="$WORK_DIR/w600k_r50.ncnn.bin"
if [[ ! -f "$NCNN_PARAM" || ! -f "$NCNN_BIN" ]]; then
    echo "pnnx 未生成 ncnn 产物" >&2
    exit 1
fi

echo "[3/4] 整理部署文件 ..."
OPT_PARAM="$ROOT/models/face/w600k_r50-opt.param"
OPT_BIN="$ROOT/models/face/w600k_r50-opt.bin"
if command -v ncnnoptimize >/dev/null 2>&1; then
    ncnnoptimize "$NCNN_PARAM" "$NCNN_BIN" "$OPT_PARAM" "$OPT_BIN" 0
else
    cp -f "$NCNN_PARAM" "$OPT_PARAM"
    cp -f "$NCNN_BIN" "$OPT_BIN"
fi

echo "[4/4] 产物 ..."
ls -lh "$OPT_PARAM" "$OPT_BIN"
echo "输入 blob: in0（112x112 RGB，外部 Sub(127.5)/Mul(1/127.5)）"
echo "输出 blob: out0（512 维）"
