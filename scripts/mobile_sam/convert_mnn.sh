#!/usr/bin/env bash
# MobileSAM ONNX -> MNN
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ONNX_DIR="${ONNX_DIR:-$ROOT/models/mobile_sam/intermediate/onnx}"
DEPLOY_DIR="${DEPLOY_DIR:-$ROOT/models/mobile_sam/deploy}"
MNN_BUILD="${MNN_BUILD:-$ROOT/3rdparty/mnn_x86/build}"
ENC_ONNX="${1:-$ONNX_DIR/mobile_sam_encoder.onnx}"
DEC_ONNX="${2:-$ONNX_DIR/mobile_sam_decoder.onnx}"
ENC_MNN="${3:-$DEPLOY_DIR/mobile_sam_encoder.mnn}"
DEC_MNN="${4:-$DEPLOY_DIR/mobile_sam_decoder.mnn}"

if [[ ! -f "$MNN_BUILD/MNNConvert" ]]; then
    echo "未找到 MNNConvert，请先运行 scripts/build/build_mnn_x86.sh" >&2
    exit 1
fi

if [[ ! -f "$ENC_ONNX" || ! -f "$DEC_ONNX" ]]; then
    echo "未找到 ONNX，请先运行 scripts/mobile_sam/download_models.sh" >&2
    exit 1
fi

mkdir -p "$DEPLOY_DIR"

echo "encoder ONNX -> MNN"
"$MNN_BUILD/MNNConvert" -f ONNX --modelFile "$ENC_ONNX" --MNNModel "$ENC_MNN" --bizCode biz --optimizeLevel 2

echo "decoder ONNX -> MNN"
"$MNN_BUILD/MNNConvert" -f ONNX --modelFile "$DEC_ONNX" --MNNModel "$DEC_MNN" --bizCode biz --optimizeLevel 2

echo "完成:"
ls -lh "$ENC_MNN" "$DEC_MNN"
