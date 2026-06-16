#!/usr/bin/env bash
# rtmo-t-end2end.onnx -> MNN（一键）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
END2END="${1:-$ROOT/models/rtmo/intermediate/rtmo-t-end2end.onnx}"

if [[ ! -f "$END2END" ]]; then
    echo "请先把 end2end ONNX 放到:" >&2
    echo "  $ROOT/models/rtmo/intermediate/rtmo-t-end2end.onnx" >&2
    exit 1
fi

if [[ ! -f "$ROOT/3rdparty/mnn_x86/build/MNNConvert" ]]; then
    echo "先编译 MNN: scripts/build/build_mnn_x86.sh" >&2
    exit 1
fi

bash "$ROOT/scripts/rtmo/convert_rtmo_end2end_pnnx.sh" "$END2END"
bash "$ROOT/scripts/rtmo/convert_rtmo_backbone_mnn.sh"

echo ""
echo "完成，部署文件:"
echo "  models/rtmo/deploy/rtmo-t-backbone.mnn"
echo "  models/rtmo/deploy/rtmo_dcc_weights.bin"
