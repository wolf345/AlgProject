#!/usr/bin/env bash
# RTMO backbone ONNX -> MNN（与 ORT 数值对齐的原始 backbone）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RTMO_DIR="${RTMO_DIR:-$ROOT/models/rtmo}"
DEPLOY_DIR="${DEPLOY_DIR:-$RTMO_DIR/deploy}"
INTERMEDIATE_DIR="${INTERMEDIATE_DIR:-$RTMO_DIR/intermediate}"
mkdir -p "$DEPLOY_DIR" "$INTERMEDIATE_DIR"
MNN_BUILD="${MNN_BUILD:-$ROOT/3rdparty/mnn_x86/build}"
ONNX_SRC="${1:-$DEPLOY_DIR/rtmo-t-backbone.onnx}"
ONNX_MNN="${2:-$INTERMEDIATE_DIR/rtmo-t-backbone-mnn.onnx}"
MNN_OUT="${3:-$DEPLOY_DIR/rtmo-t-backbone.mnn}"

if [[ ! -f "$MNN_BUILD/MNNConvert" ]]; then
    echo "未找到 MNNConvert，请先运行 scripts/build/build_mnn_x86.sh" >&2
    exit 1
fi

if [[ ! -f "$ONNX_SRC" ]]; then
    echo "未找到 ONNX: $ONNX_SRC" >&2
    cat >&2 <<'EOF'
rtmo-t-backbone.onnx 不能单独下载，需先从 end2end 导出：

  cd AlgProject
  # 0) 若无 MNNConvert
  scripts/build/build_mnn_x86.sh

  # 1) 生成 deploy/rtmo-t-backbone.onnx + rtmo_dcc_weights.bin
  #    输入默认: models/rtmo/intermediate/rtmo-t-end2end.onnx
  scripts/rtmo/convert_rtmo_end2end_pnnx.sh

  # 2) backbone ONNX -> MNN
  scripts/rtmo/convert_rtmo_backbone_mnn.sh

也可指定已有 backbone：scripts/rtmo/convert_rtmo_backbone_mnn.sh /path/to/rtmo-t-backbone.onnx
EOF
    exit 1
fi

echo "修复 Resize roi -> $ONNX_MNN"
python3 "$RTMO_DIR/fix_rtmo_onnx_for_mnn.py" \
    --src "$ONNX_SRC" \
    --dst "$ONNX_MNN"
mkdir -p "$(dirname "$ONNX_MNN")"

echo "ONNX -> MNN (optimizeLevel=2, 含 subgraph)"
echo "  输入: $ONNX_MNN"
echo "  输出: $MNN_OUT"
"$MNN_BUILD/MNNConvert" -f ONNX --modelFile "$ONNX_MNN" --MNNModel "$MNN_OUT" --bizCode biz --optimizeLevel 2

cat <<EOF

完成。

部署文件:
  $MNN_OUT
  $DEPLOY_DIR/rtmo_dcc_weights.bin

PC 测试:
  scripts/rtmo/test_rtmo_mnn.sh <image> [out.jpg]
EOF

ls -lh "$MNN_OUT"
