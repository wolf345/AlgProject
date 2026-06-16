#!/usr/bin/env bash
# rtmo end2end.onnx -> ncnn（拆分后处理）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RTMO_DIR="${RTMO_DIR:-$ROOT/models/rtmo}"
DEPLOY_DIR="${DEPLOY_DIR:-$RTMO_DIR/deploy}"
INTERMEDIATE_DIR="${INTERMEDIATE_DIR:-$RTMO_DIR/intermediate}"
mkdir -p "$DEPLOY_DIR" "$INTERMEDIATE_DIR"
ONNX_PATH="${1:-$INTERMEDIATE_DIR/rtmo-t-end2end.onnx}"
CONDA_ENV="${CONDA_ENV:-hand}"
INPUT_SHAPE="${INPUT_SHAPE:-[1,3,416,416]}"
FP16="${FP16:-0}"
OPTLEVEL="${OPTLEVEL:-2}"

if [[ ! -f "$ONNX_PATH" ]]; then
    echo "未找到 ONNX: $ONNX_PATH" >&2
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "未找到 conda" >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

cd "$RTMO_DIR"
BASE="$(basename "$ONNX_PATH" .onnx)"
SIM_ONNX="$INTERMEDIATE_DIR/${BASE}.sim.onnx"

echo "[1/5] onnxsim ..."
python - "$ONNX_PATH" "$SIM_ONNX" <<'PY'
import onnx, onnxsim, sys
src, dst = sys.argv[1], sys.argv[2]
m, ok = onnxsim.simplify(onnx.load(src))
if not ok:
    raise SystemExit('onnxsim failed')
onnx.save(m, dst)
print('  ->', dst)
PY

echo "[2/5] pnnx end2end（生成 sim_pnnx.py + sim.ncnn） ..."
SIM_PNNX_PY="$INTERMEDIATE_DIR/rtmo_t_end2end.sim_pnnx.py"
SIM_NCNN_PARAM="$INTERMEDIATE_DIR/rtmo_t_end2end.sim.ncnn.param"
SIM_NCNN_BIN="$INTERMEDIATE_DIR/rtmo_t_end2end.sim.ncnn.bin"
if [[ ! -f "$SIM_PNNX_PY" || ! -f "$SIM_NCNN_PARAM" ]]; then
    (cd "$INTERMEDIATE_DIR" && pnnx "$(basename "$SIM_ONNX")" "inputshape=$INPUT_SHAPE" "fp16=$FP16" "optlevel=$OPTLEVEL")
fi
# 兼容：pnnx 脚本落在 rtmo/ 的旧路径（已归档，一般不再使用）
if [[ ! -f "$SIM_PNNX_PY" && -f "$RTMO_DIR/archive/scripts/rtmo_t_end2end.sim_pnnx.py" ]]; then
    SIM_PNNX_PY="$RTMO_DIR/archive/scripts/rtmo_t_end2end.sim_pnnx.py"
fi
SIM_PNNX_BIN="$INTERMEDIATE_DIR/rtmo_t_end2end.sim.pnnx.bin"
if [[ ! -f "$SIM_PNNX_BIN" && -f "$RTMO_DIR/archive/artifacts/rtmo_t_end2end.sim.pnnx.bin" ]]; then
    SIM_PNNX_BIN="$RTMO_DIR/archive/artifacts/rtmo_t_end2end.sim.pnnx.bin"
fi

echo "[3/5] 导出 backbone ncnn（pnnx 独立图，非 param 截断） ..."
python export_rtmo_backbone_ncnn.py \
    --sim-pnnx-py "$SIM_PNNX_PY" \
    --pnnx-bin "$SIM_PNNX_BIN" \
    --ncnn-param rtmo-t-backbone.ncnn.param \
    --ncnn-bin rtmo-t-backbone.ncnn.bin

echo "[4/5] 导出 DCC 后处理权重 ..."
python export_rtmo_dcc_weights.py --pnnx-bin "$SIM_PNNX_BIN"

echo "[5/5] ncnnoptimize（可选） ..."
OPT_PARAM="$DEPLOY_DIR/rtmo-t-backbone-opt.param"
OPT_BIN="$DEPLOY_DIR/rtmo-t-backbone-opt.bin"
if command -v ncnnoptimize >/dev/null 2>&1; then
    ncnnoptimize "$DEPLOY_DIR/rtmo-t-backbone.ncnn.param" "$DEPLOY_DIR/rtmo-t-backbone.ncnn.bin" \
        "$OPT_PARAM" "$OPT_BIN" 0
else
    cp -f "$DEPLOY_DIR/rtmo-t-backbone.ncnn.param" "$OPT_PARAM"
    cp -f "$DEPLOY_DIR/rtmo-t-backbone.ncnn.bin" "$OPT_BIN"
    echo "  未找到 ncnnoptimize，已复制未优化版本"
fi

cat <<EOF

完成。

部署文件:
  $OPT_PARAM
  $OPT_BIN
  $DEPLOY_DIR/rtmo_dcc_weights.bin

后处理参考: models/rtmo/rtmo_postprocess.py
C++ API: include/person_rtmo.h / person_rtmo_mnn.h
EOF

ls -lh "$OPT_PARAM" "$OPT_BIN"
