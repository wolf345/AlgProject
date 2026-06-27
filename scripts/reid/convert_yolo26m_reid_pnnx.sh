#!/usr/bin/env bash
# yolo26m-reid.onnx -> ncnn（pnnx）
#
# 用法:
#   ./scripts/reid/convert_yolo26m_reid_pnnx.sh [onnx_path]
#
# 默认输入: models/reid/yolo26m-reid.onnx
# 默认输出: models/reid/yolo26m-reid-opt.param/.bin
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/reid}"
INTERMEDIATE_DIR="${INTERMEDIATE_DIR:-$MODEL_DIR/intermediate}"
mkdir -p "$MODEL_DIR" "$INTERMEDIATE_DIR"

ONNX_PATH="${1:-$MODEL_DIR/yolo26m-reid.onnx}"
BASE_NAME="yolo26m-reid"
INPUT_SHAPE="${INPUT_SHAPE:-[1,3,448,448]}"
CONDA_ENV="${CONDA_ENV:-hand}"
FP16="${FP16:-0}"
OPTLEVEL="${OPTLEVEL:-2}"
RUN_OPTIMIZE="${RUN_OPTIMIZE:-1}"

if [[ ! -f "$ONNX_PATH" ]]; then
    echo "未找到 ONNX: $ONNX_PATH" >&2
    echo "请将 Ultralytics 导出的 yolo26m-reid.onnx 放到 models/reid/" >&2
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "未找到 conda" >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

if ! command -v pnnx >/dev/null 2>&1; then
    echo "conda 环境 [$CONDA_ENV] 中未找到 pnnx: pip install pnnx" >&2
    exit 1
fi

echo "[1/6] 准备 ONNX ..."
SIM_ONNX="$INTERMEDIATE_DIR/${BASE_NAME}.sim.onnx"
python3 - "$ONNX_PATH" "$SIM_ONNX" <<'PY'
import sys
import shutil
src, dst = sys.argv[1], sys.argv[2]
try:
    import onnx
    import onnxsim
    model = onnx.load(src)
    model.ir_version = min(model.ir_version, 8)
    simplified, ok = onnxsim.simplify(model, check_n=0)
    if ok:
        onnx.save(simplified, dst)
        print('  onnxsim ->', dst)
    else:
        shutil.copy2(src, dst)
        print('  onnxsim failed, copy raw onnx')
except Exception as exc:
    shutil.copy2(src, dst)
    print('  skip onnxsim:', exc)
PY

echo "[2/6] pnnx 转换 inputshape=$INPUT_SHAPE ..."
PNNX_INPUT="$(basename "$SIM_ONNX")"
(cd "$INTERMEDIATE_DIR" && pnnx "$PNNX_INPUT" "inputshape=$INPUT_SHAPE" "fp16=$FP16" "optlevel=$OPTLEVEL")

PNNX_STEM="${PNNX_INPUT//./_}"
PNNX_STEM="${PNNX_STEM//-/_}"
NCNN_PARAM="$INTERMEDIATE_DIR/${PNNX_STEM}.ncnn.param"
NCNN_BIN="$INTERMEDIATE_DIR/${PNNX_STEM}.ncnn.bin"

if [[ ! -f "$NCNN_PARAM" ]]; then
    NCNN_PARAM="$(find "$INTERMEDIATE_DIR" -name '*.ncnn.param' | head -n1 || true)"
    NCNN_BIN="${NCNN_PARAM%.param}.bin"
fi
if [[ ! -f "$NCNN_PARAM" || ! -f "$NCNN_BIN" ]]; then
    echo "pnnx 未生成 ncnn 产物" >&2
    exit 1
fi

echo "[3/6] 修复 pnnx 不兼容层 (GlobalMaxPool / ReduceL2) ..."
FIXED_PARAM="$INTERMEDIATE_DIR/${PNNX_STEM}.ncnn.fixed.param"
python3 "$ROOT/scripts/reid/fix_yolo26m_reid_param.py" "$NCNN_PARAM" "$FIXED_PARAM"
cp -f "$FIXED_PARAM" "$NCNN_PARAM"

echo "[4/6] ncnn blob 检查 ..."
head -n 3 "$NCNN_PARAM"
grep -E '^(Input|InnerProduct).*out0' "$NCNN_PARAM" | tail -3 || true

echo "[5/6] ncnnoptimize ..."
OPT_PARAM="$MODEL_DIR/${BASE_NAME}-opt.param"
OPT_BIN="$MODEL_DIR/${BASE_NAME}-opt.bin"
if [[ "$RUN_OPTIMIZE" == "1" ]] && command -v ncnnoptimize >/dev/null 2>&1; then
    ncnnoptimize "$NCNN_PARAM" "$NCNN_BIN" "$OPT_PARAM" "$OPT_BIN" 0
else
    cp -f "$NCNN_PARAM" "$OPT_PARAM"
    cp -f "$NCNN_BIN" "$OPT_BIN"
    echo "  未找到 ncnnoptimize，已复制未优化版本"
fi

echo "[6/6] 完成"
ls -lh "$OPT_PARAM" "$OPT_BIN"

cat <<EOF

部署文件:
  $OPT_PARAM
  $OPT_BIN

C++ 推理:
  ReidAPI api; api.load(false);
  输入 blob: in0   (448x448 BGR, /255)
  输出 blob: out0  (512 维 L2 归一化 embedding)

验证:
  python3 scripts/reid/verify_yolo26m_reid_onnx_ncnn.py

编译 demo:
  cd build_person && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j reid_main reid_api
  ./scripts/reid/test_reid.sh <图片>
EOF
