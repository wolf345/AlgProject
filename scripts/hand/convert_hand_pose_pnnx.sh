#!/usr/bin/env bash
# MMPose RTMPose hand (256x256) ONNX -> ncnn（pnnx）
# 用法: ./convert_hand_pose_pnnx.sh [m|s] [onnx_path]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/hand}"
INTERMEDIATE_DIR="${INTERMEDIATE_DIR:-$MODEL_DIR/intermediate}"
mkdir -p "$MODEL_DIR" "$INTERMEDIATE_DIR"

VARIANT="${1:-m}"
if [[ "$VARIANT" == "m" || "$VARIANT" == "s" ]]; then
    shift || true
else
    VARIANT="m"
fi

BASE_NAME="hand-pose-${VARIANT}"
INPUT_SHAPE="${INPUT_SHAPE:-[1,3,256,256]}"
CONDA_ENV="${CONDA_ENV:-hand}"
FP16="${FP16:-0}"
OPTLEVEL="${OPTLEVEL:-2}"
RUN_OPTIMIZE="${RUN_OPTIMIZE:-1}"

if [[ "$VARIANT" == "m" ]]; then
    ONNX_ZIP_NAME="rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip"
    ONNX_ZIP_URL="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/${ONNX_ZIP_NAME}"
    ONNX_NAME="${ONNX_NAME:-end2end.onnx}"
else
    ONNX_ZIP_NAME=""
    ONNX_ZIP_URL=""
    ONNX_NAME="${ONNX_NAME:-end2end.onnx}"
fi

ONNX_PATH="${1:-$INTERMEDIATE_DIR/${BASE_NAME}.sim.onnx}"

echo "[0/5] 准备 ONNX (variant=$VARIANT) ..."
if [[ ! -f "$ONNX_PATH" ]]; then
    if [[ "$VARIANT" == "m" ]]; then
        ZIP_PATH="$INTERMEDIATE_DIR/$ONNX_ZIP_NAME"
        if [[ ! -f "$ZIP_PATH" ]]; then
            echo "  下载 OpenMMLab ONNX SDK ..."
            curl -L --retry 3 -o "$ZIP_PATH" "$ONNX_ZIP_URL"
        fi
        unzip -o "$ZIP_PATH" -d "$INTERMEDIATE_DIR"
        if [[ ! -f "$ONNX_PATH" ]]; then
            FOUND="$(find "$INTERMEDIATE_DIR" -name 'end2end.onnx' | head -n1 || true)"
            if [[ -n "$FOUND" ]]; then
                cp -f "$FOUND" "$ONNX_PATH"
            else
                echo "解压后未找到 end2end.onnx" >&2
                exit 1
            fi
        fi
    else
        echo "未找到 s 模型 ONNX: $ONNX_PATH" >&2
        echo "请先运行: ./scripts/hand/export_hand_pose_onnx.sh s [checkpoint.pth]" >&2
        exit 1
    fi
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "未找到 conda，请先安装 Anaconda/Miniconda" >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

if ! command -v pnnx >/dev/null 2>&1; then
    echo "conda 环境 [$CONDA_ENV] 中未找到 pnnx，请执行: pip install pnnx" >&2
    exit 1
fi

echo "  ONNX:        $ONNX_PATH"
echo "  inputshape:  $INPUT_SHAPE"

echo "[1/5] onnxsim（可选） ..."
SIM_ONNX="$INTERMEDIATE_DIR/${BASE_NAME}.sim.onnx"
python - "$ONNX_PATH" "$SIM_ONNX" <<'PY'
import sys
try:
    import onnx, onnxsim
except ImportError:
    import shutil
    shutil.copy2(sys.argv[1], sys.argv[2])
    print('  跳过 onnxsim（未安装 onnx/onnxsim），直接复制 ONNX')
    raise SystemExit(0)
src, dst = sys.argv[1], sys.argv[2]
m, ok = onnxsim.simplify(onnx.load(src))
if not ok:
    raise SystemExit('onnxsim failed')
onnx.save(m, dst)
print('  ->', dst)
PY

echo "[2/5] pnnx 转换 ..."
PNNX_INPUT="$(basename "$SIM_ONNX")"
(cd "$INTERMEDIATE_DIR" && pnnx "$PNNX_INPUT" "inputshape=$INPUT_SHAPE" "fp16=$FP16" "optlevel=$OPTLEVEL")

NCNN_PARAM="$INTERMEDIATE_DIR/${BASE_NAME}.sim.ncnn.param"
NCNN_BIN="$INTERMEDIATE_DIR/${BASE_NAME}.sim.ncnn.bin"
if [[ ! -f "$NCNN_PARAM" ]]; then
    ALT_BASE="$(basename "$SIM_ONNX" .onnx)"
    NCNN_PARAM="$INTERMEDIATE_DIR/${ALT_BASE}.ncnn.param"
    NCNN_BIN="$INTERMEDIATE_DIR/${ALT_BASE}.ncnn.bin"
fi
if [[ ! -f "$NCNN_PARAM" || ! -f "$NCNN_BIN" ]]; then
    NCNN_PARAM="$(find "$INTERMEDIATE_DIR" -name '*.ncnn.param' | head -n1 || true)"
    NCNN_BIN="${NCNN_PARAM%.param}.bin"
fi
if [[ ! -f "$NCNN_PARAM" || ! -f "$NCNN_BIN" ]]; then
    echo "pnnx 未生成 ncnn 产物" >&2
    exit 1
fi

echo "[3/5] 重命名 blob（in0 / out0 / out1） ..."
head -n 5 "$NCNN_PARAM"

echo "[4/5] ncnnoptimize ..."
OPT_PARAM="$MODEL_DIR/${BASE_NAME}-opt.param"
OPT_BIN="$MODEL_DIR/${BASE_NAME}-opt.bin"
if [[ "$RUN_OPTIMIZE" == "1" ]] && command -v ncnnoptimize >/dev/null 2>&1; then
    ncnnoptimize "$NCNN_PARAM" "$NCNN_BIN" "$OPT_PARAM" "$OPT_BIN" 0
else
    cp -f "$NCNN_PARAM" "$OPT_PARAM"
    cp -f "$NCNN_BIN" "$OPT_BIN"
    echo "  未找到 ncnnoptimize，已复制未优化版本"
fi

echo "[5/5] 完成"
ls -lh "$OPT_PARAM" "$OPT_BIN"

cat <<EOF

部署文件:
  $OPT_PARAM
  $OPT_BIN

C++ 推理:
  HandPoseDetectAPI api;
  api.load(HandPoseModelVariant::${VARIANT^^}, false);
  输入 blob: in0   (256x256 BGR)
  输出 blob: out0 (simcc_x), out1 (simcc_y)

编译 demo:
  cd build_person && make -j hand_pose_main
  ./scripts/hand/test_hand_pose.sh <图片> [输出目录] ${VARIANT}
EOF
