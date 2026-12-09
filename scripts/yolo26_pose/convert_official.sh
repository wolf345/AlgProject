#!/usr/bin/env bash
# =============================================================================
# YOLO26-Pose 官方 NCNN 转换（Ultralytics export format=ncnn）
# =============================================================================
#
# 用法:
#   bash scripts/yolo26_pose/convert_official.sh
#   MODEL_TAG=yolo26s-pose IMGSZ=640 bash scripts/yolo26_pose/convert_official.sh
#
# 依赖:
#   conda 环境 hand（或 CONDA_ENV 指定）
#   pip install -U ultralytics ncnn
#
# 说明:
#   YOLO26 原生为 end2end 输出 (1,300,57)，NCNN 不支持 topk 等算子，
#   Ultralytics 会自动回退 one-to-many head，输出单 blob out0 (56 x 8400)。
#   bbox / score / keypoints 已在图中解码，C++ 侧只需阈值过滤 + NMS。
#
# 环境变量:
#   CONDA_ENV      默认 hand
#   MODEL_TAG      默认 yolo26n-pose
#   IMGSZ          默认 640
#   RUN_OPTIMIZE   默认 1（ncnnoptimize）
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_DIR="$ROOT/models/yolo26_pose"
INTER="$MODEL_DIR/intermediate"
DEPLOY="$MODEL_DIR/deploy"
MANIFEST_DIR="$MODEL_DIR/manifest"

STEP01="$INTER/step01_official_pt"
STEP02="$INTER/step02_ncnn"

CONDA_ENV="${CONDA_ENV:-hand}"
MODEL_TAG="${MODEL_TAG:-yolo26n-pose}"
IMGSZ="${IMGSZ:-640}"
RUN_OPTIMIZE="${RUN_OPTIMIZE:-1}"

mkdir -p "$STEP01" "$STEP02" "$DEPLOY" "$MANIFEST_DIR"

if ! command -v conda >/dev/null 2>&1; then
    echo "未找到 conda，请先安装或设置 CONDA_ENV 对应环境（需 ultralytics ncnn）" >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "缺少命令: $1（conda env=$CONDA_ENV）" >&2
        echo "  pip install -U ultralytics ncnn" >&2
        exit 1
    fi
}
need_cmd yolo

echo "========================================"
echo " YOLO26-Pose 官方 NCNN 转换"
echo " MODEL_TAG=$MODEL_TAG  IMGSZ=$IMGSZ  CONDA_ENV=$CONDA_ENV"
echo "========================================"

# ---------------------------------------------------------------------------
# Step 01: Ultralytics 官方权重
# ---------------------------------------------------------------------------
echo
echo "[step01] Ultralytics 官方 .pt ..."
cd "$STEP01"
PT="$STEP01/${MODEL_TAG}.pt"
if [[ ! -f "$PT" ]]; then
    python3 - <<PY
import os
from pathlib import Path
from ultralytics import YOLO

os.chdir("${STEP01}")
tag = "${MODEL_TAG}"
out = Path("${PT}")
YOLO(f"{tag}.pt")
src = Path(f"{tag}.pt")
if not src.is_file():
    raise SystemExit(f"download failed: {src}")
if src.resolve() != out.resolve():
    src.replace(out)
print("official pt:", out, "size:", out.stat().st_size)
PY
else
    echo "  已存在: $PT"
fi

python3 - <<PY > "$STEP01/${MODEL_TAG}.meta.txt"
from ultralytics import YOLO
from pathlib import Path
import os
os.chdir("${STEP01}")
m = YOLO("${PT}")
print("model_tag: ${MODEL_TAG}")
print("task:", getattr(m, "task", "pose"))
print("ckpt_path:", getattr(m, "ckpt_path", "${PT}"))
print("pt_size:", Path("${PT}").stat().st_size)
PY

# ---------------------------------------------------------------------------
# Step 02: 官方 export ncnn
# ---------------------------------------------------------------------------
echo
echo "[step02] yolo export format=ncnn ..."
cd "$STEP02"
NCNN_DIR="$STEP02/${MODEL_TAG}_ncnn_model"
if [[ ! -d "$NCNN_DIR" ]]; then
    yolo export model="$PT" format=ncnn imgsz="$IMGSZ"
    FOUND="$(find "$STEP01" "$STEP02" -maxdepth 1 -type d -name '*_ncnn_model' | head -1)"
    if [[ -n "$FOUND" && "$FOUND" != "$NCNN_DIR" ]]; then
        rm -rf "$NCNN_DIR"
        mv -f "$FOUND" "$NCNN_DIR"
    fi
    if [[ ! -d "$NCNN_DIR" ]]; then
        echo "未找到 NCNN 模型目录" >&2
        ls -la "$STEP01" "$STEP02" >&2
        exit 1
    fi
else
    echo "  已存在: $NCNN_DIR"
fi

NCNN_PARAM="$(find "$NCNN_DIR" -maxdepth 1 -name '*.ncnn.param' | head -1)"
NCNN_BIN="$(find "$NCNN_DIR" -maxdepth 1 -name '*.ncnn.bin' | head -1)"
if [[ ! -f "$NCNN_PARAM" || ! -f "$NCNN_BIN" ]]; then
    echo "step02 未生成 ncnn param/bin" >&2
    ls -la "$NCNN_DIR" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Deploy + 可选 optimize
# ---------------------------------------------------------------------------
echo
echo "[deploy] 复制到 deploy/ ..."
DEPLOY_PARAM="$DEPLOY/${MODEL_TAG}.ncnn.param"
DEPLOY_BIN="$DEPLOY/${MODEL_TAG}.ncnn.bin"
cp -f "$NCNN_PARAM" "$DEPLOY_PARAM"
cp -f "$NCNN_BIN" "$DEPLOY_BIN"

if [[ "$RUN_OPTIMIZE" == "1" ]] && command -v ncnnoptimize >/dev/null 2>&1; then
    echo "[deploy] ncnnoptimize ..."
    ncnnoptimize "$DEPLOY_PARAM" "$DEPLOY_BIN" \
        "$DEPLOY/${MODEL_TAG}-opt.ncnn.param" \
        "$DEPLOY/${MODEL_TAG}-opt.ncnn.bin" 0
elif [[ "$RUN_OPTIMIZE" == "1" ]]; then
    echo "[deploy] 未找到 ncnnoptimize，跳过优化"
fi

# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
MANIFEST="$MANIFEST_DIR/${MODEL_TAG}_$(date +%Y%m%d_%H%M%S).json"
python3 "$MODEL_DIR/write_manifest.py" \
    --root "$MODEL_DIR" \
    --model-tag "$MODEL_TAG" \
    --output "$MANIFEST"
ln -sfn "$(basename "$MANIFEST")" "$MANIFEST_DIR/latest.json"

echo
echo "========================================"
echo " 完成"
echo " deploy: $DEPLOY_PARAM"
echo "         $DEPLOY_BIN"
echo " manifest: $MANIFEST"
echo "========================================"
ls -lh "$DEPLOY"/${MODEL_TAG}*.ncnn.* 2>/dev/null || ls -lh "$DEPLOY"/*
