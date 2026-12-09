#!/usr/bin/env bash
# =============================================================================
# YOLO11-Pose 官方完整转换流程（Ultralytics -> TorchScript -> pnnx -> ncnn）
# =============================================================================
#
# 完整文档:
#   models/yolo11_pose/README.md
#   scripts/yolo11_pose/README.md
#   docs/yolo11_pose/README_official_convert.md
#
# 用法:
#   bash scripts/yolo11_pose/convert_official.sh
#   MODEL_TAG=yolo11s-pose IMGSZ=640 bash scripts/yolo11_pose/convert_official.sh
#
# 依赖:
#   conda 环境 hand（或 CONDA_ENV 指定）
#   pip install -U ultralytics pnnx ncnn
#
# 流程:
#   step01  YOLO("yolo11n-pose.pt")           -> intermediate/step01_official_pt/
#   step02  yolo export format=torchscript    -> intermediate/step02_torchscript/
#   step03  pnnx *.torchscript（静态）        -> intermediate/step03_pnnx_static/
#   step04  patch_pnnx_pose.py                -> intermediate/step04_pnnx_patched/
#   step05  export_patched_torchscript.py     -> intermediate/step05_torchscript_dyn/
#   step06  pnnx *.pt inputshape=...（动态）  -> intermediate/step06_ncnn/
#   deploy  cp -> deploy/ + 可选 ncnnoptimize
#   manifest write_manifest.py -> manifest/latest.json
#
# 环境变量:
#   CONDA_ENV      默认 hand
#   MODEL_TAG      默认 yolo11n-pose
#   IMGSZ          默认 640
#   RUN_OPTIMIZE   默认 1（ncnnoptimize）
#
# 参考:
#   https://docs.ultralytics.com/integrations/ncnn/
#   https://github.com/nihui/ncnn-android-yolo11#guidelines-for-converting-yolo11-models
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_DIR="$ROOT/models/yolo11_pose"
INTER="$MODEL_DIR/intermediate"
DEPLOY="$MODEL_DIR/deploy"
MANIFEST_DIR="$MODEL_DIR/manifest"

STEP01="$INTER/step01_official_pt"
STEP02="$INTER/step02_torchscript"
STEP03="$INTER/step03_pnnx_static"
STEP04="$INTER/step04_pnnx_patched"
STEP05="$INTER/step05_torchscript_dyn"
STEP06="$INTER/step06_ncnn"

CONDA_ENV="${CONDA_ENV:-hand}"
MODEL_TAG="${MODEL_TAG:-yolo11n-pose}"
IMGSZ="${IMGSZ:-640}"
INPUT_SHAPE="${INPUT_SHAPE:-[1,3,${IMGSZ},${IMGSZ}]}"
INPUT_SHAPE2="${INPUT_SHAPE2:-[1,3,$((IMGSZ / 2)),$((IMGSZ / 2))]}"
RUN_OPTIMIZE="${RUN_OPTIMIZE:-1}"

# yolo11n-pose -> yolo11n_pose
PNNX_STEM="${MODEL_TAG//-/_}"
PNNX_PY="$PNNX_STEM"_pnnx.py

mkdir -p "$STEP01" "$STEP02" "$STEP03" "$STEP04" "$STEP05" "$STEP06" "$DEPLOY" "$MANIFEST_DIR"

if ! command -v conda >/dev/null 2>&1; then
    echo "未找到 conda，请先安装或设置 CONDA_ENV 对应环境（需 ultralytics pnnx）" >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "缺少命令: $1（conda env=$CONDA_ENV）" >&2
        echo "  pip install -U ultralytics pnnx ncnn" >&2
        exit 1
    fi
}
need_cmd yolo
need_cmd pnnx
need_cmd python3

echo "========================================"
echo " YOLO11-Pose 官方转换"
echo " MODEL_TAG=$MODEL_TAG  IMGSZ=$IMGSZ  CONDA_ENV=$CONDA_ENV"
echo "========================================"

# ---------------------------------------------------------------------------
# Step 01: Ultralytics 官方权重（自动从 assets 下载）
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
YOLO(f"{tag}.pt")  # Ultralytics 官方 assets 下载到 cwd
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
print("official_url: https://github.com/ultralytics/assets/releases/download/v8.4.0/${MODEL_TAG}.pt")
print("task:", getattr(m, "task", "pose"))
print("ckpt_path:", getattr(m, "ckpt_path", "${PT}"))
print("pt_size:", Path("${PT}").stat().st_size)
PY

# ---------------------------------------------------------------------------
# Step 02: 官方 export torchscript
# ---------------------------------------------------------------------------
echo
echo "[step02] yolo export format=torchscript ..."
cd "$STEP02"
TS="$STEP02/${MODEL_TAG}.torchscript"
if [[ ! -f "$TS" ]]; then
    yolo export model="$PT" format=torchscript imgsz="$IMGSZ"
    # ultralytics 默认输出在 pt 同目录
    SRC_TS="$STEP01/${MODEL_TAG}.torchscript"
    if [[ -f "$SRC_TS" ]]; then
        cp -f "$SRC_TS" "$TS"
    elif [[ -f "${MODEL_TAG}.torchscript" ]]; then
        cp -f "${MODEL_TAG}.torchscript" "$TS"
    else
        FOUND="$(find "$STEP01" "$STEP02" -maxdepth 1 -name '*.torchscript' | head -1)"
        [[ -n "$FOUND" ]] && cp -f "$FOUND" "$TS"
    fi
    if [[ ! -f "$TS" ]]; then
        echo "未找到 torchscript 输出" >&2
        exit 1
    fi
else
    echo "  已存在: $TS"
fi

# ---------------------------------------------------------------------------
# Step 03: pnnx 静态 shape 初次转换
# ---------------------------------------------------------------------------
echo
echo "[step03] pnnx 静态转换 ..."
cd "$STEP03"
if [[ ! -f "$STEP03/$PNNX_PY" ]]; then
    cp -f "$TS" "$STEP03/"
    pnnx "$STEP03/${MODEL_TAG}.torchscript"
    # pnnx 产物落在 cwd
    for f in "$PNNX_PY" "${PNNX_STEM}.pnnx.param" "${PNNX_STEM}.pnnx.bin" \
             "${PNNX_STEM}.pnnx.onnx" "${PNNX_STEM}.ncnn.param" "${PNNX_STEM}.ncnn.bin"; do
        [[ -f "$f" ]] && mv -f "$f" "$STEP03/" 2>/dev/null || true
    done
    # 有时文件名带 .torchscript 前缀
    for f in *_pnnx.py *.pnnx.*; do
        [[ -f "$f" ]] && mv -f "$f" "$STEP03/" 2>/dev/null || true
    done
fi

PNNX_PY_PATH="$(find "$STEP03" -maxdepth 1 -name '*_pose_pnnx.py' -o -name '*_pnnx.py' | head -1)"
if [[ -z "$PNNX_PY_PATH" || ! -f "$PNNX_PY_PATH" ]]; then
    echo "step03 未生成 pnnx.py: $STEP03" >&2
    ls -la "$STEP03" >&2
    exit 1
fi
echo "  pnnx.py: $PNNX_PY_PATH"

# ---------------------------------------------------------------------------
# Step 04: patch pnnx.py（保留 orig + patched）
# ---------------------------------------------------------------------------
echo
echo "[step04] patch pnnx.py ..."
cd "$STEP04"
cp -f "$PNNX_PY_PATH" "$STEP04/"
PATCH_SRC="$STEP04/$(basename "$PNNX_PY_PATH")"
PATCH_DST="$STEP04/${PNNX_STEM}_pnnx_patched.py"
PATCH_LOG="$STEP04/patch.log"

python3 "$MODEL_DIR/patch_pnnx_pose.py" "$PATCH_SRC" \
    --output "$PATCH_DST" \
    --log "$PATCH_LOG"

# ---------------------------------------------------------------------------
# Step 05: 重新导出动态 torchscript
# ---------------------------------------------------------------------------
echo
echo "[step05] 导出 patched torchscript ..."
cd "$STEP05"
PT_DYN="$STEP05/${PNNX_STEM}_pnnx_patched.pt"
if [[ ! -f "$PT_DYN" ]]; then
    OUT_PT="$(python3 "$MODEL_DIR/export_patched_torchscript.py" "$PATCH_DST" --output-dir "$STEP05")"
    if [[ "$OUT_PT" != "$PT_DYN" ]]; then
        cp -f "$OUT_PT" "$PT_DYN"
    fi
fi
echo "  pt: $PT_DYN"

# ---------------------------------------------------------------------------
# Step 06: pnnx 动态 shape -> ncnn
# ---------------------------------------------------------------------------
echo
echo "[step06] pnnx 动态 shape -> ncnn ..."
cd "$STEP06"
NCNN_PARAM="$STEP06/${PNNX_STEM}_pnnx_patched.ncnn.param"
NCNN_BIN="$STEP06/${PNNX_STEM}_pnnx_patched.ncnn.bin"

if [[ ! -f "$NCNN_PARAM" ]]; then
    cp -f "$PT_DYN" "$STEP06/"
    PT_LOCAL="$STEP06/$(basename "$PT_DYN")"
    pnnx "$PT_LOCAL" \
        inputshape="$INPUT_SHAPE" \
        inputshape2="$INPUT_SHAPE2"

    FOUND_PARAM="$(find "$STEP06" -maxdepth 1 -name '*.ncnn.param' | head -1)"
    if [[ -n "$FOUND_PARAM" ]]; then
        NCNN_PARAM="$FOUND_PARAM"
        NCNN_BIN="${FOUND_PARAM%.ncnn.param}.ncnn.bin"
    fi
fi

if [[ ! -f "$NCNN_PARAM" ]]; then
    NCNN_PARAM="$(find "$STEP06" -maxdepth 1 -name '*.ncnn.param' | head -1)"
    NCNN_BIN="$(find "$STEP06" -maxdepth 1 -name '*.ncnn.bin' | head -1)"
fi

if [[ ! -f "$NCNN_PARAM" || ! -f "$NCNN_BIN" ]]; then
    echo "step06 未生成 ncnn 模型" >&2
    ls -la "$STEP06" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Deploy + 可选 optimize
# ---------------------------------------------------------------------------
echo
echo "[deploy] 复制到 deploy/ ..."
DEPLOY_PARAM="$DEPLOY/yolo11n-pose.ncnn.param"
DEPLOY_BIN="$DEPLOY/yolo11n-pose.ncnn.bin"
cp -f "$NCNN_PARAM" "$DEPLOY_PARAM"
cp -f "$NCNN_BIN" "$DEPLOY_BIN"

if [[ "$RUN_OPTIMIZE" == "1" ]] && command -v ncnnoptimize >/dev/null 2>&1; then
    echo "[deploy] ncnnoptimize ..."
    ncnnoptimize "$DEPLOY_PARAM" "$DEPLOY_BIN" \
        "$DEPLOY/yolo11n-pose-opt.ncnn.param" \
        "$DEPLOY/yolo11n-pose-opt.ncnn.bin" 0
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
echo " intermediate: $INTER"
echo "========================================"
ls -lh "$DEPLOY"/yolo11n-pose*.ncnn.* 2>/dev/null || ls -lh "$DEPLOY"/*
