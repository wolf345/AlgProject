#!/usr/bin/env bash
# RTMPose hand -> ONNX（MMDeploy）
# 用法: ./export_hand_pose_onnx.sh [m|s] [checkpoint.pth]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MMDEPLOY_ROOT="${MMDEPLOY_ROOT:-$ROOT/../mmpose/mmdeploy}"
MMPOSE_ROOT="${MMPOSE_ROOT:-$ROOT/../mmpose}"
MODEL_DIR="$ROOT/models/hand"
INTERMEDIATE_DIR="$MODEL_DIR/intermediate"
mkdir -p "$INTERMEDIATE_DIR"

VARIANT="${1:-s}"
if [[ "$VARIANT" == "m" || "$VARIANT" == "s" ]]; then
    shift || true
else
    VARIANT="s"
fi

CONDA_ENV="${CONDA_ENV:-mmpose}"
DEMO_IMAGE="${DEMO_IMAGE:-$MMPOSE_ROOT/tests/data/coco/000000000139.jpg}"
WORK_DIR="$INTERMEDIATE_DIR/hand_pose_${VARIANT}_onnx"
OUT_ONNX="$INTERMEDIATE_DIR/hand-pose-${VARIANT}.sim.onnx"

if [[ "$VARIANT" == "m" ]]; then
    POSE_CONFIG="$MMPOSE_ROOT/projects/rtmpose/rtmpose/hand_2d_keypoint/rtmpose-m_8xb32-210e_coco-wholebody-hand-256x256.py"
    DEFAULT_CKPT="$INTERMEDIATE_DIR/rtmpose-m_simcc-hand5_256x256.pth"
    DEFAULT_CKPT_URL="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.pth"
else
    POSE_CONFIG="$ROOT/configs/hand/rtmpose-s_8xb32-210e_coco-wholebody-hand-256x256.py"
    if [[ ! -f "$POSE_CONFIG" ]]; then
        POSE_CONFIG="$MMPOSE_ROOT/projects/rtmpose/rtmpose/hand_2d_keypoint/rtmpose-s_8xb32-210e_coco-wholebody-hand-256x256.py"
    fi
    DEFAULT_CKPT="$INTERMEDIATE_DIR/rtmpose-s_simcc-hand5_256x256.pth"
    DEFAULT_CKPT_URL=""
fi

CHECKPOINT="${1:-$DEFAULT_CKPT}"

if [[ ! -f "$MMDEPLOY_ROOT/tools/deploy.py" ]]; then
    echo "未找到 MMDeploy: $MMDEPLOY_ROOT/tools/deploy.py" >&2
    exit 1
fi

if [[ ! -f "$CHECKPOINT" ]]; then
    if [[ -n "$DEFAULT_CKPT_URL" ]]; then
        echo "下载 checkpoint: $DEFAULT_CKPT_URL"
        curl -L --retry 3 -o "$CHECKPOINT" "$DEFAULT_CKPT_URL"
    else
        echo "未找到 s 模型 checkpoint: $CHECKPOINT" >&2
        echo "OpenMMLab 未发布官方 hand RTMPose-s 权重。" >&2
        echo "请先训练:" >&2
        echo "  ./scripts/hand/train_hand_pose_s.sh" >&2
        echo "或指定已训练权重:" >&2
        echo "  $0 s /path/to/rtmpose-s.pth" >&2
        exit 1
    fi
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "未找到 conda" >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

cd "$MMDEPLOY_ROOT"
python tools/deploy.py \
    configs/mmpose/pose-detection_simcc_onnxruntime_dynamic.py \
    "$POSE_CONFIG" \
    "$CHECKPOINT" \
    "$DEMO_IMAGE" \
    --work-dir "$WORK_DIR" \
    --device cpu \
    --dump-info

END2END="$(find "$WORK_DIR" -name 'end2end.onnx' | head -n1 || true)"
if [[ -z "$END2END" ]]; then
    echo "MMDeploy 未生成 end2end.onnx，请检查 $WORK_DIR" >&2
    exit 1
fi

cp -f "$END2END" "$OUT_ONNX"
echo "ONNX 已导出: $OUT_ONNX"
echo "下一步: ./scripts/hand/convert_hand_pose_pnnx.sh $VARIANT $OUT_ONNX"
