#!/usr/bin/env bash
# 训练 RTMPose-s hand（Hand5 五数据集，需自备 data/）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MMPOSE_ROOT="${MMPOSE_ROOT:-$ROOT/../mmpose}"
CONDA_ENV="${CONDA_ENV:-mmpose}"

POSE_CONFIG="$ROOT/configs/hand/rtmpose-s_8xb256-210e_hand5-256x256.py"
if [[ ! -f "$POSE_CONFIG" ]]; then
    POSE_CONFIG="$MMPOSE_ROOT/projects/rtmpose/rtmpose/hand_2d_keypoint/rtmpose-s_8xb32-210e_coco-wholebody-hand-256x256.py"
fi

WORK_DIR="${WORK_DIR:-$ROOT/models/hand/train_hand_pose_s}"
GPUS="${GPUS:-1}"

if ! command -v conda >/dev/null 2>&1; then
    echo "未找到 conda" >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

cd "$MMPOSE_ROOT"
echo "配置: $POSE_CONFIG"
echo "工作目录: $WORK_DIR"
echo "说明: 需按 MMPose 文档准备 Hand5 数据集到 mmpose/data/"

if [[ "$GPUS" -eq 1 ]]; then
    python tools/train.py "$POSE_CONFIG" --work-dir "$WORK_DIR"
else
    bash tools/dist_train.sh "$POSE_CONFIG" "$GPUS" --work-dir "$WORK_DIR"
fi

BEST_CKPT="$(find "$WORK_DIR" -name 'best*.pth' | head -n1 || true)"
if [[ -n "$BEST_CKPT" ]]; then
    echo "训练完成，最佳权重: $BEST_CKPT"
    echo "导出 ncnn:"
    echo "  ./scripts/hand/export_hand_pose_onnx.sh s $BEST_CKPT"
    echo "  ./scripts/hand/convert_hand_pose_pnnx.sh s"
fi
