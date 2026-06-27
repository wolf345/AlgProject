#!/usr/bin/env bash
# 下载官方 MediaPipe Gesture Recognizer .task 模型
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MODEL_DIR="${ROOT_DIR}/models/mediapipe"
MODEL_FILE="${MODEL_DIR}/gesture_recognizer.task"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"

mkdir -p "${MODEL_DIR}"

if [[ -f "${MODEL_FILE}" ]]; then
    echo "[skip] ${MODEL_FILE} 已存在"
    exit 0
fi

echo "[download] ${MODEL_URL}"
curl -fsSL "${MODEL_URL}" -o "${MODEL_FILE}"
echo "模型已保存到 ${MODEL_FILE}"
