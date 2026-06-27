#!/usr/bin/env bash
# 下载 MediaPipe hand ncnn 模型（来源：FeiGeChuanShu/ncnn-Android-mediapipe_hand）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MODEL_DIR="${ROOT_DIR}/models/mediapipe"
BASE_URL="https://raw.githubusercontent.com/FeiGeChuanShu/ncnn-Android-mediapipe_hand/main/app/src/main/assets"

mkdir -p "${MODEL_DIR}"

download_one() {
    local name="$1"
    if [[ -f "${MODEL_DIR}/${name}" ]]; then
        echo "[skip] ${name}"
        return 0
    fi
    echo "[download] ${name}"
    curl -fsSL "${BASE_URL}/${name}" -o "${MODEL_DIR}/${name}"
}

# lite 组合：速度优先（demo 默认）
download_one "palm-lite-op.param"
download_one "palm-lite-op.bin"
download_one "hand_lite-op.param"
download_one "hand_lite-op.bin"

# full 组合：精度更高（可选）
download_one "palm-full-op.param"
download_one "palm-full-op.bin"
download_one "hand_full-op.param"
download_one "hand_full-op.bin"

echo "模型已保存到 ${MODEL_DIR}"
