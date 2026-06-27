#!/usr/bin/env bash
# 官方 MediaPipe 手势识别 demo 测试
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build_person}"
INPUT="${1:-${ROOT_DIR}/demo_dataset}"
OUT="${2:-result_mediapipe_gesture}"

bash "${ROOT_DIR}/scripts/mediapipe/download_official_model.sh"

if [[ ! -f "${ROOT_DIR}/3rdparty/mediapipe/lib/x86/libgesture_recognizer.so" ]]; then
    echo "缺少 libgesture_recognizer.so，请先运行:"
    echo "  bash scripts/mediapipe/build_official_x86.sh"
    exit 1
fi

cd "${BUILD_DIR}"
cmake -DBUILD_FOR_ANDROID=OFF -DALG_MEDIAPIPE_OFFICIAL=ON ..
make -j"$(nproc)" gesture_recognizer_main

export LD_LIBRARY_PATH="${ROOT_DIR}/3rdparty/mediapipe/lib/x86:${BUILD_DIR}/lib:${LD_LIBRARY_PATH:-}"
./bin/mediapipe/gesture_recognizer_main "${INPUT}" "${OUT}"
