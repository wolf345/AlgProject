#!/usr/bin/env bash
# 仅安装 MediaPipe C API 头文件（无需 Bazel 编译）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MP_ROOT="${MP_ROOT:-${HOME}/src/mediapipe}"
INC_DST="${ROOT_DIR}/3rdparty/mediapipe/include"

if [[ ! -d "${MP_ROOT}/mediapipe/tasks/c" ]]; then
    echo "未找到 MediaPipe 源码 ${MP_ROOT}"
    echo "  git clone --depth 1 --branch v0.10.21 https://github.com/google-ai-edge/mediapipe.git ${MP_ROOT}"
    exit 1
fi

mkdir -p "${INC_DST}"
rsync -a --delete \
    --include='*/' \
    --include='*.h' \
    --exclude='*' \
    "${MP_ROOT}/mediapipe/tasks/c/" "${INC_DST}/mediapipe/tasks/c/"

echo "头文件已安装到 ${INC_DST}/mediapipe/tasks/c/"
