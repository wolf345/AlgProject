#!/usr/bin/env bash
# Bazel 交叉编译官方 MediaPipe Gesture Recognizer（Android）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MP_ROOT="${MP_ROOT:-${ROOT_DIR}/mediapipe}"

if [[ ! -d "${MP_ROOT}" ]]; then
    MP_ROOT="${HOME}/src/mediapipe"
fi

if [[ ! -d "${MP_ROOT}" ]]; then
    echo "克隆 MediaPipe v0.10.21 到 ${ROOT_DIR}/mediapipe ..."
    git clone --depth 1 --branch v0.10.21 \
        https://github.com/google-ai-edge/mediapipe.git "${ROOT_DIR}/mediapipe"
    MP_ROOT="${ROOT_DIR}/mediapipe"
fi

ABI="${1:-android_arm64}"

export ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-${ROOT_DIR}/3rdparty/android-ndk-r27c-linux}"
export ANDROID_HOME="${ANDROID_HOME:-${HOME}/Android/Sdk}"

cd "${MP_ROOT}"

if ! command -v bazelisk >/dev/null 2>&1; then
    echo "请先安装 Bazelisk"
    exit 1
fi

if [[ ! -d "${ANDROID_NDK_HOME}" ]]; then
    echo "未找到 NDK: ${ANDROID_NDK_HOME}"
    exit 1
fi

bash ./setup_android_sdk_and_ndk.sh

case "${ABI}" in
    android_arm64)
        BAZEL_CONFIG="android_arm64"
        INSTALL_PLATFORM="android_arm64"
        ;;
    android_arm)
        BAZEL_CONFIG="android_arm"
        INSTALL_PLATFORM="android_arm"
        ;;
    *)
        echo "用法: $0 [android_arm64|android_arm]"
        exit 1
        ;;
esac

echo "编译 Android ${ABI} libgesture_recognizer.so ..."
bazelisk build -c opt --config="${BAZEL_CONFIG}" \
    --define MEDIAPIPE_DISABLE_GPU=1 \
    //mediapipe/tasks/c/vision/gesture_recognizer:libgesture_recognizer.so

bash "${SCRIPT_DIR}/install_to_3rdparty.sh" "${INSTALL_PLATFORM}"
echo "Android 版官方库已安装"
