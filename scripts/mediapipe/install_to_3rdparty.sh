#!/usr/bin/env bash
# 将 MediaPipe Bazel 产物安装到 AlgProject/3rdparty/mediapipe/
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MP_ROOT="${MP_ROOT:-${ROOT_DIR}/mediapipe}"
if [[ ! -d "${MP_ROOT}" ]]; then
    MP_ROOT="${HOME}/src/mediapipe"
fi
PLATFORM="${1:-x86}"

case "${PLATFORM}" in
    x86)
        LIB_SUBDIR="x86"
        BAZEL_OUT="bazel-bin/mediapipe/tasks/c/vision/gesture_recognizer/libgesture_recognizer.so"
        ;;
    android_arm64)
        LIB_SUBDIR="android_arm64-v8a"
        BAZEL_OUT="bazel-bin/mediapipe/tasks/c/vision/gesture_recognizer/libgesture_recognizer.so"
        ;;
    android_arm)
        LIB_SUBDIR="android_armeabi-v7a"
        BAZEL_OUT="bazel-bin/mediapipe/tasks/c/vision/gesture_recognizer/libgesture_recognizer.so"
        ;;
    *)
        echo "用法: $0 [x86|android_arm64|android_arm]"
        exit 1
        ;;
esac

SO_SRC="${MP_ROOT}/${BAZEL_OUT}"
if [[ ! -f "${SO_SRC}" ]]; then
    echo "未找到 ${SO_SRC}，请先运行 build_official_${PLATFORM}.sh 或对应 Android 脚本"
    exit 1
fi

INC_DST="${ROOT_DIR}/3rdparty/mediapipe/include"
LIB_DST="${ROOT_DIR}/3rdparty/mediapipe/lib/${LIB_SUBDIR}"

mkdir -p "${INC_DST}" "${LIB_DST}"

echo "[copy] ${SO_SRC} -> ${LIB_DST}/"
cp -f "${SO_SRC}" "${LIB_DST}/libgesture_recognizer.so"

echo "[copy] C API headers -> ${INC_DST}/"
rsync -a --delete \
    --include='*/' \
    --include='*.h' \
    --exclude='*' \
    "${MP_ROOT}/mediapipe/tasks/c/" "${INC_DST}/mediapipe/tasks/c/"

echo "安装完成: ${LIB_DST}/libgesture_recognizer.so"
