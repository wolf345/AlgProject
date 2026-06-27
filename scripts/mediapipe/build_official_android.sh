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
    if [[ -x "${ROOT_DIR}/tools/bin/bazelisk" ]]; then
        export PATH="${ROOT_DIR}/tools/bin:${PATH}"
    else
        echo "请先安装 Bazelisk 或放到 ${ROOT_DIR}/tools/bin/bazelisk"
        exit 1
    fi
fi

if [[ ! -d "${ANDROID_NDK_HOME}" ]]; then
    echo "未找到 NDK: ${ANDROID_NDK_HOME}"
    exit 1
fi

OPENCV_ANDROID="${OPENCV_ANDROID:-${ROOT_DIR}/3rdparty/opencv-mobile-4.11.0-android}"
if [[ ! -d "${OPENCV_ANDROID}/sdk/native/staticlibs/arm64-v8a" ]]; then
    echo "未找到本地 Android OpenCV: ${OPENCV_ANDROID}"
    echo "请确认 3rdparty/opencv-mobile-4.11.0-android 存在，或设置 OPENCV_ANDROID"
    exit 1
fi
echo "Android OpenCV: 使用本地 opencv-mobile (${OPENCV_ANDROID})"

ensure_android_workspace() {
    local workspace="${MP_ROOT}/WORKSPACE"
    local marker="# --- AlgProject: android SDK/NDK for Bazel"
    if grep -qF "${marker}" "${workspace}" || grep -q 'name = "androidndk"' "${workspace}"; then
        if ! grep -q 'name = "androidsdk"' "${workspace}"; then
            echo "WORKSPACE 缺少 android_sdk_repository，请手动补全或删除旧 AlgProject 段后重跑本脚本"
            exit 1
        fi
        echo "WORKSPACE 已配置 android_sdk/android_ndk repository"
        return 0
    fi
    echo "向 WORKSPACE 写入 android_sdk_repository + android_ndk_repository ..."
    cat >>"${workspace}" <<EOF

${marker} (added by build_official_android.sh) ---
android_sdk_repository(
    name = "androidsdk",
    path = "${ANDROID_HOME}",
)

android_ndk_repository(
    name = "androidndk",
    api_level = 21,
    path = "${ANDROID_NDK_HOME}",
)

bind(
    name = "android/crosstool",
    actual = "@androidndk//:toolchain",
)
EOF
}

ensure_bazel_idle() {
    local stale
    stale="$(pgrep -f "bazelisk build.*gesture_recognizer" 2>/dev/null || true)"
    if [[ -n "${stale}" ]]; then
        echo "检测到已有 gesture_recognizer 的 Bazel 构建在运行 (pid: ${stale})，正在终止..."
        pkill -f "bazelisk build.*gesture_recognizer" 2>/dev/null || true
        pkill -f "build_official_android.sh" 2>/dev/null || true
        sleep 2
    fi
    cd "${MP_ROOT}"
    bazelisk shutdown 2>/dev/null || true
}

ensure_android_workspace
ensure_bazel_idle

# 若本机无 Android SDK，可尝试下载；已有 SDK/NDK 时该脚本会直接退出
if [[ -d "${ANDROID_HOME}" ]]; then
    bash ./setup_android_sdk_and_ndk.sh || true
fi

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
# Android 不要加 MEDIAPIPE_DISABLE_GPU=1，会与 //mediapipe:android 配置冲突
bazelisk build -c opt --config="${BAZEL_CONFIG}" \
    //mediapipe/tasks/c/vision/gesture_recognizer:libgesture_recognizer.so

bash "${SCRIPT_DIR}/install_to_3rdparty.sh" "${INSTALL_PLATFORM}"
echo "Android 版官方库已安装"
