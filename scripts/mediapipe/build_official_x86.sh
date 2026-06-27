#!/usr/bin/env bash
# Bazel 编译官方 MediaPipe Gesture Recognizer（PC x86）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MP_ROOT="${MP_ROOT:-${ROOT_DIR}/mediapipe}"

if [[ ! -d "${MP_ROOT}" ]]; then
    MP_ROOT="${HOME}/src/mediapipe"
fi

if [[ ! -d "${MP_ROOT}" ]]; then
    echo "未找到 MediaPipe 源码，请先 clone 到 ${ROOT_DIR}/mediapipe 或设置 MP_ROOT"
    echo "  git clone --depth 1 --branch v0.10.21 https://github.com/google-ai-edge/mediapipe.git ${ROOT_DIR}/mediapipe"
    exit 1
fi

cd "${MP_ROOT}"

if ! command -v bazelisk >/dev/null 2>&1; then
    if [[ -x "${ROOT_DIR}/tools/bin/bazelisk" ]]; then
        export PATH="${ROOT_DIR}/tools/bin:${PATH}"
    else
        echo "请先安装 Bazelisk 或放到 ${ROOT_DIR}/tools/bin/bazelisk"
        echo "  wget -O tools/bin/bazelisk https://github.com/bazelbuild/bazelisk/releases/download/v1.25.0/bazelisk-linux-amd64"
        exit 1
    fi
fi

if [[ ! -f /usr/include/opencv4/opencv2/opencv.hpp ]]; then
    echo "未检测到 apt OpenCV 头文件，请先安装："
    echo "  sudo apt-get install -y libopencv-core-dev libopencv-imgproc-dev libopencv-video-dev libopencv-imgcodecs-dev libopencv-videoio-dev libopencv-contrib-dev"
    echo "并确认 third_party/opencv_linux.BUILD 已配置 include/opencv4/，见 docs/README_mediapipe_official.md 步骤 4"
    exit 1
fi

if grep -q '#"include/opencv4/opencv2' third_party/opencv_linux.BUILD 2>/dev/null; then
    echo "opencv_linux.BUILD 中 OpenCV 4 头文件仍被注释，请先按 docs/README_mediapipe_official.md 步骤 4.3 修改"
    exit 1
fi

if grep -A5 'name = "linux_opencv"' WORKSPACE | grep -q 'path = "/usr/local"'; then
    echo "WORKSPACE 中 linux_opencv 指向 /usr/local（源码 OpenCV），当前为 apt 方案请改回 path = \"/usr\""
    exit 1
fi

# Ubuntu 20.04 默认 GCC 9 不支持 -mavx512fp16（需 GCC 12+），须禁用 XNNPACK 新指令集
BAZEL_XNN_FLAGS=(
    --define MEDIAPIPE_DISABLE_GPU=1
)
GCC_MAJOR="$(gcc -dumpversion | cut -d. -f1)"
if [[ "${GCC_MAJOR}" -lt 12 ]]; then
    echo "GCC ${GCC_MAJOR} < 12，禁用 XNNPACK avx512fp16/avx512amx/avxvnni 等扩展指令"
    BAZEL_XNN_FLAGS+=(
        --define xnn_enable_avx512fp16=false
        --define xnn_enable_avx512amx=false
        --define xnn_enable_avxvnni=false
        --define xnn_enable_avxvnniint8=false
    )
fi

echo "编译 libgesture_recognizer.so（首次约 30min~1h）..."
bazelisk build -c opt \
    "${BAZEL_XNN_FLAGS[@]}" \
    --linkopt=-s \
    //mediapipe/tasks/c/vision/gesture_recognizer:libgesture_recognizer.so

echo "运行单元测试 ..."
bazelisk test -c opt \
    "${BAZEL_XNN_FLAGS[@]}" \
    //mediapipe/tasks/c/vision/gesture_recognizer:gesture_recognizer_test

bash "${SCRIPT_DIR}/install_to_3rdparty.sh" x86
echo "PC 版官方库已安装到 ${ROOT_DIR}/3rdparty/mediapipe/"
