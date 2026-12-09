#!/usr/bin/env bash
# 交叉编译 Android armeabi-v7a MNN（含 Express；默认 Vulkan GPU）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MNN_SRC="${MNN_SRC:-$ROOT/3rdparty/MNN}"
ANDROID_NDK="${ANDROID_NDK:-$ROOT/3rdparty/android-ndk-r27c-linux}"
ANDROID_ABI="${ANDROID_ABI:-armeabi-v7a}"
MNN_BUILD="${MNN_BUILD:-$ROOT/3rdparty/mnn_android/build-${ANDROID_ABI}}"
MNN_OUT="${MNN_OUT:-$ROOT/3rdparty/mnn_android/${ANDROID_ABI}}"
MNN_VULKAN="${MNN_VULKAN:-ON}"

if [[ ! -f "$MNN_SRC/include/MNN/Interpreter.hpp" ]]; then
    echo "未找到 MNN 源码: $MNN_SRC" >&2
    exit 1
fi
if [[ ! -f "$ANDROID_NDK/build/cmake/android.toolchain.cmake" ]]; then
    echo "未找到 Android NDK: $ANDROID_NDK" >&2
    exit 1
fi

mkdir -p "$MNN_BUILD" "$MNN_OUT"

cmake -S "$MNN_SRC" -B "$MNN_BUILD" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI="$ANDROID_ABI" \
    -DANDROID_PLATFORM=android-21 \
    -DANDROID_STL=c++_static \
    -DCMAKE_BUILD_TYPE=Release \
    -DMNN_BUILD_FOR_ANDROID_COMMAND=ON \
    -DMNN_BUILD_SHARED_LIBS=ON \
    -DMNN_BUILD_CONVERTER=OFF \
    -DMNN_BUILD_TRAIN=OFF \
    -DMNN_CUDA=OFF \
    -DMNN_OPENCL=OFF \
    -DMNN_VULKAN="${MNN_VULKAN}" \
    -DMNN_USE_LOGCAT=ON \
    -DMNN_USE_SSE=OFF

BUILD_TARGETS=(MNN MNN_Express)
if [[ "$MNN_VULKAN" == "ON" || "$MNN_VULKAN" == "1" ]]; then
    BUILD_TARGETS+=(MNN_Vulkan)
fi
cmake --build "$MNN_BUILD" -j"$(nproc)" --target "${BUILD_TARGETS[@]}"

copy_lib() {
    local name="$1"
    local found
    found="$(find "$MNN_BUILD" -name "$name" -type f 2>/dev/null | head -1)"
    if [[ -n "$found" ]]; then
        cp -f "$found" "$MNN_OUT/$name"
        echo "  $name <- $found"
    else
        echo "  警告: 未找到 $name" >&2
        return 1
    fi
}

echo "复制库到 $MNN_OUT"
copy_lib libMNN.so
copy_lib libMNN_Express.so
if [[ "$MNN_VULKAN" == "ON" || "$MNN_VULKAN" == "1" ]]; then
    copy_lib libMNN_Vulkan.so || true
fi

echo "完成: $MNN_OUT"
