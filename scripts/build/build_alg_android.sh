#!/usr/bin/env bash
# Android armeabi-v7a 算法库编译手动执行版（与终端逐条敲命令等价）
#
# 用法:
#   bash scripts/build/build_alg_android.sh
#   ./build_android.sh
#
# 或复制下面命令到终端自行执行。
# RTMO 依赖 MNN，首次编译前需先: bash scripts/build/build_mnn_android.sh

set -e

# 1. 进入 AlgProject
cd "$(cd "$(dirname "$0")/../.." && pwd)"

# 2. cmake 配置
mkdir -p build-android-armv7
cmake -S . -B build-android-armv7 \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_TOOLCHAIN_FILE=3rdparty/android-ndk-r27c-linux/build/cmake/android.toolchain.cmake \
    -DANDROID_ABI=armeabi-v7a \
    -DANDROID_ARM_NEON=ON \
    -DANDROID_PLATFORM=android-21 \
    -DNCNN_VULKAN=ON \
    -DBUILD_FOR_ANDROID=ON \
    -DALG_RTMO_MNN=ON

# 3. 编译全部算法库 API
cmake --build build-android-armv7 -j"$(nproc)" \
    --target pose_detector_api people_counting_api face_detect_api rtmo_mnn_api

# 4. 查看打包输出目录
ls -lh build-android-armv7/output_android_armeabi-v7a/ \
       build-android-armv7/output_people_counting_android_armeabi-v7a/ \
       build-android-armv7/output_face_detect_android_armeabi-v7a/ \
       build-android-armv7/output_rtmo_mnn_android_armeabi-v7a/
