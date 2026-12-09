#!/usr/bin/env bash
# 编译 PC 端 MNN 库与 MNNConvert（只需运行一次）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MNN_SRC="${MNN_SRC:-$ROOT/3rdparty/MNN}"
MNN_BUILD="${MNN_BUILD:-$ROOT/3rdparty/mnn_x86/build}"
# PC 默认开启 OpenCL；无 GPU 驱动时可: MNN_OPENCL=0 ./scripts/build/build_mnn_x86.sh
MNN_OPENCL="${MNN_OPENCL:-ON}"

if [[ ! -f "$MNN_SRC/include/MNN/Interpreter.hpp" ]]; then
    echo "未找到 MNN 源码: $MNN_SRC" >&2
    echo "可执行: ln -s /path/to/MNN $MNN_SRC" >&2
    exit 1
fi

mkdir -p "$MNN_BUILD"
# 上次若开过 CUDA，CMakeCache 会残留 MNN_CUDA=ON，导致 OpenCL 构建失败
if [[ -f "$MNN_BUILD/CMakeCache.txt" ]] && grep -q 'MNN_CUDA:BOOL=ON' "$MNN_BUILD/CMakeCache.txt" 2>/dev/null; then
    echo "检测到 CMake 缓存 MNN_CUDA=ON，清除后改用 OpenCL-only 构建..."
    rm -f "$MNN_BUILD/CMakeCache.txt"
fi
cmake -S "$MNN_SRC" -B "$MNN_BUILD" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DMNN_BUILD_CONVERTER=ON \
    -DMNN_BUILD_SHARED_LIBS=ON \
    -DMNN_BUILD_TRAIN=OFF \
    -DMNN_CUDA=OFF \
    -DMNN_OPENCL="${MNN_OPENCL}" \
    -DMNN_VULKAN=OFF

cmake --build "$MNN_BUILD" -j"$(nproc)" --target MNN MNN_Express MNNConvert

echo "MNN 库: $MNN_BUILD/libMNN.so"
echo "MNN Express: $MNN_BUILD/express/libMNN_Express.so"
echo "转换工具: $MNN_BUILD/MNNConvert"
