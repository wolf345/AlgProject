#!/usr/bin/env bash
# 部署/编译 PC 端 NCNN Vulkan 库（与 ncnn_x86 CPU 版并存，默认构建不影响现有 CPU 路径）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${NCNN_VULKAN_DIR:-$ROOT/3rdparty/ncnn_x86_vulkan}"
PREBUILT_SRC="${NCNN_VULKAN_SRC:-$ROOT/3rdparty/ncnn-20250503-android-vulkan/x86_64}"
NCNN_TAG="${NCNN_TAG:-20250503}"

usage() {
    cat <<EOF
用法: $0

将 Vulkan 版 ncnn 安装到:
  $DEST

默认从仓库内预编译包复制（无需联网）:
  $PREBUILT_SRC

从源码编译（需 git + cmake + 本机 Vulkan 驱动）:
  NCNN_BUILD_FROM_SOURCE=1 $0

完成后 PC 构建加 Vulkan（可选）:
  cd build_person
  cmake .. -DBUILD_FOR_ANDROID=OFF -DALG_NCNN_VULKAN=ON
  cmake --build . --target yolo26_pose_main -j

运行时启用 GPU（需 ALG_NCNN_VULKAN=ON 编译）:
  ALG_USE_GPU=1 ./bin/yolo26_pose/yolo26_pose_main image.jpg
EOF
}

install_layout() {
    local src="$1"
    if [[ ! -f "$src/lib/libncnn.a" || ! -d "$src/include/ncnn" ]]; then
        echo "无效的 ncnn Vulkan 包: $src" >&2
        exit 1
    fi
    # Android NDK 预编译 x86_64 包无法在 PC Linux 链接，跳过
    if strings "$src/lib/libncnn.a" 2>/dev/null | rg -q '__ndk1__'; then
        echo "检测到 Android NDK 构建的 ncnn，不能用于 PC Linux。" >&2
        echo "请使用: NCNN_BUILD_FROM_SOURCE=1 $0" >&2
        exit 1
    fi
    rm -rf "$DEST"
    mkdir -p "$DEST/include" "$DEST/lib"
    cp -a "$src/include/." "$DEST/include/"
    cp -a "$src/lib/." "$DEST/lib/"
    echo "NCNN Vulkan 已安装: $DEST"
    ls -lh "$DEST/lib/libncnn.a" "$DEST/lib/libglslang.a" 2>/dev/null || ls -lh "$DEST/lib/libncnn.a"
}

build_from_source() {
    local ncnn_src="${NCNN_SRC:-$ROOT/3rdparty/ncnn}"
    local build_dir="${NCNN_BUILD_DIR:-$ROOT/3rdparty/ncnn_x86_vulkan_build}"

    if [[ ! -d "$ncnn_src/.git" ]]; then
        echo "克隆 ncnn 到 $ncnn_src ..."
        git clone --depth 1 --branch "$NCNN_TAG" https://github.com/Tencent/ncnn.git "$ncnn_src"
    fi
    if [[ ! -f "$ncnn_src/src/CMakeLists.txt" ]]; then
        echo "初始化 ncnn 子模块 ..."
        git -C "$ncnn_src" submodule update --init --depth 1
    fi

    mkdir -p "$build_dir"
    cmake -S "$ncnn_src" -B "$build_dir" \
        -DCMAKE_BUILD_TYPE=Release \
        -DNCNN_VULKAN=ON \
        -DNCNN_SHARED_LIB=OFF \
        -DNCNN_BUILD_TOOLS=OFF \
        -DNCNN_BUILD_EXAMPLES=OFF \
        -DNCNN_BUILD_BENCHMARK=OFF

    cmake --build "$build_dir" -j"$(nproc)"
    cmake --install "$build_dir" --prefix "$build_dir/install"

    rm -rf "$DEST"
    mkdir -p "$DEST/include" "$DEST/lib"
    cp -a "$build_dir/install/include/." "$DEST/include/"
    cp -a "$build_dir/install/lib/." "$DEST/lib/" 2>/dev/null || true
    if [[ ! -f "$DEST/lib/libncnn.a" ]]; then
        cp "$build_dir"/libncnn.a "$DEST/lib/"
        shopt -s nullglob
        for lib in "$build_dir"/libglslang*.a "$build_dir"/libSPIRV.a "$build_dir"/libMachineIndependent.a \
                   "$build_dir"/libOSDependent.a "$build_dir"/libGenericCodeGen.a; do
            cp "$lib" "$DEST/lib/"
        done
        shopt -u nullglob
    fi
    echo "NCNN Vulkan 源码编译完成: $DEST"
}

main() {
    if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
        usage
        exit 0
    fi

    if [[ "${NCNN_BUILD_FROM_SOURCE:-1}" == "1" ]]; then
        build_from_source
    else
        if [[ ! -d "$PREBUILT_SRC" ]]; then
            echo "未找到预编译包: $PREBUILT_SRC" >&2
            echo "请使用: NCNN_BUILD_FROM_SOURCE=1 $0" >&2
            exit 1
        fi
        install_layout "$PREBUILT_SRC"
    fi

    if grep -q '#define NCNN_VULKAN 1' "$DEST/include/ncnn/platform.h" 2>/dev/null; then
        echo "校验: NCNN_VULKAN=1"
    else
        echo "警告: platform.h 未标记 NCNN_VULKAN=1，请检查安装包" >&2
    fi
}

main "$@"
