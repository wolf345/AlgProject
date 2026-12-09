# 第三方库编译脚本

RTMO 的 MNN 后端和 MobileSAM 需要 MNN 源码。`3rdparty/MNN` 在仓库里是开发机符号链接，换机器后请改成 [alibaba/MNN](https://github.com/alibaba/MNN) 再执行 `build_mnn_x86.sh`。脚本在找不到 `include/MNN/Interpreter.hpp` 时会直接退出。

| 脚本 | 说明 |
|------|------|
| `build_mnn_x86.sh` | PC 端 MNN + MNNConvert（OpenCL 可选） |
| `build_ncnn_x86_vulkan.sh` | PC 端 NCNN Vulkan 版（与 `ncnn_x86` CPU 版并存） |

## NCNN Vulkan（PC NVIDIA/AMD GPU）

**默认不影响现有功能**：不开启 `ALG_NCNN_VULKAN` 时仍使用 `3rdparty/ncnn_x86`（纯 CPU）。

### 1. 编译 Vulkan 版 ncnn（只需一次，需联网）

```bash
bash scripts/build/build_ncnn_x86_vulkan.sh
```

产物目录：`3rdparty/ncnn_x86_vulkan/`（勿覆盖 `ncnn_x86`）。

> 仓库内 `ncnn-20250503-android-vulkan/x86_64` 为 Android NDK 构建，**不能**用于 PC Linux，脚本默认从源码编译。

### 2. 启用 Vulkan 构建（可选）

```bash
cd build_person
cmake .. -DBUILD_FOR_ANDROID=OFF -DALG_NCNN_VULKAN=ON
cmake --build . --target yolo26_pose_main -j
```

### 3. 运行时启用 GPU（可选）

```bash
# 未设置 ALG_USE_GPU 时行为与以前一致（Vulkan 构建下仍走 CPU 推理路径）
ALG_USE_GPU=1 ./bin/yolo26_pose/yolo26_pose_main image.jpg
```

支持的 demo：`yolo26_pose_main`、`yolo11_pose_main`、`rtmo_main`、`yolo_world_main`（调用各 API 的 `set_use_gpu`）。

### 回退到纯 CPU

```bash
cmake .. -DBUILD_FOR_ANDROID=OFF -DALG_NCNN_VULKAN=OFF
```

或删除 `3rdparty/ncnn_x86_vulkan` 后重新 cmake（自动回落 `ncnn_x86`）。
