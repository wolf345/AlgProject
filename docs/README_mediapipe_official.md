# MediaPipe 官方 Gesture Recognizer 移植指南

AlgProject 使用 **MediaPipe Tasks 官方 C API** 实现手势识别，替代已弃用的 ncnn 移植方案。

| 项 | 说明 |
|----|------|
| MediaPipe 版本 | **v0.10.21**（固定 tag，勿用 master） |
| 推理后端 | TensorFlow Lite（单文件 `.task`） |
| 官方库 | `libgesture_recognizer.so`（Bazel 编译） |
| AlgProject 封装 | `GestureRecognizerAPI` → 官方 C API 薄封装 |
| CMake 开关 | `ALG_MEDIAPIPE_OFFICIAL=ON`（默认开启） |

---

## 1. 总体架构

```
MediaPipe 源码 (mediapipe/)
        │
        │  Bazel 编译
        ▼
libgesture_recognizer.so  +  C API 头文件
        │
        │  install_to_3rdparty.sh
        ▼
3rdparty/mediapipe/lib/x86/
3rdparty/mediapipe/include/
        │
        │  CMake 链接
        ▼
libgesture_recognizer_api.so  (AlgProject 薄封装)
        │
        │  + gesture_recognizer.task
        ▼
gesture_recognizer_main / Android JNI
```

**数据流：**

```
cv::Mat(BGR) → RGB → MpImage → gesture_recognizer_recognize_image()
    → GestureRecognizerResult → MpGestureResult（像素坐标 + 手势名）
```

---

## 2. 目录结构（移植完成后）

```
AlgProject/
├── mediapipe/                          # MediaPipe 源码（git clone v0.10.21）
├── tools/bin/bazelisk                  # Bazelisk 可执行文件
├── 3rdparty/mediapipe/
│   ├── include/mediapipe/tasks/c/      # 官方 C API 头文件
│   └── lib/
│       ├── x86/libgesture_recognizer.so
│       ├── android_arm64-v8a/...
│       └── android_armeabi-v7a/...
├── models/mediapipe/
│   └── gesture_recognizer.task         # 官方模型（单文件）
├── include/mediapipe/
│   ├── hand_types.h                    # 对外公共类型
│   ├── gesture_recognizer_api.h        # 对外 API
│   └── mp_result_converter.h
├── src/mediapipe/
│   ├── gesture_recognizer_api.cpp      # 调用官方 C API
│   ├── mp_result_converter.cpp         # 结果格式转换
│   ├── hand_types.cpp
│   └── archive/                        # 已弃用 ncnn 代码
├── workspace/mediapipe/
│   └── gesture_recognizer_main.cpp     # PC demo
└── scripts/mediapipe/
    ├── build_official_x86.sh
    ├── build_official_android.sh
    ├── install_to_3rdparty.sh
    ├── install_headers_only.sh
    ├── download_official_model.sh
    └── test_gesture.sh
```

---

## 3. 环境要求

| 组件 | 要求 |
|------|------|
| OS | Ubuntu 20.04 / 22.04（PC 编译） |
| JDK | **11 或 17**（必须是 JDK，不能只是 JRE） |
| Bazel | **6.5.0**（由 Bazelisk 按 MediaPipe `.bazelversion` 自动下载） |
| 构建工具 | git, curl, wget, python3, build-essential, pkg-config |
| Python | `numpy`（`pip3 install --user numpy`） |
| 磁盘 | MediaPipe 首次 Bazel 编译约需数 GB 缓存空间 |
| 网络 | 需能访问 `releases.bazel.build`、`github.com`（首次编译） |

---

## 4. 完整移植步骤（PC x86）

以下路径以 `AlgProject` 根目录为准。建议每步执行后对照「检查点」确认再继续。

### 步骤 0：进入项目并设置环境变量

```bash
cd ~/project/7_mmpose/AlgProject

# MediaPipe 源码路径（若 clone 在 AlgProject/mediapipe 下）
export MP_ROOT="$(pwd)/mediapipe"

# Bazelisk
export PATH="$(pwd)/tools/bin:$PATH"

# JDK（路径按本机实际修改）
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
export PATH="$JAVA_HOME/bin:$PATH"
```

**检查点：**

```bash
ls "$MP_ROOT/WORKSPACE"                    # 存在
ls "$MP_ROOT/.bazelversion"                # 内容为 6.5.0
java -version                              # 显示 JDK 11/17
```

> **注意：** 脚本默认 `MP_ROOT=$HOME/src/mediapipe`。若源码在 `AlgProject/mediapipe`，**必须** export `MP_ROOT`，否则脚本会找错路径。

---

### 步骤 1：安装系统依赖

```bash
sudo apt-get update
sudo apt-get install -y \
  git curl wget python3 python3-pip \
  build-essential pkg-config \
  openjdk-11-jdk

pip3 install --user numpy
```

---

### 步骤 2：安装 Bazelisk

```bash
cd ~/project/7_mmpose/AlgProject
mkdir -p tools/bin

# 若尚未下载
wget -O tools/bin/bazelisk \
  https://github.com/bazelbuild/bazelisk/releases/download/v1.25.0/bazelisk-linux-amd64
chmod +x tools/bin/bazelisk

export PATH="$(pwd)/tools/bin:$PATH"
```

**检查点（首次可能需等待 2～5 分钟，Bazelisk 会下载 Bazel 6.5.0）：**

```bash
export BAZELISK_LOG=debug
bazelisk version
```

期望输出包含：

```
Bazelisk version: v1.x
Build label: 6.5.0
```

**若长时间无输出：** 多半在下载 Bazel，不要立刻 Ctrl+C。可另开终端测试：

```bash
curl -I --connect-timeout 10 \
  https://releases.bazel.build/6.5.0/release/bazel-6.5.0-linux-x86_64
```

若 curl 也 timeout，需先解决网络/代理，否则后续 MediaPipe 编译同样会失败。

---

### 步骤 3：获取 MediaPipe 源码（若尚未 clone）

```bash
cd ~/project/7_mmpose/AlgProject

git clone --depth 1 --branch v0.10.21 \
  https://github.com/google-ai-edge/mediapipe.git mediapipe

export MP_ROOT="$(pwd)/mediapipe"
```

**可选冒烟测试：**

```bash
cd "$MP_ROOT"
export PATH="$HOME/project/7_mmpose/AlgProject/tools/bin:$PATH"

bazelisk build -c opt --define MEDIAPIPE_DISABLE_GPU=1 \
  //mediapipe/examples/desktop/hello_world

./bazel-bin/mediapipe/examples/desktop/hello_world/hello_world
# 期望: Hello World!
```

---

### 步骤 4：配置 OpenCV（MediaPipe Bazel 依赖）

```bash
cd "$MP_ROOT"
bash ./setup_opencv.sh
```

会修改 `WORKSPACE` 并编译 OpenCV，**耗时较长**，一般只需执行一次。

**检查点：** 不再报 `opencv2/core/version.hpp: No such file`。

---

### 步骤 5：Bazel 编译官方手势库并安装到 3rdparty

```bash
cd ~/project/7_mmpose/AlgProject
export MP_ROOT="$(pwd)/mediapipe"
export PATH="$(pwd)/tools/bin:$PATH"
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64

bash scripts/mediapipe/build_official_x86.sh
```

脚本依次执行：

1. 进入 `$MP_ROOT`
2. `bazelisk build` → `libgesture_recognizer.so`（**首次约 30min～1h+**）
3. `bazelisk test` → `gesture_recognizer_test`
4. `install_to_3rdparty.sh x86` → 复制到 `3rdparty/mediapipe/`

**也可手动分步执行：**

```bash
cd "$MP_ROOT"
bazelisk build -c opt \
  --define MEDIAPIPE_DISABLE_GPU=1 \
  --linkopt=-s \
  //mediapipe/tasks/c/vision/gesture_recognizer:libgesture_recognizer.so

bazelisk test -c opt --define MEDIAPIPE_DISABLE_GPU=1 \
  //mediapipe/tasks/c/vision/gesture_recognizer:gesture_recognizer_test

cd ~/project/7_mmpose/AlgProject
bash scripts/mediapipe/install_to_3rdparty.sh x86
```

**检查点：**

```bash
ls -lh 3rdparty/mediapipe/lib/x86/libgesture_recognizer.so
ls 3rdparty/mediapipe/include/mediapipe/tasks/c/vision/gesture_recognizer/gesture_recognizer.h
```

---

### 步骤 6：下载官方 `.task` 模型

```bash
cd ~/project/7_mmpose/AlgProject
bash scripts/mediapipe/download_official_model.sh
```

模型 URL：

```
https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task
```

**检查点：**

```bash
ls -lh models/mediapipe/gesture_recognizer.task
```

预置手势类别：`None`, `Closed_Fist`, `Open_Palm`, `Pointing_Up`, `Thumb_Down`, `Thumb_Up`, `Victory`, `ILoveYou`

---

### 步骤 7：CMake 编译 AlgProject

```bash
cd ~/project/7_mmpose/AlgProject
mkdir -p build_person && cd build_person

cmake -DBUILD_FOR_ANDROID=OFF -DALG_MEDIAPIPE_OFFICIAL=ON ..
make -j$(nproc) gesture_recognizer_main
```

**检查点：**

- cmake 阶段**不应**出现 `MediaPipe official .so not found` 警告
- 产物：
  - `build_person/bin/mediapipe/gesture_recognizer_main`
  - `build_person/lib/libgesture_recognizer_api.so`
  - `build_person/output_gesture_recognizer_x86/`

---

### 步骤 8：运行 PC demo

```bash
cd ~/project/7_mmpose/AlgProject/build_person

export LD_LIBRARY_PATH=\
../3rdparty/mediapipe/lib/x86:\
./lib:\
$LD_LIBRARY_PATH

./bin/mediapipe/gesture_recognizer_main /path/to/image.jpg result_mediapipe_gesture
```

或一键测试：

```bash
cd ~/project/7_mmpose/AlgProject
bash scripts/mediapipe/test_gesture.sh /path/to/image.jpg
```

**成功标志：**

- 终端打印每只手的 `Left/Right` + 手势名 + score
- 输出目录生成 `<文件名>_gesture.jpg`（含 21 点骨架与手势标注）

---

## 5. Android 移植步骤（PC 验证通过后）

### 5.1 环境

```bash
export ANDROID_NDK_HOME=~/project/7_mmpose/AlgProject/3rdparty/android-ndk-r27c-linux
export ANDROID_HOME=$HOME/Android/Sdk
export MP_ROOT=~/project/7_mmpose/AlgProject/mediapipe
export PATH=~/project/7_mmpose/AlgProject/tools/bin:$PATH

cd "$MP_ROOT"
bash ./setup_android_sdk_and_ndk.sh
```

### 5.2 交叉编译

```bash
cd ~/project/7_mmpose/AlgProject

# arm64-v8a
bash scripts/mediapipe/build_official_android.sh android_arm64

# armeabi-v7a
bash scripts/mediapipe/build_official_android.sh android_arm
```

产物路径：

```
3rdparty/mediapipe/lib/android_arm64-v8a/libgesture_recognizer.so
3rdparty/mediapipe/lib/android_armeabi-v7a/libgesture_recognizer.so
```

### 5.3 AlgProject Android 编译

使用对应 CMakeLists：

- `CMakeLists_armv7.txt` → armeabi-v7a
- `CMakeLists_armv8.txt` → arm64-v8a

需确保 CMake 中 `ALG_MEDIAPIPE_LIB_SUBDIR` 与 ABI 目录一致，并链接对应 `.so`。

### 5.4 Android 部署注意

- `gesture_recognizer.task` 需打进 APK assets 或拷贝到可读绝对路径
- Tasks C API 在 NDK 侧主要为 **CPU** 推理
- JNI 层继续封装 `GestureRecognizerAPI`，Init 传入 `.task` 绝对路径
- 运行前确保 `libgesture_recognizer.so` 与 `libgesture_recognizer_api.so` 均被加载

---

## 6. AlgProject 代码说明（已完成部分）

### 6.1 对外 API

```cpp
#include "gesture_recognizer_api.h"

GestureRecognizerAPI recognizer;

// 初始化：单 .task 文件（不再是 ncnn 四个模型）
recognizer.Init("models/mediapipe/gesture_recognizer.task", /*num_hands=*/2, /*gesture_threshold=*/0.5f);

std::vector<MpGestureResult> results;
recognizer.Recognize(bgr_image, results);

for (const auto& r : results) {
    // r.gesture_name, r.gesture_score
    // r.hand.landmarks[0..20]  像素坐标
    // r.hand.handedness
}
```

### 6.2 模块职责

| 文件 | 职责 |
|------|------|
| `gesture_recognizer_api.cpp` | 创建/推理/释放官方 `GestureRecognizer` |
| `mp_result_converter.cpp` | 官方 `GestureRecognizerResult` → `MpGestureResult` |
| `hand_types.h` | 21 点类型、手势枚举、可视化结构 |
| `gesture_recognizer_main.cpp` | PC 端 batch 图片 demo |

### 6.3 坐标系差异（封装层已处理）

| 官方输出 | AlgProject 输出 |
|----------|-----------------|
| 归一化坐标 [0,1] | 原图像素坐标 |
| `category_name` 字符串 | `MpCannedGesture` + `gesture_name` |
| 无 hand_roi | 由 landmark 包围盒推算 `hand_roi[4]` |

### 6.4 已弃用（不参与编译）

ncnn 移植代码在 `src/mediapipe/archive/`，包括：

- `hand_landmarker.cpp`
- `hand_landmark_detect.cpp`
- `gesture_classifier.cpp`

---

## 7. 验证清单

按顺序打勾：

- [ ] `bazelisk version` 输出 `Build label: 6.5.0`
- [ ] `$MP_ROOT` 下 `hello_world` 或 `gesture_recognizer_test` 通过
- [ ] `3rdparty/mediapipe/lib/x86/libgesture_recognizer.so` 存在
- [ ] `models/mediapipe/gesture_recognizer.task` 存在
- [ ] `cmake ..` 无 `.so not found` 警告
- [ ] `gesture_recognizer_main` 编译成功
- [ ] demo 输出 `_gesture.jpg` 且手势名合理
- [ ] （可选）Android 真机加载 `.so` + `.task` 测试

---

## 8. 常见问题

| 现象 | 原因 | 处理 |
|------|------|------|
| `bazelisk version` 无输出 | 首次下载 Bazel 6.5.0 | 开 `BAZELISK_LOG=debug`，等 2～5 分钟 |
| Bazel 下载 GitHub 依赖 timeout | 网络不通 | 换网络/代理后重跑（有缓存） |
| `opencv2/...` not found | 未跑 setup_opencv | `cd $MP_ROOT && bash ./setup_opencv.sh` |
| cmake 警告 `.so not found` | 未完成步骤 5 | 跑 `build_official_x86.sh` |
| 运行 demo 找不到 `.so` | RPATH/LD_LIBRARY_PATH | 设置 `LD_LIBRARY_PATH=../3rdparty/mediapipe/lib/x86:./lib` |
| 脚本找错 mediapipe 路径 | 未设 MP_ROOT | `export MP_ROOT=$(pwd)/mediapipe` |
| `Ignoring JAVA_HOME... JRE` | JAVA_HOME 指向 JRE | 改为 JDK 11/17 路径 |
| 手势名与 Python demo 不一致 | 阈值/图片差异 | 调 `gesture_threshold`、换同一张图对比 |

---

## 9. 脚本速查

| 脚本 | 用途 |
|------|------|
| `scripts/mediapipe/download_official_model.sh` | 下载 `gesture_recognizer.task` |
| `scripts/mediapipe/build_official_x86.sh` | PC Bazel 编译 + 安装 3rdparty |
| `scripts/mediapipe/build_official_android.sh` | Android Bazel 交叉编译 + 安装 |
| `scripts/mediapipe/install_to_3rdparty.sh` | 仅复制已编译 `.so` + 头文件 |
| `scripts/mediapipe/install_headers_only.sh` | 仅复制头文件（不能替代 .so） |
| `scripts/mediapipe/test_gesture.sh` | 一键 cmake + 跑 demo |

---

## 10. 参考链接

| 资源 | URL |
|------|-----|
| MediaPipe 仓库 | https://github.com/google-ai-edge/mediapipe |
| 安装文档 | https://developers.google.com/mediapipe/framework/getting_started/install |
| Gesture Recognizer | https://developers.google.com/mediapipe/solutions/vision/gesture_recognizer |
| C API 头文件 | `mediapipe/tasks/c/vision/gesture_recognizer/gesture_recognizer.h` |
| Bazel BUILD 目标 | `//mediapipe/tasks/c/vision/gesture_recognizer:libgesture_recognizer.so` |

---

## 11. 最短路径摘要

```
1. 装 JDK 11 + 系统依赖
2. tools/bin/bazelisk + bazelisk version（等到 6.5.0）
3. clone mediapipe@v0.10.21 → export MP_ROOT
4. setup_opencv.sh
5. build_official_x86.sh
6. download_official_model.sh
7. cmake + make gesture_recognizer_main
8. 设 LD_LIBRARY_PATH，跑 demo
9. （可选）build_official_android.sh + JNI
```
