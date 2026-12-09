# MediaPipe 官方 Gesture Recognizer 移植指南

AlgProject 使用 **MediaPipe Tasks 官方 C API** 实现手势识别，替代已弃用的 ncnn 移植方案。

| 项 | 说明 |
|----|------|
| MediaPipe 版本 | **v0.10.21**（固定 tag，勿用 master） |
| 推理后端 | TensorFlow Lite（单文件 `.task`） |
| 官方库 | `libgesture_recognizer.so`（Bazel 编译） |
| AlgProject 封装 | `GestureRecognizerAPI` → 官方 C API 薄封装 |
| CMake 开关 | `ALG_MEDIAPIPE_OFFICIAL=ON`（默认开启） |
| 模型来源 | 官方 `gesture_recognizer.task`，掌检测、21 点和手势分类在同一个文件里 |

权重来自 [MediaPipe Gesture Recognizer](https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer)，代码仓库 [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) v0.10.21。下载脚本：`scripts/mediapipe/download_official_model.sh`。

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
│   └── third_party/
│       ├── opencv_linux.BUILD          # PC apt OpenCV（include/opencv4）
│       └── opencv_android_mobile.BUILD # Android opencv-mobile 静态库 + OpenMP
├── tools/bin/bazelisk                  # Bazelisk 可执行文件
├── 3rdparty/
│   ├── opencv-mobile-4.11.0-android/   # Android Bazel 用（静态库，勿删）
│   ├── android-ndk-r27c-linux/         # Android NDK（建议 r26d，r27 可用）
│   └── mediapipe/
│       ├── include/mediapipe/tasks/c/  # 官方 C API 头文件
│       └── lib/
│           ├── x86/libgesture_recognizer.so
│           ├── android_arm64-v8a/libgesture_recognizer.so
│           └── android_armeabi-v7a/libgesture_recognizer.so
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
| 网络 | 需能访问 `releases.bazel.build`、`github.com`（PC 首次编译） |
| PC OpenCV | **apt 系统 OpenCV 4.x**（`/usr/include/opencv4`，见步骤 4） |
| Android OpenCV | 本地 **`3rdparty/opencv-mobile-4.11.0-android`**（不下载官方 zip） |
| Android NDK | `3rdparty/android-ndk-r27c-linux`（MediaPipe 官方推荐 r18–r26，r27 本仓库已验证可用） |
| Android SDK | `$HOME/Android/Sdk`（Android Studio 安装即可） |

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

### 步骤 4：配置 PC OpenCV（apt 方案，推荐）

AlgProject **不跑** `setup_opencv.sh` 源码编译 OpenCV，而是用系统 apt 包 + Bazel `linux_opencv` 指向 `/usr`。

#### 4.1 安装 apt OpenCV 开发包

```bash
sudo apt-get install -y \
  libopencv-core-dev libopencv-imgproc-dev libopencv-video-dev \
  libopencv-imgcodecs-dev libopencv-videoio-dev libopencv-contrib-dev
```

**检查点：**

```bash
ls /usr/include/opencv4/opencv2/opencv.hpp
```

#### 4.2 确认 WORKSPACE 中 `linux_opencv` 指向 `/usr`

`mediapipe/WORKSPACE` 中应为（本仓库已改好）：

```python
new_local_repository(
    name = "linux_opencv",
    build_file = "@//third_party:opencv_linux.BUILD",
    path = "/usr",
)
```

若仍是 `path = "/usr/local"`，说明走了源码 OpenCV 方案，需改回 `/usr` 或改用 apt。

#### 4.3 确认 `opencv_linux.BUILD` 启用 OpenCV 4 头文件

`mediapipe/third_party/opencv_linux.BUILD` 中 **不要** 注释掉 `include/opencv4/` 行（本仓库已改好）：

```python
hdrs = glob(["include/opencv4/opencv2/**/*.h*"]),
includes = ["include/opencv4/"],
```

`build_official_x86.sh` 启动时会自动检查上述两项，未通过会直接报错退出。

> **注意：** demo 运行时只能加载 **一套** OpenCV。CMake 已用 `alg_gesture_use_system_opencv()` 链 apt `.so`，避免与 `3rdparty/opencv_x86` 混用导致 segfault。验证：`ldd gesture_recognizer_main | grep opencv` 应只有 `.4.2` 等系统库，无 `.407`。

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

## 5. Android 移植步骤

### 5.1 前置条件

| 依赖 | 路径 / 说明 |
|------|-------------|
| NDK | `3rdparty/android-ndk-r27c-linux`，`export ANDROID_NDK_HOME=...` |
| SDK | `$HOME/Android/Sdk`，`export ANDROID_HOME=...` |
| OpenCV | `3rdparty/opencv-mobile-4.11.0-android`（AlgProject 已有，含 arm64-v8a / armeabi-v7a 静态库） |
| MediaPipe 源码 | `mediapipe/`（v0.10.21） |
| Bazelisk | `tools/bin/bazelisk` |

**环境变量（建议写入 shell 或脚本）：**

```bash
cd ~/project/7_mmpose/AlgProject

export MP_ROOT="$(pwd)/mediapipe"
export ANDROID_NDK_HOME="$(pwd)/3rdparty/android-ndk-r27c-linux"
export ANDROID_HOME="$HOME/Android/Sdk"
export PATH="$(pwd)/tools/bin:$PATH"
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64   # 必须是 JDK
```

### 5.2 WORKSPACE 补丁（首次 Android 编译前）

`setup_android_sdk_and_ndk.sh` 在已设置 `ANDROID_HOME` + `ANDROID_NDK_HOME` 时会**直接退出**，不会写入 WORKSPACE。  
`build_official_android.sh` 会自动追加以下段（若尚未存在）：

```python
# --- AlgProject: android SDK/NDK for Bazel ---
android_sdk_repository(name = "androidsdk", path = ".../Android/Sdk")
android_ndk_repository(name = "androidndk", api_level = 21, path = ".../android-ndk-r27c-linux")
bind(name = "android/crosstool", actual = "@androidndk//:toolchain")
```

**Android OpenCV：** 使用本地 opencv-mobile，**不**从 GitHub 下载 `opencv-4.10.0-android-sdk.zip`。  
`mediapipe/WORKSPACE` 中 `android_opencv` 应为：

```python
new_local_repository(
    name = "android_opencv",
    build_file = "@//third_party:opencv_android_mobile.BUILD",
    path = ".../3rdparty/opencv-mobile-4.11.0-android",
)
```

对应 BUILD 文件 `mediapipe/third_party/opencv_android_mobile.BUILD` 会链接静态 `.a`，并加 **OpenMP** 选项（与 opencv-mobile CMake 一致）：

```
-fopenmp -static-openmp
```

若链接报 `__kmpc_*` / `omp_*` undefined symbol，确认 BUILD 中已有上述 `linkopts`。

### 5.3 交叉编译

**同一时刻只跑一个 Bazel 构建**（不要 nohup 多开，否则会 `Another command is running` 或卡在 Analyzing）。

```bash
cd ~/project/7_mmpose/AlgProject

# arm64-v8a（64 位）
bash scripts/mediapipe/build_official_android.sh android_arm64

# armeabi-v7a（32 位）
bash scripts/mediapipe/build_official_android.sh android_arm
```

脚本会依次：

1. 检查 `opencv-mobile-4.11.0-android` 存在  
2. 确保 WORKSPACE 含 `androidsdk` + `androidndk`  
3. 终止已有 gesture 构建并 `bazelisk shutdown`  
4. `bazelisk build --config=android_arm64|android_arm`（**不要**加 `MEDIAPIPE_DISABLE_GPU=1`，会与 Android 配置冲突）  
5. `install_to_3rdparty.sh` 安装到 `3rdparty/mediapipe/lib/`

**耗时：** 某 ABI 首次约 30min～1h+（与 PC 类似）；换 ABI 或增量 rebuild 通常更快（约 2min 量级，依赖缓存）。

**检查点：**

```bash
ls -lh 3rdparty/mediapipe/lib/android_arm64-v8a/libgesture_recognizer.so
ls -lh 3rdparty/mediapipe/lib/android_armeabi-v7a/libgesture_recognizer.so
```

**手动 Bazel（等价）：**

```bash
cd "$MP_ROOT"
bazelisk build -c opt --config=android_arm64 \
  //mediapipe/tasks/c/vision/gesture_recognizer:libgesture_recognizer.so
cd ~/project/7_mmpose/AlgProject
bash scripts/mediapipe/install_to_3rdparty.sh android_arm64
```

**WORKSPACE / OpenCV 源变更后建议清缓存：**

```bash
cd "$MP_ROOT"
bazelisk shutdown
bazelisk clean --expunge
```

### 5.4 AlgProject Android 编译

使用对应 CMakeLists：

- `CMakeLists_armv7.txt` → armeabi-v7a
- `CMakeLists_armv8.txt` → arm64-v8a

需确保 CMake 中 `ALG_MEDIAPIPE_LIB_SUBDIR` 与 ABI 目录一致，并链接对应 `.so`。

### 5.5 Android 部署注意

- `gesture_recognizer.task` 需打进 APK assets 或拷贝到可读绝对路径  
- 按 ABI 加载对应目录下的 `libgesture_recognizer.so`（与 `libgesture_recognizer_api.so` 一起打包）  
- **Tasks C API 无 GPU delegate 字段**，运行时默认 **CPU**；`.so` 内可含 GPU 代码，但 AlgProject 封装 `SetUseGPU()` 为 no-op  
- JNI 层继续封装 `GestureRecognizerAPI`，`Init()` 传入 `.task` 绝对路径  

### 5.6 Android 常见问题

| 现象 | 处理 |
|------|------|
| `Another command (pid=...) is running` | 勿并行构建；`pkill -f bazelisk` + `cd $MP_ROOT && bazelisk shutdown` 后重试 |
| 长时间 `Analyzing ... (0 packages loaded)` | 多进程死锁或网络拉依赖失败；shutdown 后单进程重跑；必要时 VPN |
| 下载 `opencv-4.10.0-android-sdk.zip` 失败 | 确认 WORKSPACE 已改为本地 `opencv-mobile` + `opencv_android_mobile.BUILD` |
| `cc_toolchain_suite ... arm64-v8a` | WORKSPACE 缺少 `android_ndk_repository` / `bind(android/crosstool)` |
| `__kmpc_*` / `omp_*` undefined symbol | `opencv_android_mobile.BUILD` 加 `-fopenmp -static-openmp` |
| `Ignoring JAVA_HOME... JRE` | `JAVA_HOME` 指向 JDK 11/17，不是 JRE |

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
- [ ] （Android）`lib/android_arm64-v8a/`、`lib/android_armeabi-v7a/` 各有一份 `.so`
- [ ] `3rdparty/opencv-mobile-4.11.0-android` 存在
- [ ] `models/mediapipe/gesture_recognizer.task` 存在
- [ ] `cmake ..` 无 `.so not found` 警告
- [ ] `gesture_recognizer_main` 编译成功
- [ ] demo 输出 `_gesture.jpg` 且手势名合理
- [ ] （可选）Android 真机加载对应 ABI 的 `.so` + `.task` 测试

---

## 8. 常见问题

| 现象 | 原因 | 处理 |
|------|------|------|
| `bazelisk version` 无输出 | 首次下载 Bazel 6.5.0 | 开 `BAZELISK_LOG=debug`，等 2～5 分钟 |
| Bazel 下载 GitHub 依赖 timeout | 网络不通 | 换网络/代理后重跑（有缓存） |
| `opencv2/...` not found（PC） | 未装 apt OpenCV 或 BUILD 未改 | 步骤 4.1～4.3；**不要**只跑 `setup_opencv.sh` |
| demo segfault / `missing output array` | 加载两套 OpenCV（apt + 3rdparty） | `ldd gesture_recognizer_main \| grep opencv` 只应见系统 4.2 |
| cmake 警告 `.so not found` | 未完成步骤 5 | 跑 `build_official_x86.sh` |
| 运行 demo 找不到 `.so` | RPATH/LD_LIBRARY_PATH | `LD_LIBRARY_PATH=../3rdparty/mediapipe/lib/x86:./lib` |
| 脚本找错 mediapipe 路径 | 未设 MP_ROOT | `export MP_ROOT=$(pwd)/mediapipe` |
| `Ignoring JAVA_HOME... JRE` | JAVA_HOME 指向 JRE | 改为 JDK 11/17 路径 |
| Android `Another command is running` | 并行 Bazel | 见 §5.6 |
| Android OpenMP 链接错误 | opencv-mobile 需 OpenMP | 见 `opencv_android_mobile.BUILD` |
| 手势名与 Python demo 不一致 | 阈值/图片差异 | 调 `gesture_threshold`、换同一张图对比 |

---

## 9. 脚本速查

| 脚本 | 用途 |
|------|------|
| `scripts/mediapipe/download_official_model.sh` | 下载 `gesture_recognizer.task` |
| `scripts/mediapipe/build_official_x86.sh` | PC Bazel 编译 + 安装 3rdparty |
| `scripts/mediapipe/build_official_android.sh` | Android Bazel（`android_arm64` / `android_arm`）+ 安装 |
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

**PC x86：**

```
1. 装 JDK 11 + apt OpenCV 开发包
2. tools/bin/bazelisk + bazelisk version（等到 6.5.0）
3. clone mediapipe@v0.10.21 → export MP_ROOT
4. 确认 opencv_linux.BUILD + WORKSPACE linux_opencv=/usr
5. build_official_x86.sh
6. download_official_model.sh
7. cmake -DBUILD_FOR_ANDROID=OFF -DALG_MEDIAPIPE_OFFICIAL=ON && make gesture_recognizer_main
8. LD_LIBRARY_PATH=../3rdparty/mediapipe/lib/x86:./lib，跑 demo
```

**Android（arm64 + v7）：**

```
1. 确认 3rdparty/opencv-mobile-4.11.0-android、android-ndk、Android/Sdk
2. export MP_ROOT / ANDROID_NDK_HOME / ANDROID_HOME / PATH
3. build_official_android.sh android_arm64
4. build_official_android.sh android_arm
5. 产物在 3rdparty/mediapipe/lib/android_* / JNI 集成
```
