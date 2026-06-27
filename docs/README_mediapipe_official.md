# MediaPipe 官方手势识别接入流程（Bazel + 薄封装）

本文档记录 **AlgProject 接入 MediaPipe 官方 Gesture Recognizer** 的完整流程：用 Bazel 编译 `libgesture_recognizer.so`，在 AlgProject 中做 C API 薄封装，替代当前 ncnn 移植方案。

> 状态：**待实施**（仅流程留存，代码未改造）  
> 当前 ncnn 实现见：`include/mediapipe/`、`src/mediapipe/`、`scripts/mediapipe/download_models.sh`

---

## 1. 方案对比

| 维度 | 官方 MediaPipe（本文档） | 当前 ncnn 移植 |
|------|--------------------------|----------------|
| 构建 | Bazel 编译 `.so`，CMake 链接 | 纯 CMake |
| 推理 | TensorFlow Lite（`.task` 模型） | ncnn（`.param` + `.bin`） |
| 手势分类 | embedding + 官方 TFLite 分类器 | 21 点几何规则 |
| 与 Python/Kotlin 一致性 | 高 | 中（规则近似） |
| 集成难度 | 高 | 低 |
| 产物体积 | 较大 | 较小 |

**推荐策略**：手势识别优先编译单任务库 `libgesture_recognizer.so`；若后续还要 face/pose 等 Tasks，再考虑全量 `libmediapipe.so`。

---

## 2. 总体架构

```mermaid
flowchart LR
  A[MediaPipe 源码] -->|Bazel| B[libgesture_recognizer.so]
  C[gesture_recognizer.task] --> D[models/mediapipe/]
  B --> E[3rdparty/mediapipe/lib/]
  F[官方 C API 头文件] --> G[3rdparty/mediapipe/include/]
  E --> H[GestureRecognizerAPI 薄封装]
  G --> H
  D --> H
  H --> I[CMake demo / JNI]
```

---

## 3. AlgProject 目标目录（实施时创建）

```
AlgProject/
├── 3rdparty/mediapipe/
│   ├── include/                 # 从 mediapipe 仓库复制的 C API 头文件
│   └── lib/
│       ├── x86/libgesture_recognizer.so
│       ├── android_armeabi-v7a/libgesture_recognizer.so
│       └── android_arm64-v8a/libgesture_recognizer.so
├── models/mediapipe/
│   └── gesture_recognizer.task  # 官方打包模型（单文件）
├── scripts/mediapipe/
│   ├── build_official_x86.sh          # 待写
│   ├── build_official_android.sh      # 待写
│   ├── install_to_3rdparty.sh         # 待写
│   └── download_official_model.sh     # 待写
├── include/mediapipe/           # 对外 API 保持不变
│   ├── hand_types.h
│   └── gesture_recognizer_api.h
└── src/mediapipe/
    ├── gesture_recognizer_api_official.cpp   # 待写：调用官方 C API
    └── ...（ncnn 版可保留或 #ifdef 切换）
```

CMake 建议增加选项：

```cmake
option(ALG_MEDIAPIPE_BACKEND "ncnn|official" "official")
```

---

## 4. 阶段一：PC 环境准备（Ubuntu 20.04 / 22.04）

### 4.1 基础依赖

```bash
sudo apt-get update
sudo apt-get install -y \
  git curl wget python3 python3-pip python3-venv \
  build-essential pkg-config \
  libopencv-core-dev libopencv-imgproc-dev libopencv-highgui-dev \
  libopencv-calib3d-dev libopencv-features2d-dev \
  libopencv-imgcodecs-dev libopencv-video-dev libopencv-videoio-dev \
  libopencv-contrib-dev

pip3 install --user numpy
```

### 4.2 安装 Bazelisk

```bash
sudo wget -O /usr/local/bin/bazelisk \
  https://github.com/bazelbuild/bazelisk/releases/latest/download/bazelisk-linux-amd64
sudo chmod +x /usr/local/bin/bazelisk
bazelisk version
```

官方文档：<https://bazel.build/install/ubuntu>

### 4.3 OpenCV 对齐

AlgProject PC 使用 `3rdparty/opencv_x86`（4.7.0），MediaPipe Bazel 默认读系统 OpenCV。

| 方案 | 说明 |
|------|------|
| A | apt 安装 OpenCV 4.x，按官方文档改 `WORKSPACE` + `third_party/opencv_linux.BUILD` |
| B（推荐首次） | 在 MediaPipe 仓库执行 `./setup_opencv.sh`，自动编译并改 WORKSPACE |

---

## 5. 阶段二：获取 MediaPipe 源码

```bash
export MP_ROOT=$HOME/src/mediapipe

git clone --depth 1 --branch v0.10.21 \
  https://github.com/google-ai-edge/mediapipe.git $MP_ROOT

cd $MP_ROOT
```

> **务必固定 tag**（如 `v0.10.21`），避免 master 上 Bazel 规则变动导致编译失败。

### 5.1 验证环境（hello_world）

```bash
cd $MP_ROOT
bazelisk build -c opt --define MEDIAPIPE_DISABLE_GPU=1 \
  mediapipe/examples/desktop/hello_world

./bazel-bin/mediapipe/examples/desktop/hello_world/hello_world
# 期望输出：Hello World!
```

---

## 6. 阶段三：Bazel 编译官方手势库

### 6.1 方案 A（推荐）：单任务库

```bash
cd $MP_ROOT
bazelisk build -c opt \
  --define MEDIAPIPE_DISABLE_GPU=1 \
  --linkopt=-s \
  //mediapipe/tasks/c/vision/gesture_recognizer:libgesture_recognizer.so
```

产物：

```
bazel-bin/mediapipe/tasks/c/vision/gesture_recognizer/libgesture_recognizer.so
```

### 6.2 方案 B：全量 Tasks C 库

```bash
bazelisk build -c opt \
  --define MEDIAPIPE_DISABLE_GPU=1 \
  //mediapipe/tasks/c:mediapipe_linux
```

产物：

```
bazel-bin/mediapipe/tasks/c/libmediapipe.so
```

含 face / hand / pose 等全部 Tasks，体积更大。

### 6.3 编译后自测

```bash
bazelisk test -c opt --define MEDIAPIPE_DISABLE_GPU=1 \
  //mediapipe/tasks/c/vision/gesture_recognizer:gesture_recognizer_test
```

### 6.4 常见编译问题

| 现象 | 处理 |
|------|------|
| `opencv2/core/version.hpp: No such file` | 运行 `./setup_opencv.sh` 或修改 WORKSPACE / opencv_linux.BUILD |
| Bazel 版本不兼容 | 使用 Bazelisk（会读 `.bazelversion`） |
| 首次编译极慢 | 正常，依赖 TFLite / absl / protobuf，约 30min~1h+ |
| GPU 相关报错 | PC 先加 `--define MEDIAPIPE_DISABLE_GPU=1` |

---

## 7. 阶段四：下载官方模型

手势识别只需一个 `.task` 文件（内含 palm + landmark + embedding + canned classifier）：

```bash
mkdir -p /home/qz/project/7_mmpose/AlgProject/models/mediapipe

wget -O /home/qz/project/7_mmpose/AlgProject/models/mediapipe/gesture_recognizer.task \
  https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task
```

**不再需要** ncnn 四套模型（`palm-lite-op`、`hand_lite-op` 等）。

官方模型说明：<https://developers.google.com/mediapipe/solutions/vision/gesture_recognizer>

预置手势类别：

`None`, `Closed_Fist`, `Open_Palm`, `Pointing_Up`, `Thumb_Down`, `Thumb_Up`, `Victory`, `ILoveYou`

---

## 8. 阶段五：安装产物到 AlgProject

```bash
ALG=/home/qz/project/7_mmpose/AlgProject
MP=$HOME/src/mediapipe

# 1. 复制 .so
mkdir -p $ALG/3rdparty/mediapipe/lib/x86
cp $MP/bazel-bin/mediapipe/tasks/c/vision/gesture_recognizer/libgesture_recognizer.so \
   $ALG/3rdparty/mediapipe/lib/x86/

# 2. 复制 C API 头文件
mkdir -p $ALG/3rdparty/mediapipe/include
rsync -a --relative $MP/mediapipe/tasks/c/ \
  $ALG/3rdparty/mediapipe/include/mediapipe/tasks/c/
rsync -a --relative $MP/mediapipe/tasks/c/components/ \
  $ALG/3rdparty/mediapipe/include/mediapipe/tasks/c/components/
```

建议后续封装为 `scripts/mediapipe/install_to_3rdparty.sh`。

### 8.1 关键头文件（薄封装最小依赖）

| 头文件 | 用途 |
|--------|------|
| `mediapipe/tasks/c/vision/gesture_recognizer/gesture_recognizer.h` | 创建 / 推理 / 释放 |
| `mediapipe/tasks/c/vision/gesture_recognizer/gesture_recognizer_result.h` | 结果结构 |
| `mediapipe/tasks/c/vision/core/image.h` | MpImage 构造 |
| `mediapipe/tasks/c/vision/core/image_processing_options.h` | 旋转等预处理 |
| `mediapipe/tasks/c/core/base_options.h` | model_asset_path |
| `mediapipe/tasks/c/core/mp_status.h` | 错误码 |
| `mediapipe/tasks/c/core/common.h` | 公共类型 |

参考实现：`mediapipe/tasks/c/vision/gesture_recognizer/gesture_recognizer_test.cc`

---

## 9. 阶段六：AlgProject 薄封装设计

保留现有 `GestureRecognizerAPI` 对外接口，内部改为调用官方 C API。

### 9.1 初始化（IMAGE 模式）

```cpp
MpGestureRecognizerOptions options{};
options.base_options.model_asset_path = "models/mediapipe/gesture_recognizer.task";
options.running_mode = MP_RUNNING_MODE_IMAGE;
options.num_hands = 2;
options.min_hand_detection_confidence = 0.5f;
options.min_hand_presence_confidence = 0.5f;
options.min_tracking_confidence = 0.5f;
options.canned_gestures_classifier_options.score_threshold = 0.5f;

MpGestureRecognizerPtr recognizer = nullptr;
char* error_msg = nullptr;
MpGestureRecognizerCreate(&options, &recognizer, &error_msg);
```

### 9.2 图像输入与推理

```cpp
// BGR -> RGB（官方要求 RGB / RGBA，C API 不支持 GPU 图像）
cv::Mat rgb;
cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

MpImagePtr mp_image = nullptr;
MpImageCreateFromUint8Data(
    kMpImageFormatSrgb, rgb.cols, rgb.rows,
    rgb.data, rgb.total() * rgb.elemSize(),
    &mp_image, &error_msg);

MpGestureRecognizerResult result{};
MpGestureRecognizerRecognizeImage(recognizer, mp_image, nullptr, &result, &error_msg);
```

### 9.3 结果解析

| 官方字段 | 映射到 AlgProject |
|----------|-------------------|
| `result.gestures[i].categories[0].category_name` | `MpGestureResult.gesture_name` |
| `result.gestures[i].categories[0].score` | `MpGestureResult.gesture_score` |
| `result.handedness[i].categories[0].category_name` | `MpHandResult.handedness` |
| `result.hand_landmarks[i].landmarks[j].x/y` | `MpHandResult.landmarks[j]`（需 × width/height 转像素） |
| `result.hand_landmarks[i].landmarks[j].z` | `MpHandResult.landmarks[j].z` |

> **注意**：官方 `hand_landmarks` 为归一化坐标 [0, 1]；当前 ncnn 版为像素坐标。封装层必须做坐标转换，否则 demo 绘制会错位。

### 9.4 资源释放

```cpp
MpGestureRecognizerCloseResult(&result);
MpImageFree(mp_image);
MpGestureRecognizerClose(recognizer, &error_msg);
// 错误信息用 MpErrorFree(error_msg) 释放
```

### 9.5 Running Mode 选择

| 模式 | 适用场景 |
|------|----------|
| `MP_RUNNING_MODE_IMAGE` | 单张图 / batch demo（**先实现这个**） |
| `MP_RUNNING_MODE_VIDEO` | 视频帧，需递增 `timestamp_ms` |
| `MP_RUNNING_MODE_LIVE_STREAM` | 相机流，需注册 `result_callback` |

### 9.6 模块职责

| 模块 | 职责 |
|------|------|
| `GestureRecognizerAPI` | Init / Recognize / SetNumThreads，对外不变 |
| `mp_result_converter.cpp` | 官方 C 结构 → `MpHandResult` / `MpGestureResult` |
| `mp_image_adapter.cpp` | `cv::Mat` BGR/NV12 → `MpImageCreateFromUint8Data` |

---

## 10. 阶段七：CMake 接入要点

```cmake
option(ALG_MEDIAPIPE_BACKEND "ncnn|official" "official")

if(ALG_MEDIAPIPE_BACKEND STREQUAL "official")
    set(MEDIAPIPE_LIB_DIR ${CMAKE_SOURCE_DIR}/3rdparty/mediapipe/lib/x86)
    set(MEDIAPIPE_INC_DIR ${CMAKE_SOURCE_DIR}/3rdparty/mediapipe/include)

    add_library(gesture_recognizer_api SHARED
        src/mediapipe/gesture_recognizer_api_official.cpp
        src/mediapipe/hand_types.cpp
        src/mediapipe/mp_result_converter.cpp
    )
    target_include_directories(gesture_recognizer_api PRIVATE ${MEDIAPIPE_INC_DIR})
    target_link_libraries(gesture_recognizer_api PRIVATE
        ${MEDIAPIPE_LIB_DIR}/libgesture_recognizer.so
        ${OpenCV_LIBRARIES}
    )
    set_target_properties(gesture_recognizer_api PROPERTIES
        BUILD_RPATH ${MEDIAPIPE_LIB_DIR}
        INSTALL_RPATH ${MEDIAPIPE_LIB_DIR}
    )
else()
    # 保留现有 ncnn 实现（hand_landmarker + gesture_classifier）
endif()
```

### 10.1 运行 demo

```bash
export LD_LIBRARY_PATH=/home/qz/project/7_mmpose/AlgProject/3rdparty/mediapipe/lib/x86:$LD_LIBRARY_PATH

./build_person/bin/mediapipe/gesture_recognizer_main demo.jpg
```

### 10.2 需同步修改的文件

- `CMakeLists.txt`（PC）
- `CMakeLists_armv7.txt` / `CMakeLists_armv8.txt` / `CMakeLists_arnv80703.txt`（Android）
- `models/README.md`（模型说明改为 `.task`）

---

## 11. 阶段八：Android 交叉编译

AlgProject Android 使用 `armeabi-v7a` / `arm64-v8a`，需单独 Bazel 编译。

### 11.1 环境

```bash
export ANDROID_HOME=/path/to/android-sdk
export ANDROID_NDK_HOME=/home/qz/project/7_mmpose/AlgProject/3rdparty/android-ndk-r27c-linux

cd $MP_ROOT
bash ./setup_android_sdk_and_ndk.sh
```

### 11.2 编译 arm64-v8a

```bash
bazelisk build -c opt --config=android_arm64 \
  --define MEDIAPIPE_DISABLE_GPU=1 \
  //mediapipe/tasks/c/vision/gesture_recognizer:libgesture_recognizer.so
```

### 11.3 编译 armeabi-v7a

```bash
bazelisk build -c opt --config=android_arm \
  --define MEDIAPIPE_DISABLE_GPU=1 \
  //mediapipe/tasks/c/vision/gesture_recognizer:libgesture_recognizer.so
```

> 具体 `--config=` 名称以 MediaPipe 对应版本的 `.bazelrc` 为准。

### 11.4 安装路径

```
3rdparty/mediapipe/lib/android_arm64-v8a/libgesture_recognizer.so
3rdparty/mediapipe/lib/android_armeabi-v7a/libgesture_recognizer.so
```

### 11.5 Android 注意

- Tasks **C API 在 NDK 侧主要为 CPU**（GPU 输入图像会报错）。
- `gesture_recognizer.task` 需打进 APK assets 或部署到可读绝对路径。
- JNI 继续包 `GestureRecognizerAPI`，模式参考现有 `hand_detector_jni.cpp`。

---

## 12. 验证清单

按顺序执行：

- [ ] Bazel `gesture_recognizer_test` 通过
- [ ] 独立最小 C++ 程序（MediaPipe 仓库外）能加载 `.so` + `.task` 并打印手势名
- [ ] AlgProject `gesture_recognizer_main` 输出 `_gesture.jpg`
- [ ] 与 Python 官方 sample 或 ncnn 版对比同一批图
- [ ] Android 真机：加载 `.so` + `.task`，BGR/NV12 各测一次
- [ ] `LD_LIBRARY_PATH` / APK 打包路径在 release 包中正确

---

## 13. 与现有 ncnn 代码的关系

| 文件 | 官方方案下 |
|------|-----------|
| `hand_landmarker.cpp` | 可删除或 `#ifdef ALG_MEDIAPIPE_BACKEND_NCNN` |
| `hand_landmark_detect.cpp` | 同上 |
| `gesture_classifier.cpp` | 可删除（官方 TFLite 分类器替代） |
| `hand_types.h` | **保留** |
| `gesture_recognizer_api.h` | **保留** |
| `scripts/mediapipe/download_models.sh` | 改为下载 `.task`，或新增 `download_official_model.sh` |
| `workspace/mediapipe/gesture_recognizer_main.cpp` | 基本不变，仅链新后端 |

---

## 14. 工作量与风险

| 项 | 预估 |
|----|------|
| PC x86 首次 Bazel 编译 | 0.5 ~ 2 天 |
| 薄封装 + CMake + demo | 0.5 ~ 1 天 |
| Android 双 ABI + JNI | 1 ~ 3 天 |
| 双构建体系长期维护 | 持续成本 |

**主要风险**：

1. Bazel + CMake 双体系，CI 复杂度高  
2. `libgesture_recognizer.so` 静态链 TFLite/absl，体积明显大于 ncnn  
3. MediaPipe 版本升级需重新 Bazel 编译并回归  
4. C API 不支持 GPU 输入图像  

---

## 15. 建议实施顺序（最短路径）

```
1. PC 装 Bazelisk + OpenCV，clone mediapipe@v0.10.21
2. hello_world 编译运行通过
3. 编译 libgesture_recognizer.so + gesture_recognizer_test 通过
4. 下载 gesture_recognizer.task → models/mediapipe/
5. install_to_3rdparty.sh 复制 .so + 头文件
6. 写独立最小 C++ 验证程序（不碰 AlgProject）
7. 改 AlgProject 薄封装 + CMake ALG_MEDIAPIPE_BACKEND 选项
8. PC demo 通过后，做 Android Bazel 交叉编译
9. 接 JNI，决定是否移除 ncnn 后端
```

---

## 16. 参考链接

| 资源 | URL |
|------|-----|
| MediaPipe 仓库 | https://github.com/google-ai-edge/mediapipe |
| 安装文档 | https://developers.google.com/mediapipe/framework/getting_started/install |
| Gesture Recognizer 指南 | https://developers.google.com/mediapipe/solutions/vision/gesture_recognizer |
| C API 头文件 | `mediapipe/tasks/c/vision/gesture_recognizer/gesture_recognizer.h` |
| C API 单测 | `mediapipe/tasks/c/vision/gesture_recognizer/gesture_recognizer_test.cc` |
| Bazel BUILD（单任务 .so） | `mediapipe/tasks/c/vision/gesture_recognizer/BUILD` |
| ncnn 移植参考 | https://github.com/FeiGeChuanShu/ncnn-Android-mediapipe_hand |
| libmediapipe 社区封装 | https://github.com/cpvrlab/libmediapipe |

---

## 17. 待办脚本（实施时创建）

| 脚本 | 作用 |
|------|------|
| `scripts/mediapipe/build_official_x86.sh` | Bazel 编译 PC 版 `.so` |
| `scripts/mediapipe/build_official_android.sh` | Bazel 交叉编译 Android `.so` |
| `scripts/mediapipe/download_official_model.sh` | 下载 `gesture_recognizer.task` |
| `scripts/mediapipe/install_to_3rdparty.sh` | 复制 `.so` + 头文件到 `3rdparty/mediapipe/` |
