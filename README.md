# AlgProject

Linux x86_64 和 Android 上的视觉推理工程。提供 C++ 动态库，PC 上另有命令行 demo，Android 上部分模块有 Java 接口。

## 平台

| 平台 | 产物 | 说明 |
|------|------|------|
| Linux x86_64 | `lib*_api.so` 和 `build_person/bin/<模块>/` 下的 demo | 默认 CPU。可选 ncnn Vulkan、MNN OpenCL |
| Android armeabi-v7a，API 21 | 各模块 `lib*_api.so` | 使用仓库里的 ncnn Vulkan 包和 opencv-mobile。当前脚本和预编译库是 32 位 armeabi-v7a |

Java 接口目前有三套：人体姿态 `PoseDetectAPI`、人流量 `footfallEng`、RTMO 的 MNN 接口。其余模块在 Android 上通过 C++ 库调用。

## 推理后端

| 后端 | 覆盖的模型 | 计算设备 |
|------|------------|----------|
| [ncnn](https://github.com/Tencent/ncnn) | 人脸全套、RTMDet、RTMPose、RTMO、YOLO11-Pose、YOLO26-Pose、YOLO-World、手部、ReID、行人属性、人流量检测 | CPU。Android 构建打开了 Vulkan。PC 另编 Vulkan 后，YOLO11-Pose、YOLO26-Pose、RTMO、YOLO-World 的 demo 可用 `ALG_USE_GPU=1` |
| [MNN](https://github.com/alibaba/MNN) | RTMO、MobileSAM | Android 用 Vulkan，PC 用 OpenCL |
| MediaPipe Tasks | 手势识别 | 官方 `libgesture_recognizer.so`，内部是 TFLite |
| OpenCV | 帧差、场景相似度、去重 | CPU，无神经网络 |

## 模型

权重在 `models/<模块>/`。来源和许可见 [models/README.md](models/README.md)。

### 人脸，ncnn

检测框和 5 个关键点来自 SCRFD。后面的任务都在这个框上裁剪。

| 任务 | 模型 |
|------|------|
| 检测 + 5 点 | SCRFD-500MF，`det_500m` |
| 106 点 | `2d106det` |
| 68 点 3D，头部姿态 | `1k3d68` |
| 识别，512 维 | MobileFaceNet `w600k_mbf`，ResNet50 `w600k_r50`。两套特征分开比对 |
| 性别、年龄 | InsightFace `genderage`；FastFace large / small / teacher；OpenVINO `age-gender-retail-0013`；MiVOLO v2 `mivolo-v2-d1-384` |
| 人种、性别、年龄段 | FairFace ResNet34 |
| 静默活体 | MiniFASNetV2 + MiniFASNetV1SE。类别为打印、真人、翻拍 |
| 表情 | HSEmotion，AffectNet 8 类 |
| 眼镜、墨镜、口罩、睁眼 | FaceAttribNet |

### 人体、手、场景

| 任务 | 模型 | 推理 |
|------|------|------|
| 行人检测 + COCO 17 点，两阶段 | RTMDet-nano `person-det-nano`，RTMPose-t / RTMPose-s | ncnn |
| 单阶段 17 点 | RTMO-t。backbone 推理，DCC 后处理在 C++ | ncnn，以及 MNN |
| 单阶段 17 点 | YOLO11n-Pose，YOLO26n-Pose | ncnn |
| 开放词汇检测 | YOLOv8s-Worldv2。换类别时重新导出 ncnn | ncnn |
| 点提示分割 | MobileSAM，encoder 与 decoder 分开 | MNN |
| 手部框 + 21 点 | YoloFastest + RTMPose-m | ncnn |
| 手势 | Gesture Recognizer，掌检测、21 点和分类在同一个 `.task` | MediaPipe |
| 行人 ReID，512 维 | YOLO26n-reid，YOLO26m-reid。人体框用 NanoDet | ncnn |
| 行人属性 | 路口模型 crossroad-0230（八类属性）；PP-LCNet、PP-HGNet（26 类） | ncnn |
| 人流量检测 | NanoDet-Plus，YOLO-Fastest | ncnn |
| 场景变化 | 帧差、多指标相似度、去重、成对比较 | OpenCV |

## 编译

依赖 CMake 3.5 和 C++14。OpenCV、ncnn、Eigen 在 `3rdparty/`。PC 编译要关掉默认的 Android 开关：

```bash
bash scripts/build/build_person.sh
bash scripts/face/test_face_detect.sh /path/to/image.jpg
```

Android 需要本机安装 NDK，工具链路径按脚本里的 `3rdparty/android-ndk-r27c-linux`：

```bash
bash scripts/build/build_alg_android.sh
```

RTMO 的 MNN 后端和 MobileSAM 需要 MNN 源码。`3rdparty/MNN` 在仓库里是开发机符号链接时，换成上游源码再编译：

```bash
rm -f 3rdparty/MNN
git clone --depth 1 https://github.com/alibaba/MNN.git 3rdparty/MNN
bash scripts/build/build_mnn_x86.sh
```

手势库使用 `3rdparty/mediapipe` 里的预编译文件和 `models/mediapipe/gesture_recognizer.task`。

## 获取代码

```bash
git lfs install
git clone git@github.com:wolf345/AlgProject.git
```

MiVOLO 的 `mivolo-v2-d1-384-opt.bin` 和原始 onnx 随仓库提供，由 Git LFS 存放。图片、视频和 `demo_dataset/` 需要自己准备。

## 文档

| 内容 | 位置 |
|------|------|
| 各模块算法流程 | [docs/README.md](docs/README.md) |
| 权重来源 | [models/README.md](models/README.md) |
| 编译脚本和 demo 脚本 | [scripts/README.md](scripts/README.md) |
| demo 参数 | [workspace/README.md](workspace/README.md) |
| 姿态 Java / C++ API | [docs/pose/android_api.md](docs/pose/android_api.md) |
| 人流量 Java API | [docs/people_counting/android_api.md](docs/people_counting/android_api.md) |

`3rdparty/` 中的 ncnn、Eigen、OpenCV、ByteTrack、MediaPipe 沿用各自上游许可。模型权重的许可见 [models/README.md](models/README.md)。本仓库源码还没有单独的 `LICENSE` 文件。
