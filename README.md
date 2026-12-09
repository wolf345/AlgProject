# AlgProject

在 PC 和 Android 上跑的视觉算法工程。人脸、人体姿态、手部、行人重识别和属性、人流量、场景变化、开放词汇检测、点提示分割都在这里。推理后端以 [ncnn](https://github.com/Tencent/ncnn) 为主，RTMO 的 MNN 后端、MobileSAM 使用 [MNN](https://github.com/alibaba/MNN)，手势识别使用 MediaPipe Tasks。

算法说明、模型来源和脚本索引：

| 想看什么 | 去哪 |
|----------|------|
| 各模块算法流程 | [docs/README.md](docs/README.md) |
| 权重从哪来、许可看哪 | [models/README.md](models/README.md) |
| 怎么编译、怎么跑 demo | [scripts/README.md](scripts/README.md) |
| 每个 demo 的参数 | [workspace/README.md](workspace/README.md) |

## 模块

| 模块 | 做什么 | 文档 |
|------|--------|------|
| 人脸 | SCRFD 检测，106 / 68 点，识别，性别年龄，活体，表情和配饰 | [docs/face](docs/face/README.md) |
| 人体姿态 | RTMDet + RTMPose，两阶段，COCO 17 点 | [docs/pose](docs/pose/README.md) |
| RTMO | 单阶段姿态，backbone 推理，DCC 在 C++ | [docs/rtmo](docs/rtmo/README.md) |
| YOLO11-Pose / YOLO26-Pose | Ultralytics 单阶段框 + 17 点 | [docs/yolo11_pose](docs/yolo11_pose/README.md) · [docs/yolo26_pose](docs/yolo26_pose/README.md) |
| YOLO-World | 开放词汇检测，换类别时重新导出 ncnn | [docs/yolo_world](docs/yolo_world/README.md) |
| MobileSAM | 点提示分割 | [docs/mobile_sam](docs/mobile_sam/README.md) |
| 手部 | YoloFastest 检测 + RTMPose 21 点 | [docs/hand_pose](docs/hand_pose/README.md) |
| 手势 | MediaPipe Gesture Recognizer | [docs/mediapipe](docs/mediapipe/README.md) |
| 行人 ReID | YOLO26-reid，512 维特征 | [docs/reid](docs/reid/README.md) |
| 行人属性 | 路口八属性，以及 PP-Human 26 属性 | [docs/person_attr](docs/person_attr/README.md) |
| 人流量 | NanoDet / YOLO-Fastest 人体检测 | [docs/people_counting](docs/people_counting/README.md) |
| 场景 | 帧差、相似度、去重 | [docs/scene](docs/scene/README.md) |

## 克隆

```bash
git lfs install
git clone https://github.com/wolf345/AlgProject.git
cd AlgProject
git lfs pull
```

这两个文件在 Git LFS 里，没装 LFS 时克隆下来只是指针：

- `models/face/mivolo-v2-d1-384-opt.bin`
- `models/face/intermediate/mivolo/mivolo-v2-d1-384.onnx`

图片、视频、`demo_dataset/`、编译目录和 Android NDK 不在仓库里。跑 demo 时自己准备一张图，把路径传给 `scripts/<模块>/test_*.sh`。

## 编译

需要 CMake 3.5 以上、支持 C++14 的编译器。OpenCV、ncnn、Eigen 已放在 `3rdparty/`。PC 上 CMake 默认 `BUILD_FOR_ANDROID=ON`，本机编译要显式关掉。

```bash
bash scripts/build/build_person.sh
# 等价于：
# cmake -S . -B build_person -DBUILD_FOR_ANDROID=OFF
# cmake --build build_person -j
```

Android：

```bash
bash scripts/build/build_alg_android.sh
```

编完后可执行文件在 `build_person/bin/<模块>/`。例如：

```bash
bash scripts/face/test_face_detect.sh /path/to/image.jpg
bash scripts/pose/test_pose.sh 1 /path/to/image.jpg
```

RTMO 的 MNN 后端和 MobileSAM 需要 MNN 源码。仓库里的 `3rdparty/MNN` 是开发机上的符号链接，换一台机器后打不开。这时把该路径换成上游源码再编译：

```bash
rm -f 3rdparty/MNN
git clone --depth 1 https://github.com/alibaba/MNN.git 3rdparty/MNN
bash scripts/build/build_mnn_x86.sh
```

根目录的 `mediapipe` 只记录了上游一次提交，没有 submodule 地址，克隆后是空的。手势识别用的是 `3rdparty/mediapipe` 里的预编译库和 `models/mediapipe/gesture_recognizer.task`。

## 模型

部署用的 `.param` / `.bin` / `.mnn` / `.task` 在 `models/<模块>/`。原始 ONNX 也在对应目录里。带 `pnnx`、`sim`、`cache`、`archive` 的中间转换产物没有放进仓库。

每个权重的上游仓库和论文见 [models/README.md](models/README.md)。重新导出的脚本在 `scripts/<模块>/`。`scripts/face/convert_*_pnnx.sh` 里，InsightFace buffalo 系列会去调用本仓库外面的 `../face` 工程，公开克隆里没有这个目录；FairFace、FastFace、retail-0013、MiVOLO、静默活体的脚本可以在本仓库里单独跑。

## 第三方与许可

`3rdparty/` 里的 ncnn、Eigen、OpenCV、ByteTrack、MediaPipe 预编译库保留各自上游的许可。`models/` 里的权重来自多个公开项目，使用范围以 [models/README.md](models/README.md) 里的链接为准。

本仓库源码还没有单独的 `LICENSE` 文件。
