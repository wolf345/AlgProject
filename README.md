# AlgProject

Linux x86_64 和 Android 上的视觉推理工程。提供 C++ 动态库，PC 上另有命令行 demo，Android 上部分模块有 Java 接口。

## 平台

| 平台 | 产物 | 说明 |
|------|------|------|
| Linux x86_64 | `lib*_api.so` 和 `build_person/bin/<模块>/` 下的 demo | 默认 CPU。可选 ncnn Vulkan、MNN OpenCL |
| Android armeabi-v7a，API 21 | 各模块 `lib*_api.so` | 使用仓库里的 ncnn Vulkan 包和 opencv-mobile。当前脚本和预编译库是 32 位 armeabi-v7a |

Java 接口目前有三套：人体姿态 `PoseDetectAPI`、人流量 `footfallEng`、RTMO 的 MNN 接口。其余模块在 Android 上通过 C++ 库调用。

## 推理后端

每个模型用哪一种，见下面的模型表。

| 后端 | 计算设备 |
|------|----------|
| [ncnn](https://github.com/Tencent/ncnn) | CPU。Android 构建带 Vulkan。PC 另编 Vulkan 后，YOLO11n-Pose、YOLO26n-Pose、RTMO-t、YOLOv8s-Worldv2 的 demo 可用 `ALG_USE_GPU=1` |
| [MNN](https://github.com/alibaba/MNN) | Android 用 Vulkan，PC 用 OpenCL |
| MediaPipe Tasks | 官方 `libgesture_recognizer.so`，内部是 TFLite |
| OpenCV | CPU |

## 模型

一行一个模型。权重在 `models/` 下的对应路径，来源和许可见 [models/README.md](models/README.md)。

| 模型 | 权重 | 推理 | 输出 |
|------|------|------|------|
| SCRFD-500MF | `face/det_500m` | ncnn | 人脸框、5 点。其他人脸模型在这个框上裁剪 |
| InsightFace 2d106det | `face/2d106det` | ncnn | 106 点 |
| InsightFace 1k3d68 | `face/1k3d68` | ncnn | 68 点 3D，pitch / yaw / roll |
| InsightFace genderage | `face/genderage` | ncnn | 性别、年龄 |
| FastFace-Large | `face/fastface-large-128` | ncnn | 性别、年龄 |
| FastFace-Small | `face/fastface-small-112` | ncnn | 性别、年龄 |
| FastFace-Teacher | `face/fastface-teacher-v2s-128` | ncnn | 性别、年龄 |
| age-gender-recognition-retail-0013 | `face/age-gender-retail-0013` | ncnn | 性别、年龄 |
| MiVOLO v2 | `face/mivolo-v2-d1-384` | ncnn | 性别、年龄 |
| FairFace ResNet34 | `face/fairface-resnet34` | ncnn | 7 类人种、性别、9 档年龄 |
| WebFace600K MobileFaceNet | `face/w600k_mbf` | ncnn | 512 维识别特征 |
| WebFace600K ResNet50 | `face/w600k_r50` | ncnn | 512 维识别特征，与 mbf 分开比对 |
| MiniFASNetV2 | `face/minifasnetv2` | ncnn | 静默活体：打印、真人、翻拍 |
| MiniFASNetV1SE | `face/minifasnetv1se` | ncnn | 静默活体：打印、真人、翻拍 |
| HSEmotion | `face/emotion8` | ncnn | AffectNet 8 类表情 |
| FaceAttribNet | `face/face_attrib` | ncnn | 眼镜、墨镜、口罩、左右眼是否睁开 |
| RTMDet-nano | `pose/person-det-nano` | ncnn | 行人框 |
| RTMPose-t | `pose/person-pose-t` | ncnn | COCO 17 点 |
| RTMPose-s | `pose/person-pose-s` | ncnn | COCO 17 点 |
| RTMO-t | `rtmo/deploy/rtmo-t-backbone` | ncnn、MNN | 行人框和 17 点。DCC 后处理在 C++ |
| YOLO11n-Pose | `yolo11_pose/deploy/yolo11n-pose` | ncnn | 行人框和 17 点 |
| YOLO26n-Pose | `yolo26_pose/deploy/yolo26n-pose` | ncnn | 行人框和 17 点 |
| YOLOv8s-Worldv2 | `yolo_world/base/yolov8s-worldv2.pt` | ncnn | 开放词汇检测。换类别时重新导出 ncnn |
| MobileSAM encoder | `mobile_sam/deploy/mobile_sam_encoder` | MNN | 图像编码 |
| MobileSAM decoder | `mobile_sam/deploy/mobile_sam_decoder` | MNN | 按点提示出分割结果 |
| YoloFastest 手部 | `hand/hand_detect_opt_0630` | ncnn | 手部框 |
| RTMPose-m 手部 | `hand/hand-pose-m` | ncnn | 手部 21 点 |
| Gesture Recognizer | `mediapipe/gesture_recognizer.task` | MediaPipe | 手掌、21 点、手势类别 |
| YOLO26n-reid | `reid/yolo26n-reid` | ncnn | 512 维 ReID 特征。人体框用 NanoDet-Plus |
| YOLO26m-reid | `reid/yolo26m-reid` | ncnn | 512 维 ReID 特征。人体框用 NanoDet-Plus |
| person-attributes-recognition-crossroad-0230 | `person_attr/person-attr-crossroad-0230` | ncnn | 行人八类属性，以及上下衣颜色采样点 |
| PP-LCNet 行人属性 | `person_attr/pplcnet-person-attr-945` | ncnn | 26 类行人属性 |
| PP-HGNet 行人属性 | `person_attr/pphgnet-person-attr-954` | ncnn | 26 类行人属性 |
| NanoDet-Plus | `people_counting/nanodet-plus-*-op` | ncnn | 行人框 |
| YOLO-Fastest 人体 | `people_counting/person_counting_fastest_coco` | ncnn | 行人框 |

场景分析不加载上面的网络，用 OpenCV 做帧差、相似度、去重和成对比较。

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
