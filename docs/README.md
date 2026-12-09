# AlgProject 文档索引

按功能模块分子目录，每个子目录包含 **算法流程**、模型说明、脚本与 API 引用。

## 模块一览

| 模块 | 目录 | 说明 |
|------|------|------|
| 人脸 | [face/](face/) | SCRFD 检测、106/68 关键点、识别、性别年龄 |
| 人体姿态（两阶段） | [pose/](pose/) | RTMDet + RTMPose 17 点，多目标/无延时/角度 |
| RTMO（单阶段） | [rtmo/](rtmo/) | end2end 拆分：ncnn backbone + C++ DCC 后处理；MNN 版 |
| YOLO11-Pose（单阶段） | [yolo11_pose/](yolo11_pose/) | Ultralytics 端到端：检测 + 17 关键点，ncnn |
| YOLO26-Pose（单阶段） | [yolo26_pose/](yolo26_pose/) | YOLO26 检测 + 17 关键点，官方 NCNN 导出 |
| YOLOv8-World（开放词） | [yolo_world/](yolo_world/) | YOLOv8s-Worldv2 开放词汇检测，运行时 set_classes |
| MobileSAM（分割） | [mobile_sam/](mobile_sam/) | 点提示交互分割，encoder+decoder NCNN |
| 手部姿态 | [hand_pose/](hand_pose/) | YoloFastest 检测 + RTMPose SimCC 21 点 |
| 行人 ReID | [reid/](reid/) | NanoDet + YOLO26-reid 512 维 embedding |
| 行人属性 | [person_attr/](person_attr/) | NanoDet + crossroad-0230，以及 PP-Human 的 PP-LCNet / PP-HGNet 26 属性 |
| 人流量 | [people_counting/](people_counting/) | NanoDet / YoloFastest 人体检测 + 场景门控 |
| 场景分析 | [scene/](scene/) | 帧差法、鲁棒场景相似度、去重 |
| MediaPipe 手势 | [mediapipe/](mediapipe/) | 官方 Gesture Recognizer（TFLite .task） |

## 快速导航

### 编译与 Demo

```bash
cd build_person
cmake -DBUILD_FOR_ANDROID=OFF ..
make -j pose_main reid_main hand_pose_main yolo11_pose_main yolo26_pose_main yolo_world_main mobile_sam_main
```

快捷脚本：`scripts/<模块>/test_*.sh`，详见 [scripts/README.md](../scripts/README.md)。

### 算法流程文档位置

每个模块的 `README.md` 均包含 **完整算法流程**（输入 → 预处理 → 推理 → 后处理 → 输出），并附 mermaid 流程图。

| 模块 | 算法流程 |
|------|----------|
| face | [face/README.md#算法流程](face/README.md#算法流程) |
| pose | [pose/README.md#算法流程](pose/README.md#算法流程) |
| rtmo | [rtmo/README_ncnn.md#2-整体架构](rtmo/README_ncnn.md#2-整体架构) |
| hand_pose | [hand_pose/README.md#算法流程](hand_pose/README.md#算法流程) |
| reid | [reid/README.md#算法流程](reid/README.md#算法流程) |
| person_attr | [person_attr/README.md#算法流程](person_attr/README.md#算法流程) |
| people_counting | [people_counting/README.md#算法流程](people_counting/README.md#算法流程) |
| scene | [scene/README.md#算法流程](scene/README.md#算法流程) |
| mediapipe | [mediapipe/README.md#1-总体架构](mediapipe/README.md#1-总体架构) |

### 进阶专题（pose）

- [多目标选取与补偿](pose/multi_target.md)
- [无延时多目标方案](pose/no_delay_solution.md)
- [边缘检测与智能补偿](pose/edge_detection.md)
- [Android API](pose/android_api.md)
- [角度计算图示](pose/angle_calculation_diagrams.md)

### 模型目录

统一放在 `models/`。每个开源权重的引入和来源见 [models/README.md](../models/README.md#开源模型引入与来源)。人脸各项的仓库链接也写在 [face/README.md](face/README.md#开源模型引入与来源)。
