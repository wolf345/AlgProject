# 文档索引

仓库入口在 [README.md](../README.md)。这里按模块列算法说明。每个模块的 `README.md` 写输入、预处理、推理、后处理和 demo 入口。权重来源汇总在 [models/README.md](../models/README.md)，脚本索引在 [scripts/README.md](../scripts/README.md)。

## 模块

| 模块 | 文档 | 说明 |
|------|------|------|
| 人脸 | [face/](face/README.md) | SCRFD 检测、106/68 关键点、识别、性别年龄、活体、表情 |
| 人体姿态（两阶段） | [pose/](pose/README.md) | RTMDet + RTMPose 17 点 |
| RTMO（单阶段） | [rtmo/](rtmo/README.md) | backbone + C++ DCC；另有 ncnn / MNN 转换说明 |
| YOLO11-Pose | [yolo11_pose/](yolo11_pose/README.md) | Ultralytics 框 + 17 点 |
| YOLO26-Pose | [yolo26_pose/](yolo26_pose/README.md) | 官方 NCNN 导出 |
| YOLO-World | [yolo_world/](yolo_world/README.md) | 开放词汇检测 |
| MobileSAM | [mobile_sam/](mobile_sam/README.md) | 点提示分割 |
| 手部姿态 | [hand_pose/](hand_pose/README.md) | 检测 + RTMPose 21 点 |
| 行人 ReID | [reid/](reid/README.md) | YOLO26-reid 512 维特征 |
| 行人属性 | [person_attr/](person_attr/README.md) | 路口属性，以及 PP-Human 26 属性 |
| 人流量 | [people_counting/](people_counting/README.md) | NanoDet / YOLO-Fastest |
| 场景分析 | [scene/](scene/README.md) | 帧差、相似度、去重 |
| MediaPipe 手势 | [mediapipe/](mediapipe/README.md) | Gesture Recognizer `.task` |

## 算法流程

| 模块 | 位置 |
|------|------|
| face | [face/README.md](face/README.md#算法流程) |
| pose | [pose/README.md](pose/README.md#算法流程) |
| rtmo | [rtmo/README.md](rtmo/README.md#算法流程) |
| yolo11_pose | [yolo11_pose/README.md](yolo11_pose/README.md#算法流程) |
| yolo26_pose | [yolo26_pose/README.md](yolo26_pose/README.md) |
| yolo_world | [yolo_world/README.md](yolo_world/README.md) |
| mobile_sam | [mobile_sam/README.md](mobile_sam/README.md) |
| hand_pose | [hand_pose/README.md](hand_pose/README.md#算法流程) |
| reid | [reid/README.md](reid/README.md#算法流程) |
| person_attr | [person_attr/README.md](person_attr/README.md#算法流程) |
| people_counting | [people_counting/README.md](people_counting/README.md#算法流程) |
| scene | [scene/README.md](scene/README.md#算法流程) |
| mediapipe | [mediapipe/README.md](mediapipe/README.md#1-总体架构) |

## 专题

姿态：

- [多目标选取与补偿](pose/multi_target.md)
- [无延时多目标](pose/no_delay_solution.md)
- [边缘检测与补偿](pose/edge_detection.md)
- [角度计算图示](pose/angle_calculation_diagrams.md)
- [Android / Java API](pose/android_api.md)

人流量 Android 接口：[people_counting/android_api.md](people_counting/android_api.md)。

RTMO 还拆了三篇：[设计](rtmo/README_design.md)、[ncnn 移植](rtmo/README_ncnn.md)、[MNN 转换](rtmo/README_mnn_convert.md)。YOLO11 的分步导出在 [yolo11_pose/README_official_convert.md](yolo11_pose/README_official_convert.md)。ReID 转到 ncnn 时改过的层记在 [reid/notes_ncnn_port.md](reid/notes_ncnn_port.md)。

## 编译

PC 必须关掉 Android 开关。细节见 [scripts/build/README.md](../scripts/build/README.md)。

```bash
bash scripts/build/build_person.sh
bash scripts/build/build_alg_android.sh
```
