# 人体姿态（两阶段 RTMDet + RTMPose）

先检测行人框，再对每个框做 17 关键点 SimCC 姿态估计。支持单图、视频多模式与主目标跟踪。

## 算法流程

### 基础 Pipeline

```mermaid
flowchart TD
    A[BGR 帧/图] --> B[RTMDet person-det-nano]
    B --> C[NMS 行人框列表]
    C --> D{逐框姿态}
    D --> E[仿射裁剪 bbox 扩展]
    E --> F[RTMPose person-pose-t 256×192]
    F --> G[SimCC x/y 解码]
    G --> H[仿射逆变换 → 原图 17 点]
    H --> I[骨架绘制 / 角度计算 / 跟踪逻辑]
```

### 逐步说明

| 阶段 | 输入 | 处理 | 输出 |
|------|------|------|------|
| **检测** | 全图 BGR | `PersonDetectRtm`：letterbox → ncnn → anchor decode + NMS | `Object[]`：`rect, score, label` |
| **ROI** | 单框 | 按 RTMPose 训练策略扩展 bbox，仿射 warp 至 256×192 | 裁剪图 + 逆仿射矩阵 |
| **姿态** | ROI | BGR 归一化 → ncnn SimCC 双头 `out0/out1` | 17×`(x,y,score)` 在 crop 坐标系 |
| **映射** | crop 关键点 | 逆仿射变换 | 原图像素坐标 |
| **可视化** | 17 点 | COCO 骨架 18 条边连接 | 叠加到 BGR |

### 视频多目标扩展（mode 7/8/9）

在基础 Pipeline 上增加 **目标选取** 与 **帧间补偿**：

```mermaid
flowchart TD
    A[当前帧检测] --> B[按面积降序取 topN]
    B --> C{与上帧 IOU 匹配?}
    C -->|是| D[复用上一帧关键点 最多 10 帧]
    C -->|否| E[新做 RTMPose]
    D --> F[绘制多目标骨架]
    E --> F
    G[mode 9: 边缘目标] --> H{目标数减少且近边缘?}
    H -->|是| I[停止补偿]
    H -->|否| J[正常帧间补偿]
```

| mode | 功能 | 文档 |
|------|------|------|
| 1 | 单图 demo | 本页 |
| 2 | 视频全帧姿态 | — |
| 3 | 视频主目标 | — |
| 7 | 多目标 topN + 补偿 | [multi_target.md](multi_target.md) |
| 8 | 多目标无延时 | [no_delay_solution.md](no_delay_solution.md) |
| 9 | 多目标 + 边缘智能补偿 | [edge_detection.md](edge_detection.md) |
| 10 | 摄像头/视频实时 | — |

角度计算与 Android JNI 见 [android_api.md](android_api.md)、[angle_calculation_diagrams.md](angle_calculation_diagrams.md)。

## 模型

| 阶段 | 文件 | 输入尺寸 |
|------|------|----------|
| 检测 | `models/pose/person-det-nano` | 320×320 |
| 姿态 | `models/pose/person-pose-t`（另有 `person-pose-s`） | 256×192 |

### 来源

检测是 OpenMMLab 的 RTMDet-nano，姿态是 RTMPose-t（COCO 17 点）。仓库：[mmdetection](https://github.com/open-mmlab/mmdetection)、[mmpose](https://github.com/open-mmlab/mmpose)。部署文件是这两套结构转成的 ncnn。

## API 与 Demo

| 组件 | 路径 |
|------|------|
| API | `include/pose/pose_detect_api.h` → `PoseDetectAPI` |
| 动态库 | `libpose_detector_api.so` |
| Demo | `workspace/pose/pose_main.cpp` |
| 脚本 | `scripts/pose/test_pose.sh` |

```cpp
PoseDetectAPI api;
api.load(use_gpu);
std::vector<Object> objects;
api.detect(bgr, objects, 0.35f);
std::vector<keypoint> kpts;
api.detect_pose(bgr, objects[0], kpts);
```

## 编译与运行

```bash
cd build_person && make -j pose_main
./scripts/pose/test_pose.sh 1 demo_dataset/pose/sample.jpg
./bin/pose/pose_main 7 input.mp4 output.mp4   # 多目标
```

与单阶段 RTMO 的对比见 [rtmo/README_ncnn.md](../rtmo/README_ncnn.md)。
