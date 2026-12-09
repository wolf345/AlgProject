# YOLO26-Pose

Ultralytics YOLO26 单阶段人体检测 + COCO 17 关键点，基于 ncnn 部署。

## 快速开始

```bash
# 1. 转换模型
bash scripts/yolo26_pose/download_models.sh

# 2. 编译 demo
cd build_person
cmake -DBUILD_FOR_ANDROID=OFF ..
make -j yolo26_pose_main

# 3. 推理
./bin/yolo26_pose/yolo26_pose_main /path/to/image.jpg
```

## API

```cpp
#include "yolo26_pose_api.h"

Yolo26PoseAPI api;
api.load(nullptr, nullptr);  // 默认 models/yolo26_pose/deploy/yolo26n-pose.ncnn.*
std::vector<Yolo26PoseObject> objects;
api.detect(bgr, objects, 0.25f, 0.45f);
api.draw(bgr, objects);
```

## 架构说明

YOLO26 原生 PyTorch 为 NMS-free end2end 输出 `(1, 300, 57)`。导出 NCNN 时 Ultralytics 自动禁用 end2end 分支，回退为 one-to-many head，并在图中完成 bbox / 关键点解码。

C++ 侧流程：

```
BGR → letterbox 到 square 640x640 → ncnn 推理 → out0(56×8400)
    → xywh→xyxy → score 过滤 → NMS → 逆 letterbox → Yolo26PoseObject
```

注意：官方 NCNN 模型固定 **640×640 方形输入**（与 YOLO11 动态 shape 不同）。

## 来源

权重是 Ultralytics 官方 `yolo26n-pose.pt`，人体检测加 COCO 17 点。仓库：[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)。`scripts/yolo26_pose/download_models.sh` 用官方 `format=ncnn` 导出。

## 与 YOLO11-Pose 对比

| 维度 | YOLO11-Pose | YOLO26-Pose |
|------|-------------|-------------|
| 模型来源 | yolo11n-pose.pt | yolo26n-pose.pt |
| 转换链路 | 6 步 pnnx patch | 官方 format=ncnn |
| 输出 blob | out0 + out1 | 单 out0 |
| C++ 后处理 | DFL + kpt 偏移 | xywh→xyxy + NMS |
| 动态输入 | pnnx 动态 shape | 固定 640 方形 letterbox |

## 文件结构

```
include/yolo26_pose/yolo26_pose_*.h
src/yolo26_pose/person_yolo26_pose.cpp
src/yolo26_pose/yolo26_pose_api.cpp
workspace/yolo26_pose/yolo26_pose_main.cpp
models/yolo26_pose/
scripts/yolo26_pose/
```

## 参考

- [Ultralytics Pose](https://docs.ultralytics.com/tasks/pose/)
- [Ultralytics NCNN Export](https://docs.ultralytics.com/integrations/ncnn/)
