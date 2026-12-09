# YOLO11-Pose 单阶段人体姿态

Ultralytics YOLO11-Pose 端到端模型：一次前向同时输出 **人体框 + COCO 17 关键点**。

## 模型获取（官方完整流程）

```bash
conda activate hand
pip install -U ultralytics pnnx ncnn

bash scripts/yolo11_pose/download_models.sh
```

等价于 `convert_official.sh`，从 Ultralytics 官方权重出发，经 TorchScript、pnnx、patch 转到 ncnn。脚本会把中间文件写到 `models/yolo11_pose/intermediate/`，这些文件不纳入版本库。克隆后直接能用的是 `models/yolo11_pose/deploy/`。

详细分步说明见 **[README_official_convert.md](README_official_convert.md)**。

## 算法流程

```mermaid
flowchart TD
    A[BGR 原图] --> B[letterbox 640×640]
    B --> C[ncnn 推理 out0/out1]
    C --> D[DFL bbox 解码 + 关键点解码]
    D --> E[NMS]
    E --> F[坐标映射回原图]
    F --> G[Yolo11PoseObject 框 + 17 点]
```

| 步骤 | 说明 |
|------|------|
| 输入 | 640 letterbox，BGR→RGB，/255 归一化 |
| 输出 blob | `out0` bbox+score (65×N)，`out1` pose (51×N) |
| 后处理 | DFL softmax 解码框；关键点相对 grid 偏移 ×2×stride |
| 默认阈值 | `score_thr=0.25`，`nms_thr=0.45` |

## 模型路径

| 用途 | 路径 |
|------|------|
| 运行时（官方转换） | `models/yolo11_pose/deploy/yolo11n-pose.ncnn.param/.bin` |
| 中间产物 | `models/yolo11_pose/intermediate/step01~06/` |
| 转换记录 | `models/yolo11_pose/manifest/latest.json` |
| 第三方对照（可选） | `models/yolo11_pose/deploy_thirdparty/` |

### 来源

官方权重是 Ultralytics 的 `yolo11n-pose.pt`，一次前向出人体框和 COCO 17 点。仓库：[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)。`scripts/yolo11_pose/download_models.sh` 从官方权重转到 ncnn。

## API 与 Demo

| 组件 | 路径 |
|------|------|
| 类型 | `include/yolo11_pose/yolo11_pose_types.h` |
| 核心 | `include/pose/person_yolo11_pose.h` |
| API | `include/yolo11_pose/yolo11_pose_api.h` → `Yolo11PoseAPI` |
| 动态库 | `libyolo11_pose_api.so` |
| Demo | `workspace/yolo11_pose/yolo11_pose_main.cpp` |

```cpp
Yolo11PoseAPI api;
api.load();  // 默认 models/yolo11_pose/deploy/yolo11n-pose.ncnn.*
std::vector<Yolo11PoseObject> objects;
api.detect(bgr, objects, 0.25f, 0.45f);
api.draw(bgr, objects);
```

## 编译与测试

```bash
cd build_person
cmake -DBUILD_FOR_ANDROID=OFF ..
make -j yolo11_pose_main

bash scripts/yolo11_pose/download_models.sh
bash scripts/yolo11_pose/test_yolo11_pose.sh <图片> out.jpg
```

## 脚本索引

| 脚本 | 说明 |
|------|------|
| `download_models.sh` | **官方** 一键转换（推荐） |
| `convert_official.sh` | 同上，完整 6 步流程 |
| `convert_yolo11_pose_ncnn.sh` | 兼容别名 |
| `download_pretrained_thirdparty.sh` | nihui 预转换（非官方，对照用） |
| `test_yolo11_pose.sh` | PC demo 测试 |

## 与 RTMO / 两阶段 RTMPose 对比

| 维度 | YOLO11-Pose | RTMO | RTMDet+RTMPose |
|------|-------------|------|----------------|
| 阶段 | 单阶段 | 单阶段 | 两阶段 |
| 后处理 | YOLO DFL + kpt | DCC 专用 | SimCC |
| 官方导出 | Ultralytics 一键 | mmdeploy end2end | OpenMMLab |

适合作为 RTMO 的轻量备选，或需要 Ultralytics 生态统一训练/导出时使用。
