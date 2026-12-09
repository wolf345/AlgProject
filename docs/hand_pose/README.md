# MMPose 手部 21 关键点（RTMPose + ncnn）

两阶段 pipeline：**手部检测**（YoloFastest）→ **RTMPose SimCC**（21 点，256×256）。

## 算法流程

```mermaid
flowchart TD
    A[BGR 输入图] --> B[YoloFastest hand_detect 352×352]
    B --> C[NMS 手部框列表]
    C --> D[逐手仿射扩展 bbox]
    D --> E[RTMPose hand-pose 256×256]
    E --> F[SimCC x/y 解码 21 点]
    F --> G[逆仿射 → 原图坐标]
    G --> H[21 点骨架绘制]
```

| 阶段 | 模型 | 说明 |
|------|------|------|
| 检测 | `hand_detect_opt_0630` | 352×352，输出 hand bbox |
| 姿态 | `hand-pose-m-opt` / `hand-pose-s-opt` | SimCC 双头，21 关键点 |
| 后处理 | C++ | argmax SimCC → 亚像素 refine → 映射原图 |

与 MediaPipe 手势识别的差异见下表。

与 MediaPipe `gesture_recognizer` 的区别：

| 能力 | 本模块 | MediaPipe gesture |
|------|--------|-------------------|
| 手部 bbox | YoloFastest | 内置 palm/hand |
| 关键点 | 21 点 SimCC | 21 点 |
| 手势分类 | 无 | 有（Thumb_Up 等） |
| 后端 | ncnn | Tasks C API |

## 模型

| 阶段 | 文件 | 说明 |
|------|------|------|
| 检测 | `models/hand/hand_detect_opt_0630.param/.bin` | 352×352，已有 |
| 姿态 m | `models/hand/hand-pose-m-opt.param/.bin` | RTMPose-m，OpenMMLab 官方 Hand5 |
| 姿态 s | `models/hand/hand-pose-s-opt.param/.bin` | RTMPose-s，更小更快，**需训练/导出** |

| 规格 | FLOPs(G) | Hand5 AUC | 官方权重 |
|------|----------|-----------|----------|
| m | 2.581 | 83.9 | [onnx_sdk](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip) |
| s | ~0.9（CSPNeXt-s） | 需自训 | **OpenMMLab 未发布 hand-s** |

## 来源

手部框 `hand_detect_opt_0630` 是 [Yolo-Fastest](https://github.com/dog-qiuqiu/Yolo-Fastest) 结构的本仓库权重。21 点 `hand-pose-m-opt` 是 OpenMMLab 官方 Hand5 的 RTMPose-m，ONNX 在 [onnx_sdk](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip)，代码仓库 [mmpose](https://github.com/open-mmlab/mmpose)。`hand-pose-s` 上游没有现成权重，需要自己训。

## 导出 ncnn 模型

**RTMPose-m（官方 ONNX，一键）：**

```bash
chmod +x scripts/hand/convert_hand_pose_pnnx.sh
./scripts/hand/convert_hand_pose_pnnx.sh m
```

**RTMPose-s（需 checkpoint）：**

```bash
# 1) 训练（Hand5 五数据集，见 configs/hand/rtmpose-s_8xb256-210e_hand5-256x256.py）
./scripts/hand/train_hand_pose_s.sh

# 2) 导出 ONNX + 转 ncnn
./scripts/hand/export_hand_pose_onnx.sh s models/hand/train_hand_pose_s/best_*.pth
./scripts/hand/convert_hand_pose_pnnx.sh s
```

中间文件在 `models/hand/intermediate/`。

## 编译

```bash
cd build_person
cmake -DBUILD_FOR_ANDROID=OFF ..
make -j hand_pose_main hand_pose_api
```

Android：

```bash
cmake -DBUILD_FOR_ANDROID=ON ..
make -j hand_pose_api
```

产物：`lib/hand_pose_api.so`，拷贝到 `output_hand_pose_android_armeabi-v7a/`。

## 运行 demo

```bash
# m 模型（默认）
./scripts/hand/test_hand_pose.sh demo_dataset/face_dataset/

# s 模型
./scripts/hand/test_hand_pose.sh demo_dataset/face_dataset/ result_hand_pose s
```

默认输出目录：`build_person/result_hand_pose/`。

## C++ API

```cpp
#include "hand_pose_detect_api.h"

HandPoseDetectAPI api;
api.load(HandPoseModelVariant::S, false);  // 或 load(false) 使用 m

std::vector<HandPoseResult> results;
api.detect_and_pose(bgr, results, 0.3f);

for (const auto& hand : results) {
    // hand.box: TargetBox
    // hand.landmarks: 21 x HandKeypoint {x, y, score}
}
```

头文件：

- `include/hand/hand_pose_detect_api.h` — 组合 API（含 `HandPoseModelVariant`）
- `include/hand/hand_pose_rtm.h` — 单阶段姿态（已知 bbox）
- `include/hand/hand_detect.h` — 检测底层

## 推理参数

与 MMPose / 人体 RTMPose 一致：

- 输入：256×256 BGR，affine crop（bbox 扩 1.25×）
- mean：`123.675, 116.28, 103.53`
- norm：`1/58.395, 1/57.12, 1/57.375`
- ncnn blob：`in0` → `out0`（simcc_x）、`out1`（simcc_y）
- 解码：`argmax / 2` 得 subpixel 坐标，再逆仿射回原图

## 关键点拓扑（21 点）

COCO-WholeBody hand，与 MediaPipe 一致：

- 0：手腕
- 1–4：拇指
- 5–8：食指
- 9–12：中指
- 13–16：无名指
- 17–20：小指

骨架连线见 `HandPoseRtm::draw()`。

## 常见问题

**Q：hand-pose-s 没有官方权重？**  
OpenMMLab 目前只发布了 hand RTMPose-m。s 配置见 `configs/hand/rtmpose-s_*.py`，需按 Hand5 训练后再导出。

**Q：只有 `.param` 没有 `.bin`？**  
检测/姿态 `.bin` 体积较大，通常不入 git。本地需自备或运行导出脚本。

**Q：检测不到手？**  
调低 `det_thresh`（默认 0.3），或使用含清晰手部的图片。

**Q：与 gesture_recognizer 如何选？**  
需要手势类别 → MediaPipe；只需 21 关键点或要与 MMPose 生态一致 → 本模块。

**Q：m 和 s 如何选？**  
精度优先 → m；速度优先（尤其双手场景）→ s。
