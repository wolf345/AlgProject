# RTMO 移植设计思路

本文说明 AlgProject 中 **RTMO-T end2end** 为何拆成「推理引擎 + C++ 后处理」、Python 脚本各自做什么、ncnn 与 MNN 的分工，以及这样设计的原因。

相关文档：

| 文档 | 内容 |
|------|------|
| [README.md](README.md) | 总览、API、Demo |
| [README_ncnn.md](README_ncnn.md) | ncnn 拆分细节、四路输出、FAQ |
| [README_mnn_convert.md](README_mnn_convert.md) | ONNX → MNN 转换步骤 |

---

## 1. 要解决什么问题

RTMO-T 是 **单阶段、bottom-up** 的人体姿态模型：一张图里同时输出 **检测框 + 17 关键点**，最多约 7 人。

mmdeploy 导出的 `rtmo-t-end2end.onnx` 是 **整图 end2end**——从输入到 `dets [K,5]`、`keypoints [K,17,3]` 全在一个图里。

AlgProject 的目标是在 **移动端 ncnn** 和 **PC/Android MNN** 上跑起来，但 **不能把 end2end 整图直接塞进 ncnn**，因此采用 **「网络推理 + CPU 后处理」拆分**。

---

## 2. 为什么不能整图转 ncnn

pnnx 转完整 end2end 后，param 里会出现 ncnn 无法稳定运行的算子：

| 问题 | 说明 |
|------|------|
| `pnnx.Expression` | 标准 ncnn **没有** 对应层 |
| `NonMaxSuppression` | 动态索引，移动端支持差 |
| DCC 解码 | 多层 Linear / MatMul / Softmax / Gather，图结构复杂 |

实测：直接加载完整 end2end ncnn 会报 `layer pnnx.Expression not exists`，或 Segfault / Bus error。

**结论**：必须在 **NMS 之前** 截断计算图，只把「卷积 + Transformer + 检测头」交给推理引擎；NMS、bbox 解码、DCC 关键点解码放到 **C++ CPU**。

---

## 3. 整体架构（拆分点）

```mermaid
flowchart TB
    subgraph input [输入]
        A[BGR 原图]
    end

    subgraph pre [预处理 C++]
        B[letterbox 416×416 pad=114]
    end

    subgraph nn [推理引擎 二选一]
        C1[ncnn backbone]
        C2[MNN backbone]
    end

    subgraph head [四路输出 845 prior]
        D0[out0 scores 845×1]
        D1[out1 bbox_raw 845×4]
        D2[out2 pose_vecs 845×192]
        D3[out3 kpt_vis 845×17]
    end

    subgraph post [后处理 C++ 共用]
        E[score 筛选]
        F[NMS]
        G[bbox 解码]
        H[DCC 关键点解码]
        I[坐标映射回原图]
    end

    subgraph out [输出]
        J[RtmoObject 框 + 17 关键点]
    end

    A --> B --> C1 & C2
    C1 & C2 --> D0 & D1 & D2 & D3
    D0 & D1 & D2 & D3 --> E --> F --> G --> H --> I --> J
```

**截断位置**：在 `sigmoid(scores)`、`bbox_raw`、`pose_vecs`、`kpt_vis` 刚算完、**NMS 之前** return。对应 `models/rtmo/export_rtmo_backbone_ncnn.py` 对 `sim_pnnx.py` 的 patch。

**部署文件**：

| 文件 | 作用 |
|------|------|
| `rtmo-t-backbone.ncnn.param/.bin` | ncnn 跑 backbone |
| `rtmo-t-backbone.mnn` | MNN 跑 backbone |
| `rtmo_dcc_weights.bin` | **后处理权重**（两个后端共用） |

---

## 4. ncnn 和 MNN 分别做什么

两者 **只负责同一件事：backbone 前向推理**，输出完全相同的 4 路 tensor。后处理 **共用同一份 C++ 代码**（`src/rtmo/rtmo_postprocess.cpp`）。

| | ncnn | MNN |
|---|------|-----|
| **用途** | 主路径，对齐项目里其他算法（人脸、pose 等）的 ncnn 栈 | PC 主力 + Android 可选；支持 OpenCL 等 |
| **API** | `PersonRtmo` | `PersonRtmoMnn` |
| **Demo** | `rtmo_main` | `rtmo_mnn_main` |
| **模型** | `.ncnn.param` + `.ncnn.bin` | `.mnn` |
| **怎么来的** | pnnx 直接转 TorchScript backbone | 同一份 backbone **ONNX** → MNNConvert |
| **后处理** | `rtmo_dcc_weights.bin` + C++ | **同一份** |

### 为什么要有两个后端

1. **ncnn**：项目 Android 部署主线，与 YOLO11-Pose、人脸等算法栈一致。
2. **MNN**：PC 上对部分算子（如 FPN Concat）兼容性更好；ncnn 某些版本在 backbone 的 `Concat` 处可能崩溃（见 [README_ncnn.md](README_ncnn.md) FAQ）。
3. **后处理只写一次**：两个后端输出 layout 一致，NMS + DCC 都在 C++，避免 Python 运行时依赖和双份维护。

### 转换路径

```
end2end.onnx
  → onnxsim
  → pnnx（完整 sim 图，含后处理，仅作「解剖源」）
  → export_rtmo_backbone_ncnn.py
       ├─ backbone.ncnn（ncnn 用）
       └─ backbone.onnx（MNN 用）
  → fix_rtmo_onnx_for_mnn.py（修 Resize roi）
  → MNNConvert → backbone.mnn
```

一键脚本：

```bash
scripts/rtmo/convert_rtmo_end2end_pnnx.sh   # 阶段一
scripts/rtmo/convert_rtmo_backbone_mnn.sh   # 阶段二
# 或
scripts/rtmo/convert_rtmo_mnn.sh            # 一键
```

---

## 5. 为什么写这些 Python 脚本

Python **只在转换 / 验证阶段使用**，运行时全是 C++。

### `export_rtmo_backbone_ncnn.py` — 核心

**为什么用 Python：**

- pnnx 产物是 **可编辑的 Python 图**（`sim_pnnx.py`），要在 `forward()` 里精确截断，shell/C++ 无法完成。
- 流程：patch → `torch.jit.trace` → pnnx → 独立 backbone ncnn；同时 `torch.onnx.export` 出 backbone ONNX 供 MNN 使用。
- **不能**只改 param 截层、bin 仍用完整 sim 文件——层序与权重偏移会对不上，FPN Concat 处可能 Bus error。必须 **重新 trace 一份独立小图**。

### `export_rtmo_dcc_weights.py`

**为什么用 Python：**

- 后处理权重在 `sim.pnnx.bin`（zip）里，键名如 `linear_8.weight`、`Gather_1118.data` 等。
- 一次性抽成 `rtmo_dcc_weights.bin`，由 C++ `rtmo_dcc_load()` 读取 float 数组。
- **不把 DCC 写进 ncnn 图**：避免 Expression / 动态算子；后处理参数量小，CPU 计算足够快。

### `fix_rtmo_onnx_for_mnn.py`

**为什么用 Python：**

- MNNConvert 对 Resize 的空 `roi` 输入会失败。
- 用 onnx 图编辑补一个 dummy roi initializer，属于 **工具链兼容性补丁**，转换阶段执行一次即可。

### `rtmo_postprocess.py` / `rtmo_infer.py`

**为什么用 Python：**

- **参考实现**：与 mmdeploy end2end 语义对齐，用来验证 C++ 后处理是否正确。
- ncnn C++ 出问题时，可用 `backbone.onnx + rtmo_postprocess.py` 做对照（见 [README_ncnn.md](README_ncnn.md) FAQ）。

---

## 6. 运行时数据流（C++）

```
原图
  → letterbox 416×416（pad=114，与 body7 训练配置一致）
  → backbone 推理（ncnn 或 MNN）
  → 4 路 float 数组 [845, C]
  → score_thr 筛候选
  → NMS（默认 nms_thr=0.65）
  → bbox_raw + anchor 常量 → xyxy（权重来自 rtmo_dcc_weights.bin）
  → pose_vecs + DCC 线性层 → 17 关键点 (x,y)
  → kpt_vis sigmoid → 可见度
  → 逆 letterbox 映射回原图
  → RtmoObject[]
```

C++ 里 DCC 是手写矩阵乘 + Softmax 加权（`rtmo_postprocess.cpp`），逻辑与 `rtmo_postprocess.py` 逐步对应。

默认参数（与 mmdeploy body7 对齐）：

| 项 | 值 |
|----|-----|
| 输入尺寸 | 416 × 416 |
| letterbox pad | 114 |
| score_thr | 0.1 |
| nms_thr | 0.65 |
| max_per_img | 7 |
| 关键点数 | 17（COCO） |

---

## 7. 设计决策总结

| 决策 | 原因 |
|------|------|
| 拆分 end2end | ncnn/MNN 无法稳定跑 NMS + DCC + Expression |
| backbone 双后端 | ncnn 对齐移动端；MNN 补 PC 兼容性与性能 |
| 后处理放 C++ | 无 Python 运行时依赖；阈值/NMS 可调；两后端共用 |
| DCC 权重独立 bin | 从 pnnx 精确抽取；不占 ncnn 图；加载简单 |
| 转换用 Python | pnnx/onnx 生态在 Python；图 surgery、trace、export 均在此完成 |
| 保留 sim 完整图 | 作为「解剖模板」，backbone 截断点与权重名均从此来 |
| 同时导出 ONNX | ncnn 与 MNN 共用同一 backbone 语义，避免两套网络 |

---

## 8. 与 YOLO11-Pose 的对比

| | RTMO | YOLO11-Pose |
|---|------|-------------|
| 来源 | mmdeploy end2end ONNX | Ultralytics 官方 .pt |
| 拆分原因 | NMS + DCC 含 Expression | YOLO head 需 patch 动态 shape |
| 推理 | ncnn **或** MNN backbone | ncnn 整网 |
| 后处理 | C++ DCC（权重 bin） | C++ DFL + NMS |
| Python 角色 | 截断 backbone + 抽 DCC 权重 | patch pnnx.py |

---

## 9. 文件索引

### 模型与转换（`models/rtmo/`）

| 文件 | 说明 |
|------|------|
| `export_rtmo_backbone_ncnn.py` | 截断 sim_pnnx → backbone ncnn + ONNX |
| `export_rtmo_dcc_weights.py` | 从 pnnx.bin 导出后处理权重 |
| `fix_rtmo_onnx_for_mnn.py` | 修复 ONNX Resize，供 MNNConvert |
| `rtmo_postprocess.py` | Python 参考后处理 |
| `rtmo_infer.py` | ONNX backbone + Python 后处理验证 |
| `archive/` | 历史实验脚本与产物（可删） |

### C++ 推理（`src/pose/`）

| 文件 | 说明 |
|------|------|
| `person_rtmo.cpp` | ncnn backbone 推理 |
| `person_rtmo_mnn.cpp` | MNN backbone 推理 |
| `rtmo_postprocess.cpp` | 共用 NMS + bbox + DCC 解码 |

### 脚本（`scripts/rtmo/`）

| 脚本 | 说明 |
|------|------|
| `convert_rtmo_end2end_pnnx.sh` | 阶段一：end2end → backbone + weights |
| `convert_rtmo_backbone_mnn.sh` | 阶段二：ONNX → MNN |
| `convert_rtmo_mnn.sh` | 一键两阶段 |
| `convert_rtmo_mnn_manual.sh` | 手动逐步（可复制命令） |
| `test_rtmo.sh` | ncnn demo |
| `test_rtmo_mnn.sh` | MNN demo |

### 部署产物（`models/rtmo/deploy/`）

```
rtmo-t-backbone.ncnn.param
rtmo-t-backbone.ncnn.bin
rtmo-t-backbone-opt.param/.bin    # 可选 ncnnoptimize
rtmo-t-backbone.mnn               # MNN
rtmo_dcc_weights.bin              # 后处理权重（必需）
```
