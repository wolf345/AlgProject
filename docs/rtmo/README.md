# RTMO 单阶段人体姿态

RTMO-T end2end 模型拆分为 **ncnn/MNN backbone 推理** + **C++ DCC 后处理**（NMS、bbox 解码、17 关键点）。

## 算法流程

```mermaid
flowchart TD
    A[BGR 原图] --> B[letterbox 416×416 pad=114]
    B --> C[backbone ncnn/MNN]
    C --> D[4 路输出 scores/bbox/pose_vec/kpt_vis]
    D --> E[C++ 候选筛选 score_thr]
    E --> F[NMS nms_thr]
    F --> G[DCC 关键点解码]
    G --> H[坐标映射回原图]
    H --> I[RtmoObject 框 + 17 关键点]
```

| 步骤 | 说明 |
|------|------|
| 输入 | 416×416 letterbox，与 mmdeploy end2end 对齐 |
| Backbone | 仅卷积/Transformer 部分在 ncnn/MNN |
| 后处理 | `rtmo_dcc_weights.bin` 加载 DCC 线性层权重 |
| 输出 | 最多 7 人，每人 17×`(x,y,vis)`，默认 `score_thr=0.1` |

**为何不整图转 ncnn**：完整 end2end 含 `pnnx.Expression`、`NonMaxSuppression` 等，标准 ncnn 无法加载。

## 文档

| 文档 | 内容 |
|------|------|
| [README_design.md](README_design.md) | **设计思路**：为何拆分、Python/ncnn/MNN 分工 |
| [README_ncnn.md](README_ncnn.md) | ncnn 拆分移植、四路输出、脚本 |
| [README_mnn_convert.md](README_mnn_convert.md) | ONNX → MNN 一键转换 |

## 模型路径

`models/rtmo/deploy/`：`rtmo-t-backbone.ncnn.param/.bin`、`rtmo_dcc_weights.bin`、`rtmo-t-backbone.mnn`

### 来源

RTMO-t 来自 [OpenMMLab MMPose](https://github.com/open-mmlab/mmpose)。整图 end2end 含 ncnn 不支持的后处理，所以只把 backbone 放进 ncnn/MNN，DCC 权重由 `rtmo_dcc_weights.bin` 在 C++ 里解码。

## API 与 Demo

| 后端 | 库 | Demo |
|------|-----|------|
| ncnn | `PersonRtmo` | `rtmo_main` |
| MNN | `rtmo_mnn_api` | `rtmo_mnn_main` |

```bash
scripts/rtmo/test_rtmo.sh demo.jpg out.jpg
scripts/rtmo/test_rtmo_mnn.sh demo.jpg out.jpg
```

与两阶段 RTMDet+RTMPose 对比见 [pose/README.md](../pose/README.md)。
