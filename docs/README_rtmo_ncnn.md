# RTMO end2end.onnx → ncnn 拆分移植说明

本文说明 AlgProject 中将 **RTMO-T end2end.onnx**（416×416，body7，17 关键点）移植到 ncnn 的方案：**网络推理与后处理分离**，而非把完整 end2end 图一次性塞进 ncnn。

---

## 1. 为什么要拆分

### 1.1 完整 end2end 直接转 ncnn 的问题

mmdeploy 导出的 `end2end.onnx` 包含：

- 骨干网 + 检测头（可转 ncnn）
- **NMS**（`NonMaxSuppression`）
- **bbox 解码**
- **DCC 关键点解码**（Dynamic Coordinate Classification，含多层 Linear / MatMul / Softmax）

用 pnnx 转完整 end2end 后，ncnn param 中会出现：

| 问题层 | 说明 |
|--------|------|
| `pnnx.Expression` | 标准 ncnn **不支持**，加载/推理报错或崩溃 |
| `NonMaxSuppression` | 动态索引，移动端 ncnn 支持差 |
| 复杂 Slice / Gather | 截断不当易引发运行时异常 |

实测：直接加载 `rtmo-t-end2end-opt.param` 会出现 `layer pnnx.Expression not exists` 或 segfault / bus error。

### 1.2 拆分的好处

| 部分 | 运行位置 | 原因 |
|------|----------|------|
| Backbone + Head | **ncnn** | 卷积/Transformer 主干，ncnn 擅长 |
| NMS + bbox 解码 + DCC | **CPU C++** | 逻辑清晰、可调参、无 Expression 依赖 |
| DCC 权重 | **独立 bin** | 从 pnnx 权重包导出，不重复占 ncnn 图 |

与 mmdeploy 原始 end2end 语义对齐：`dets [K,5]` + `keypoints [K,17,3]`，默认 `score_thr=0.1`、`nms_thr=0.65`、`max_per_img=7`。

---

## 2. 整体架构

```
end2end.onnx
    │
    ├─ onnxsim 简化
    ├─ pnnx → rtmo_t_end2end.sim.ncnn.{param,bin}   （完整图，含后处理，ncnn 不可用）
    │
    ├─ split_rtmo_backbone_param.py 截断 param
    │       └─ rtmo-t-backbone.ncnn.{param,bin}     （仅 backbone+head，ncnn 可跑）
    │
    └─ export_rtmo_dcc_weights.py
            └─ rtmo_dcc_weights.bin                   （后处理权重，CPU 加载）

运行时：
  原图 BGR
    → letterbox 416×416 (pad=114)
    → ncnn 推理 → 4 路输出
    → C++ NMS + bbox 解码 + DCC 关键点解码
    → 映射回原图坐标
    → RtmoObject[]（框 + 17 关键点）
```

---

## 3. 模型与文件说明

### 3.1 部署所需文件（`AlgProject/models/rtmo/deploy/`）

| 文件 | 用途 |
|------|------|
| `rtmo-t-backbone.ncnn.param` | ncnn 网络结构 |
| `rtmo-t-backbone.ncnn.bin` | ncnn 权重 |
| `rtmo-t-backbone-opt.param/bin` | 可选，`ncnnoptimize` 优化版 |
| `rtmo-t-backbone.mnn` | MNN backbone（PC / Android） |
| `rtmo_dcc_weights.bin` | **后处理权重**（DCC 线性层 + anchor 网格 + bbox 解码常量） |

中间产物（`rtmo-t-end2end.onnx` 等）在 `models/rtmo/intermediate/`。

### 3.2 ncnn 四路输出（固定 416×416，845 个 prior）

截断点在 `sigmoid_31` 之后，避免 Slice / Expression：

| blob 名 | 含义 | 形状（逻辑） |
|---------|------|----------------|
| `out0` | scores | 845 × 1，sigmoid 后 |
| `out1` | bbox_raw | 845 × 4，head 原始输出（未解码 xyxy） |
| `out2` | pose_vecs | 845 × 192 |
| `out3` | kpt_vis | 845 × 17，sigmoid 后 |

bbox 从 `333` 到 xyxy 的解码在 C++ 后处理中完成（使用 `rtmo_dcc_weights.bin` 里的 `Mul_1124` / `Add_1126` 等常量）。

### 3.3 `rtmo_dcc_weights.bin` 是什么

**不是 ncnn 模型**，而是从 `rtmo_t_end2end.sim.pnnx.bin` 抽出的后处理参数，供 `rtmo_dcc_load()` 读取，包括：

- DCC 线性层：`linear_8/0/1/9/10`
- GAU 相关常量：`Mul_1503`、`Add_1505` 等
- Anchor 网格：`Gather_1118`（845×2）
- Bbox 解码常量：`Mul_1124`、`Add_1126`、`Mul_1124_pnnxshadow1`

生成命令：

```bash
cd AlgProject/models/rtmo
python export_rtmo_dcc_weights.py
```

---

## 4. 转换流程（方法）

### 4.1 环境

- conda 环境：`hand`（含 `pnnx`、`onnxsim`）
- 可选：`ncnnoptimize`（在 PATH 中）

### 4.2 一键脚本

```bash
cd AlgProject
./scripts/rtmo/convert_rtmo_end2end_pnnx.sh models/rtmo/intermediate/rtmo-t-end2end.onnx
```

步骤等价于：

1. **onnxsim** — 简化 `end2end.onnx` → `*.sim.onnx`
2. **pnnx** — 生成 `rtmo_t_end2end.sim.ncnn.param/bin` 与 `sim_pnnx.py`
3. **split_rtmo_backbone_param.py** — 截断 param，去掉 NMS/DCC/Expression
4. **ncnnoptimize**（可选）— 生成 `-opt` 版本
5. **export_rtmo_dcc_weights.py** — 生成 `rtmo_dcc_weights.bin`（需手动或脚本补充一步）

### 4.3 导出 backbone（`export_rtmo_backbone_ncnn.py`）

- 从 `sim_pnnx.py` 截断 forward（在 NMS 之前返回 `v_220, v_225, v_230, v_236`）
- TorchScript → pnnx → `rtmo-t-backbone.ncnn.{param,bin}`
- 同时导出 `rtmo-t-backbone.onnx`（ncnn 异常时的备用 backbone）
- ncnn 输出 blob：`out0` scores、`out1` bbox_raw、`out2` pose_vecs、`out3` kpt_vis

> 勿再使用「只截断 param、bin 仍指向完整 sim 文件」的方式。

### 4.4 旧截断脚本（已弃用）

`split_rtmo_backbone_param.py` 仅保留作参考；其产物会导致 Bus error，请勿用于部署。

---

## 5. 代码结构

| 路径 | 说明 |
|------|------|
| `include/person_rtmo.h` | 对外 API：`PersonRtmo` |
| `include/rtmo_postprocess.h` | NMS + DCC 解码接口与权重结构 |
| `src/pose/person_rtmo.cpp` | 预处理、ncnn 推理、坐标还原、绘制 |
| `src/pose/rtmo_postprocess.cpp` | bbox 解码、DCC 关键点解码、权重加载 |
| `workspace/pose/rtmo_main.cpp` | PC demo |
| `models/rtmo/rtmo_postprocess.py` | Python 参考实现（与 ONNX 对照） |
| `models/rtmo/export_rtmo_backbone_onnx.py` | 可选：导出 4 输出 ONNX（调试用） |

`PersonRtmo::load()` 需要 **三个路径**：

```cpp
detector.load(
    "models/rtmo/deploy/rtmo-t-backbone.ncnn.param",
    "models/rtmo/deploy/rtmo-t-backbone.ncnn.bin",
    "models/rtmo/deploy/rtmo_dcc_weights.bin",
    false
);
```

返回值：`0` 成功；`-1/-2` ncnn 加载失败；`-3` DCC 权重加载失败。

---

## 6. 编译与运行

### 6.1 编译

```bash
cd AlgProject/build_person
cmake -DBUILD_FOR_ANDROID=OFF ..
make -j rtmo_main
```

`person_rtmo.cpp`、`rtmo_postprocess.cpp` 已链入 `pose_detector_api`，Android 侧同样可用。

### 6.2 PC 测试

```bash
./scripts/rtmo/test_rtmo.sh /path/to/image.jpg
# 或
./build_person/bin/pose/rtmo_main image.jpg output.jpg
```

### 6.3 预处理与后处理参数

| 项 | 值 |
|----|-----|
| 输入尺寸 | 416 × 416 |
| letterbox | 等比缩放 + 居中，pad = 114 |
| mean / std | 0 / 1（与 body7 配置一致） |
| score_thr | 0.1（默认） |
| nms_thr | 0.65（默认） |
| max_per_img | 7（默认） |
| 关键点数 | 17（COCO） |

---

## 7. 与原始 end2end.onnx 的对应关系

| end2end.onnx 输出 | 拆分方案 |
|-------------------|----------|
| `dets [1,K,5]` | C++ NMS + bbox 解码 → `RtmoObject.rect` + `score` |
| `keypoints [1,K,17,3]` | C++ DCC 解码 → `RtmoObject.keypoints[17]`（x, y, vis） |

Python 对照验证：

```bash
conda activate hand
cd AlgProject/models
python rtmo_postprocess.py
```

---

## 8. 常见问题

**Q：运行 `rtmo_main` 出现 Bus error / Segmentation fault？**  
A：这是已知问题，根因有两层：

1. **旧方案（截断 param + 复用完整 sim.bin）无效**  
   ncnn 按层顺序读 bin 权重；只改 param 层数会导致深层权重错位，约在 FPN `Concat`（~第 165 层）处崩溃。

2. **pnnx 独立导出的 backbone ncnn 当前也有运行时问题**  
   同一 `cat_6`（上采样 + 跳连拼接）在 ncnn 1.0.20250716 上会触发 `Concat_x86_fma` 崩溃；PyTorch / ONNX Runtime 推理正常。

**临时可用方案（已验证）**：

```bash
conda activate hand
cd AlgProject/models
python rtmo_infer.py ../demo_dataset/face_dataset/xxx.jpg output.jpg
```

该脚本用 `rtmo-t-backbone.onnx` + `rtmo_postprocess.py` 完成后处理，结果与 end2end 语义一致。

**C++ `rtmo_main` 待办**：需等 pnnx/ncnn 修复 FPN Concat，或接入 ONNX Runtime C++ 作为 backbone 后端。

**Q：为什么不把后处理也写进 ncnn？**  
A：NMS/DCC 含动态算子与 Expression，ncnn 兼容性差；拆到 CPU 更稳、更易调参。

**Q：`rtmo_dcc_weights.bin` 能省略吗？**  
A：不能。没有它无法完成 bbox 解码和 17 关键点 DCC 解码。

**Q：完整 `rtmo_t_end2end.sim.ncnn.param` 能用吗？**  
A：不建议。含 Expression，标准 ncnn 无法正常运行。

**Q：Android 部署要带哪些文件？**  
A：至少 `rtmo-t-backbone.ncnn.param/bin` + `rtmo_dcc_weights.bin`，打包路径与 `ALG_MODELS_DIR` 或 assets 一致即可。

---

## 9. 相关脚本索引

```text
scripts/rtmo/convert_rtmo_end2end_pnnx.sh   # 模型转换
scripts/rtmo/test_rtmo.sh                   # PC ncnn 测试
scripts/rtmo/test_rtmo_mnn.sh               # PC MNN 测试
models/split_rtmo_backbone_param.py    # param 截断
models/export_rtmo_dcc_weights.py      # 后处理权重导出
models/export_rtmo_backbone_onnx.py    # 可选 backbone ONNX
models/rtmo_postprocess.py             # Python 后处理参考
```

原始 ONNX 来源：`rtmo-t_8xb32-600e_body7-416x416`（mmdeploy `end2end.onnx`，输入 416×416）。
