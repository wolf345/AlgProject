# 行人 ReID（YOLO26-reid ncnn）

Ultralytics **YOLO26{n,m}-reid**（MSMT17 训练）→ ncnn 推理，输出 **512 维 L2 归一化** embedding。默认模型为 **yolo26n-reid**。

## 算法流程

### 完整 Pipeline（PersonReidAPI）

```mermaid
flowchart TD
    A[BGR 输入图] --> B[NanoDet person 检测]
    B --> C{检测到 person?}
    C -->|否| D[返回 -2]
    C -->|是| E[取最大置信度框 det_box]
    E --> F{roi_jitter?}
    F -->|否| G[原检测框作 ROI]
    F -->|是| H[随机缩放 0.88~1.12 并裁剪到图内]
    G --> I[裁剪 ROI BGR]
    H --> I
    I --> J[resize 448×448 /255]
    J --> K[YOLO26-reid ncnn]
    K --> L[512 维向量]
    L --> M[C++ L2 归一化]
    M --> N[embedding + vis_bgr 可视化]
```

### 逐步说明

| 阶段 | 说明 |
|------|------|
| **检测** | `PersonDetectNanodet`，模型 `nanodet-plus-260529-op`，NMS 后取 **score 最高** 的 person 框 |
| **ROI** | 默认对 `det_box` 随机缩放 `[0.88, 1.12]`（可关）；绿框=检测框，橙框=实际 ReID ROI |
| **预处理** | BGR 448×448，像素 `/255`，**不** RGB 交换 |
| **推理** | `Yolo26mReid` ncnn，`out0` 为 512 维（图中 L2 已截断，C++ 再归一化） |
| **比对** | `cosineSimilarity`：L2 归一化后点积；demo 为 **同图 orig ROI vs N 次 jitter ROI** 自测 |

### Demo 自测流程（reid_main）

```mermaid
flowchart LR
    A[单图或文件夹] --> B[detect 一次]
    B --> C[extractReid jitter=false 原 ROI]
    B --> D[extractReid jitter=true × N 次]
    C --> E[余弦相似度]
    D --> E
    E --> F[拼接可视化 + self_crop.csv]
```

移植难点与 param 修复见 [notes_ncnn_port.md](notes_ncnn_port.md)。

---

## 模型信息

## 模型信息

| 项目 | 值 |
|------|-----|
| 源模型 | `models/reid/yolo26m-reid.onnx` |
| ncnn 部署 | `models/reid/yolo26m-reid-opt.param/.bin` |
| 输入 | `in0`：448×448 BGR，像素 `/255` |
| 输出 | `out0`：512 维 embedding（已 L2 归一化） |
| 任务 | 行人/目标 ReID（MSMT17-v1） |

ONNX metadata：`imgsz=[448,448]`，`task=reid`。

## 来源

识别头是 [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26 的 ReID 导出，在 MSMT17 上训练，输出 512 维。n、m 两个尺寸的 ONNX 在 `models/reid/`，再转 ncnn。前面的人体框复用 NanoDet-Plus，结构来自 [RangiLyu/nanodet](https://github.com/RangiLyu/nanodet)，权重是人流量目录里带日期的导出文件。

## 一键转换（ONNX → ncnn）

```bash
chmod +x scripts/reid/convert_yolo26m_reid_pnnx.sh
./scripts/reid/convert_yolo26m_reid_pnnx.sh
```

可选参数：

```bash
# 指定 ONNX 路径
./scripts/reid/convert_yolo26m_reid_pnnx.sh /path/to/yolo26m-reid.onnx

# 环境变量
INPUT_SHAPE='[1,3,448,448]' CONDA_ENV=hand ./scripts/reid/convert_yolo26m_reid_pnnx.sh
```

### 转换流程

1. **onnxsim**（可选，失败则直接复制 ONNX）
2. **pnnx** 固定输入 `[1,3,448,448]`
3. **fix_yolo26m_reid_param.py** — 修复 pnnx 不兼容层：
   - `GlobalMaxPool` → ncnn `Pooling`（global max）
   - 去掉 `ReduceL2/Clip/Div`，在 C++ 中对 `InnerProduct` 输出做 L2 归一化
4. **ncnnoptimize**（若已安装；否则复制未优化版）
5. 输出到 `models/reid/yolo26m-reid-opt.param/.bin`

中间文件：`models/reid/intermediate/`。

### 验证 ONNX 与 ncnn 一致性

```bash
python3 scripts/reid/verify_yolo26m_reid_onnx_ncnn.py
python3 scripts/reid/verify_yolo26m_reid_onnx_ncnn.py --image demo_dataset/face_dataset/xxx.jpg
```

## 编译

```bash
cd build_person
cmake -DBUILD_FOR_ANDROID=OFF ..
make -j reid_api reid_main
```

产物：

- 动态库：`lib/libreid_api.so` → `output_reid_x86/`
- Demo：`bin/reid/reid_main`

Android：

```bash
cmake -DBUILD_FOR_ANDROID=ON ..
make -j reid_api
```

## 运行 Demo

```bash
# 默认 yolo26n-reid
./scripts/reid/test_reid.sh demo_dataset/face_dataset/

# 使用 yolo26m-reid
REID_MODEL=m ./scripts/reid/test_reid.sh demo_dataset/face_dataset/ build_mediapipe/result_reid/

# 或直接调用 binary
./build_person/bin/reid/reid_main demo_dataset/face_dataset/ result_reid/
```

输出目录名含模型名，便于对比：`run_20260627_193000_yolo26n-reid/`

```bash
# 双图 1:1 相似度
./build_person/bin/reid/reid_main --model n img1.jpg img2.jpg result_reid/
```

输出：

- `<输出目录>/run_<时间戳>_yolo26n-reid/` 每张图一条自比对
- `<name>_orig_vs_jitter_reid.jpg`（左 orig ROI，右 jitter ROI）
- `self_crop.csv`（文件夹模式，无跨图 pairs）

## C++ API

```cpp
#include "person_reid_api.h"

PersonReidAPI api;
api.load(false);                 // NanoDet + yolo26m-reid
api.set_num_threads(4);

PersonReidResult result;
api.extract(bgr, result);        // 最大 person 框 ROI -> 512 维 embedding

float sim = PersonReidAPI::cosineSimilarity(result.embedding, other.embedding);
```

底层 ReID（已知 bbox 时可直接用）：

```cpp
#include "reid_api.h"

ReidAPI api;
api.load(false);
api.extract(bgr, person_box, feat);
```

头文件：

- `include/reid/person_reid_api.h` — NanoDet + ReID 组合
- `include/reid/reid_api.h` — 仅 ReID，默认路径加载
- `include/reid/yolo26m_reid.h` — 底层 ncnn 封装

## 预处理说明

与 Ultralytics 导出 ONNX 一致：

- BGR 顺序（OpenCV 默认）
- resize 到 448×448
- 像素值 `/255.0`
- **不做** RGB 交换

模型末端 ONNX 含 `ReduceL2 + Div`；ncnn param 在 `InnerProduct` 处截断，**C++ 推理后做 L2 归一化**，与 ONNX 输出一致。

## 与检测器联用（推荐 pipeline）

```text
NanoDet person box (nanodet-plus-260529-op) -> ReidAPI::extract(bgr, rect, feat)
```

Demo `reid_main` 已内置上述 pipeline（`PersonReidAPI`），对每张图取**最大 person 框** ROI 再提特征。

同一摄像头下跨帧/track id 关联：比较 embedding 余弦相似度，阈值需按场景标定（常见 0.5~0.7）。

## 文件清单

| 路径 | 说明 |
|------|------|
| `models/reid/yolo26m-reid.onnx` | 原始 ONNX |
| `models/reid/yolo26m-reid-opt.param/.bin` | ncnn 部署模型 |
| `scripts/reid/convert_yolo26m_reid_pnnx.sh` | 转换脚本 |
| `scripts/reid/fix_yolo26m_reid_param.py` | pnnx param 后处理 |
| `scripts/reid/verify_yolo26m_reid_onnx_ncnn.py` | 精度对齐验证 |
| `scripts/reid/test_reid.sh` | PC demo 快捷脚本 |
| `src/reid/person_reid_api.cpp` | NanoDet + ReID 组合 |
| `src/reid/yolo26m_reid.cpp` | ncnn 推理 |
| `src/reid/reid_api.cpp` | 组合 API |
| `workspace/reid/reid_main.cpp` | PC 测试程序 |

## 常见问题

**Q：pnnx 报 `ReduceL2` / `GlobalMaxPool` todo？**  
转换脚本会自动运行 `fix_yolo26m_reid_param.py` 修复；若仍异常，升级 pnnx/ncnn 或手动执行该脚本。

**Q：onnxsim 失败？**  
脚本会自动 fallback 到原始 ONNX，通常不影响 pnnx。

**Q：`.bin` 很大？**  
YOLO26m 约 46MB，正常；`.bin` 通常不入 git。

**Q：能否用动态输入尺寸？**  
ONNX 支持动态 H/W，但 ncnn 部署固定 448×448；换尺寸需重新 `pnnx ... inputshape=...` 并同步修改 C++ `YOLO26M_REID_INPUT_SIZE`。
