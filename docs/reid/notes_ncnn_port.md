# YOLO26 ReID → ncnn 移植：难度评估与细节备忘

> 面向 AlgProject 中 `yolo26m-reid` / `yolo26n-reid` 的实际落地过程，便于后续复盘和写自己的笔记。

---

## 1. 总体难度（主观评级）

| 维度 | 难度 | 说明 |
|------|------|------|
| ONNX 导出 | ⭐ 低 | Ultralytics 一键 `yolo.export(format='onnx', imgsz=448)` |
| pnnx → ncnn | ⭐⭐ 中 | 能出 param/bin，但**不能直接跑** |
| param 后处理 | ⭐⭐⭐ 中高 | 需懂 ncnn 算子 + 模型尾部结构 |
| 精度对齐 | ⭐⭐ 中 | Python 对比 ONNX vs ncnn，cosine > 0.99 即可 |
| C++ 集成 | ⭐⭐ 中 | 预处理简单；L2 需在代码里做 |
| 业务 pipeline | ⭐⭐ 中 | 检测 ROI + 多 jitter 自测是产品逻辑，不是模型本身 |

**结论**：比「纯 backbone 分类/检测」略难，难在 **pnnx 不兼容层 + ReID 业务 pipeline**，不是 ncnn 本身复杂。  
m / n 结构相同，**换权重后 fix 脚本通用**，n 版几乎零额外成本。

---

## 2. 模型本身要搞清楚的点

### 2.1 输入 / 输出

| 项目 | 值 |
|------|-----|
| 输入 blob | `in0`，固定 **448×448×3** |
| 颜色 | **BGR**（OpenCV 默认），**不要 RGB 交换** |
| 归一化 | 像素 `/255.0`，mean=0 |
| 输出 | **512 维** embedding |
| ONNX 末端 | 含 `ReduceL2 + Div`，输出已是单位向量 |
| ncnn 部署 | 在 **最后一个 InnerProduct** 截断，**C++/Python 里做 L2** |

### 2.2 和「整图 ReID」的区别

MSMT17 类 ReID 训练时是 **person crop**，不是整图 resize。  
正确 pipeline：

```text
NanoDet 检人 → 取最大 person 框 → crop ROI → yolo26-reid → 512 维特征
```

整图直接送 ReID 会把背景混进特征，同人/不同人区分度都失真。

---

## 3. pnnx 转换流程（标准步骤）

```bash
# 1. 可选 onnxsim（ReduceL2 可能导致 sim 失败，失败就跳过）
# 2. pnnx 固定 inputshape
cd models/reid/intermediate_n
pnnx yolo26n-reid.sim.onnx inputshape=[1,3,448,448] fp16=0 optlevel=2

# 3. 必须：fix param（见下一节）
python3 scripts/reid/fix_yolo26m_reid_param.py \
  xxx.ncnn.param models/reid/yolo26n-reid-opt.param

# 4. 复制/优化 bin
cp xxx.ncnn.bin models/reid/yolo26n-reid-opt.bin
# 可选 ncnnoptimize

# 5. 验证
python3 scripts/reid/verify_yolo26m_reid_onnx_ncnn.py \
  --onnx models/reid/yolo26n-reid.onnx \
  --param models/reid/yolo26n-reid-opt.param \
  --bin models/reid/yolo26n-reid-opt.bin
```

**注意**：`convert_yolo26m_reid_pnnx.sh` 默认输出名是 `yolo26m-reid-opt.*`，转 n 版时用独立中间目录 `intermediate_n/`，避免覆盖 m 版。

---

## 4. 核心坑：pnnx 不兼容层

pnnx 日志里常见：

```text
todo GlobalMaxPool
todo ReduceL2
ignore pnnx.Expression ...
```

### 4.1 GlobalMaxPool

ncnn **没有** `GlobalMaxPool` 层，运行时报：

```text
layer GlobalMaxPool not exists or registered
```

**修法**：替换为 ncnn `Pooling`，global max：

```text
Pooling  ...  0=0 4=1    # 0=max, 4=1=global
```

（同文件里 `gap_0` 已是 `Pooling 0=1 4=1` 即 global average。）

### 4.2 ReduceL2 + Clip + Div（L2 归一化）

ONNX 图末尾类似：

```text
InnerProduct → Split → ReduceL2 → Clip → Div → out0
```

ncnn 对 `ReduceL2`、`pnnx.Expression` 支持差，直接跑会 Segfault 或层未注册。

**两种修法**：

| 方案 | 做法 | 本项目选择 |
|------|------|------------|
| A | 改 param：InnerProduct 输出改名为 `out0`，**删掉后面 Normalize 子图** | ✅ |
| B | 用 ncnn `Reduction op=8` 仿 ReduceL2 | 未用，param 层名因 m/n 不同不稳定 |

选 A 的原因：简单、与 m/n/s 通用；L2 在 C++ 几行代码即可（与 `FaceRecognizeMbf` 相同）。

### 4.3 fix 脚本策略（当前实现）

`scripts/reid/fix_yolo26m_reid_param.py`：

1. 全文扫描，**GlobalMaxPool → Pooling**
2. 找 **最后一个 InnerProduct**（ReID head）
3. 将其输出 blob 改为 `out0`
4. **删除该层之后所有层**（Split / ReduceL2 / Clip / Div 等）

不要按 layer **名字**删（如 `ReduceL2_208` vs `ReduceL2_174`），m/n 名字不同；按「最后一个 InnerProduct 后截断」才通用。

### 4.4 L2 在应用层补回

```cpp
// yolo26m_reid.cpp
void l2Normalize(std::vector<float> &feat) {
    double sum = 0;
    for (float v : feat) sum += v * v;
    if (sum <= 1e-12) return;
    float inv = 1.f / sqrt(sum);
    for (float &v : feat) v *= inv;
}
```

Python 验证脚本里 ncnn 分支也要同样 L2，再和 ONNX 比 cosine。

---

## 5. 精度验证标准

```bash
python3 scripts/reid/verify_yolo26m_reid_onnx_ncnn.py --image xxx.jpg
```

期望：

- `onnx norm ≈ ncnn norm ≈ 1.0`
- `cosine > 0.99`
- `max abs diff` 通常在 `1e-4 ~ 1e-5`（float 误差正常）

若 cosine 低：

1. 检查 BGR /255 是否一致  
2. 检查 fix 后 param 是否还有 `GlobalMaxPool` / `ReduceL2`  
3. 检查 C++ 是否忘了 L2  
4. 检查 inputshape 是否 `[1,3,448,448]`

---

## 6. m 版 vs n 版

| 对比 | yolo26m-reid | yolo26n-reid |
|------|--------------|--------------|
| 结构 | 相同（448 in, 512 out） | 相同 |
| bin 大小 | ~48MB | ~9MB |
| pnnx 层名 | 如 `linear_105`, `ReduceL2_208` | 如 `linear_85`, `ReduceL2_174` |
| fix 脚本 | 通用（按最后 InnerProduct） | 通用 |
| 实测 cosine | ~1.0 | ~1.0 |

导出 n 版时不要跑 m 版脚本覆盖输出；用 `intermediate_n/` + 输出 `yolo26n-reid-opt.*`。

---

## 7. 业务 demo 演进（与模型移植无关，但易混淆）

| 阶段 | 行为 |
|------|------|
| v1 | 整图 resize → ReID（错误用法） |
| v2 | NanoDet person ROI → ReID |
| v3 | 同图 orig ROI vs 一次 jitter ROI |
| v4 | 同图 orig vs **N 次** jitter（默认 5），测 ROI 鲁棒性 |
| v5 | **不做跨图对比**，只做自 crop 扰动测试 |

相关参数：

- `--model m|n`：ReID 权重（默认 n）
- `--jitter-trials N`：随机缩放次数（默认 5）
- ROI 缩放范围：`[0.88, 1.12]`（`PersonReidAPI::set_roi_jitter_range`）

这些是 **评测/演示逻辑**，不影响 ncnn 模型本身。

---

## 8. 工程文件速查

| 路径 | 作用 |
|------|------|
| `models/reid/yolo26{m,n}-reid.onnx` | 源 ONNX |
| `models/reid/yolo26{m,n}-reid-opt.param/.bin` | ncnn 部署 |
| `scripts/reid/convert_yolo26m_reid_pnnx.sh` | m 版一键转换 |
| `scripts/reid/fix_yolo26m_reid_param.py` | **必跑** param 修复 |
| `scripts/reid/verify_yolo26m_reid_onnx_ncnn.py` | 精度对齐 |
| `include/reid/yolo26m_reid.h` | 底层 ncnn 封装 |
| `include/reid/person_reid_api.h` | NanoDet + ReID + jitter |
| `workspace/reid/reid_main.cpp` | PC demo |
| `docs/reid/README.md` | 使用说明 |

---

## 9. 常见问题 FAQ

**Q：pnnx 能出 param，但 `reid_main` Segfault？**  
A：几乎一定是 param 里还有 `GlobalMaxPool` / `ReduceL2`，跑 fix 脚本后再试。

**Q：onnxsim 报错 ReduceL2？**  
A：可跳过，直接 copy 原始 ONNX 给 pnnx；本项目 n 版就是这样。

**Q：同一张图自比对 sim 不是 1.0？**  
A：正常。现在是有意 orig ROI vs **随机 jitter ROI**，测 crop 鲁棒性，不是 bug。

**Q：相似度阈值多少？**  
A：MSMT17 ReID 跨摄像头同人常见 0.5~0.7 需场景标定；自 crop jitter 通常仍 > 0.85。

**Q：能否动态输入尺寸？**  
A：ncnn 部署需固定 448；换尺寸要重新 `pnnx inputshape=...` 并同步 C++ `YOLO26M_REID_INPUT_SIZE`。

**Q：ncnnoptimize 没有？**  
A：可直接用 fix 后的 param+bin，功能不受影响，体积略大。

---

## 10. 移植 checklist（给自己用）

- [ ] ONNX 放 `models/reid/`，确认 `imgsz=448`
- [ ] pnnx 固定 `[1,3,448,448]`
- [ ] 跑 `fix_yolo26m_reid_param.py`，确认无 GlobalMaxPool/ReduceL2
- [ ] `verify_*.py` cosine > 0.99
- [ ] C++ L2 normalize 已启用
- [ ] 业务侧用 **检测 ROI**，不是整图
- [ ] Android/PC 模型路径与 `ALG_MODELS_DIR` 一致
- [ ] m/n 中间文件分目录，避免互相覆盖

---

## 11. 和「更难移植」的模型比

比 YOLO26 ReID **更难**的典型情况：

- 动态 shape + 多分支后处理（RTMO、SimCC hand pose）
- 大量 `GridSample` / `Attention` / 自定义算子
- 需要手工改图、拆 subgraph、写自定义 ncnn layer

YOLO26 ReID 属于：**backbone + GAP/GMP + FC + L2**，难点集中在 **pnnx 尾部 5~6 层**，修 param + 应用层 L2 即可，整体 **1~2 天可稳定落地**（含 demo pipeline）。

---

## 12. 一句话总结

> **YOLO26 ReID 的 ncnn 移植，80% 工作在 pnnx 之后：修 GlobalMaxPool、截断 L2 子图、代码里补 L2；20% 是确认 BGR/448/ROI 预处理和业务 pipeline 是否正确。**
