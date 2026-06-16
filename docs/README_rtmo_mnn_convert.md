# RTMO end2end ONNX → MNN

## 准备

```bash
# 1) end2end 模型放这里
models/rtmo/intermediate/rtmo-t-end2end.onnx

# 2) 编译 MNN（只需一次）
cd AlgProject
scripts/build/build_mnn_x86.sh

# 3) 激活 conda
conda activate hand
```

---

## 转换步骤

以下与 `scripts/rtmo/convert_rtmo_end2end_pnnx.sh`、`convert_rtmo_backbone_mnn.sh` 内部步骤一致。

### 阶段一：end2end → backbone（`convert_rtmo_end2end_pnnx.sh`）

在 `AlgProject` 根目录执行：

```bash
scripts/rtmo/convert_rtmo_end2end_pnnx.sh
```

| 步骤 | 做什么 | 产物 |
|------|--------|------|
| 1/5 | onnxsim 简化 end2end | `intermediate/rtmo-t-end2end.sim.onnx` |
| 2/5 | pnnx 转 end2end | `intermediate/rtmo_t_end2end.sim_pnnx.py`<br>`intermediate/rtmo_t_end2end.sim.pnnx.bin` |
| 3/5 | 导出 backbone | `deploy/rtmo-t-backbone.onnx`<br>`deploy/rtmo-t-backbone.ncnn.param/.bin` |
| 4/5 | 导出 DCC 后处理权重 | `deploy/rtmo_dcc_weights.bin` |
| 5/5 | ncnnoptimize（可选，无则复制） | `deploy/rtmo-t-backbone-opt.param/.bin` |

阶段一第 3 步实际调用：

```bash
cd models/rtmo
python export_rtmo_backbone_ncnn.py \
  --sim-pnnx-py intermediate/rtmo_t_end2end.sim_pnnx.py \
  --pnnx-bin intermediate/rtmo_t_end2end.sim.pnnx.bin
```

阶段一第 4 步实际调用：

```bash
cd models/rtmo
python export_rtmo_dcc_weights.py \
  --pnnx-bin intermediate/rtmo_t_end2end.sim.pnnx.bin
```

---

### 阶段二：backbone ONNX → MNN（`convert_rtmo_backbone_mnn.sh`）

```bash
scripts/rtmo/convert_rtmo_backbone_mnn.sh
```

| 步骤 | 做什么 | 产物 |
|------|--------|------|
| 1 | 修复 ONNX Resize roi | `intermediate/rtmo-t-backbone-mnn.onnx` |
| 2 | MNNConvert | `deploy/rtmo-t-backbone.mnn` |

阶段二实际调用：

```bash
cd models/rtmo
python fix_rtmo_onnx_for_mnn.py \
  --src deploy/rtmo-t-backbone.onnx \
  --dst intermediate/rtmo-t-backbone-mnn.onnx

3rdparty/mnn_x86/build/MNNConvert -f ONNX \
  --modelFile models/rtmo/intermediate/rtmo-t-backbone-mnn.onnx \
  --MNNModel models/rtmo/deploy/rtmo-t-backbone.mnn \
  --bizCode biz --optimizeLevel 2
```

---

## 最终部署文件

```
models/rtmo/deploy/rtmo-t-backbone.mnn      # MNN 推理
models/rtmo/deploy/rtmo_dcc_weights.bin     # C++ 后处理权重
```

---

## 手动逐步执行

与 `face/scripts/convert_1k3d68_manual.sh` 同样风格，可直接运行或复制命令：

```bash
bash scripts/rtmo/convert_rtmo_mnn_manual.sh
```

## 一键执行（等价于上面两阶段）

```bash
scripts/rtmo/convert_rtmo_mnn.sh
```

---

## 测试

```bash
scripts/build/build_person.sh rtmo_mnn_main
scripts/rtmo/test_rtmo_mnn.sh demo.jpg out.jpg
```
