# YOLO11-Pose 模型目录（Ultralytics 官方 → ncnn）

本目录存放 **Ultralytics 官方权重** 经 pnnx 转 ncnn 的全流程产物。  
所有中间文件按 step 保留在 `intermediate/`，便于后续优化、diff 与复现。

**一键脚本**：`scripts/yolo11_pose/convert_official.sh`（或 `download_models.sh`）  
**脚本说明**：`scripts/yolo11_pose/README.md`

---

## 准备

```bash
conda activate hand
pip install -U ultralytics pnnx ncnn
```

---

## 流程总览

```
step01  Ultralytics 官方 .pt
   ↓
step02  yolo export format=torchscript
   ↓
step03  pnnx 静态 shape（生成 *_pnnx.py）
   ↓
step04  patch_pnnx_pose.py（动态 shape + 移除外置后处理）
   ↓
step05  export_patched_torchscript.py（重导出 .pt）
   ↓
step06  pnnx 动态 shape → .ncnn.param / .ncnn.bin
   ↓
deploy  复制到 deploy/ + 可选 ncnnoptimize
   ↓
manifest  write_manifest.py → sha256 / 工具链版本
```

---

## 转换步骤（与 `convert_official.sh` 一致）

| Step | 做什么 | 命令 / 脚本 | 产物目录 |
|------|--------|-------------|----------|
| 01 | 下载 Ultralytics 官方权重 | `YOLO("yolo11n-pose.pt")` | `intermediate/step01_official_pt/` |
| 02 | 导出 TorchScript | `yolo export format=torchscript imgsz=640` | `intermediate/step02_torchscript/` |
| 03 | pnnx 静态转换 | `pnnx *.torchscript` | `intermediate/step03_pnnx_static/` |
| 04 | patch pnnx.py | `patch_pnnx_pose.py` | `intermediate/step04_pnnx_patched/` |
| 05 | 重导出动态 TorchScript | `export_patched_torchscript.py` | `intermediate/step05_torchscript_dyn/` |
| 06 | pnnx 动态 shape → ncnn | `pnnx *.pt inputshape=...` | `intermediate/step06_ncnn/` |
| deploy | 复制 + 可选优化 | `cp` + `ncnnoptimize` | `deploy/` |
| manifest | 记录 sha256 | `write_manifest.py` | `manifest/latest.json` |

### step01 — 官方 .pt

```bash
cd models/yolo11_pose/intermediate/step01_official_pt
python3 -c "from ultralytics import YOLO; YOLO('yolo11n-pose.pt')"
```

来源：[ultralytics/assets v8.4.0](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-pose.pt)

### step02 — TorchScript

```bash
yolo export model=step01_official_pt/yolo11n-pose.pt format=torchscript imgsz=640
# 输出复制到 step02_torchscript/
```

### step03 — pnnx 静态

```bash
cd intermediate/step03_pnnx_static
pnnx ../step02_torchscript/yolo11n-pose.torchscript
# -> yolo11n_pose_pnnx.py, *.pnnx.bin, *.pnnx.param
```

### step04 — patch（关键）

```bash
python3 patch_pnnx_pose.py \
  intermediate/step03_pnnx_static/yolo11n_pose_pnnx.py \
  --output intermediate/step04_pnnx_patched/yolo11n_pose_pnnx_patched.py \
  --log intermediate/step04_pnnx_patched/patch.log
```

patch 规则（[nihui YOLO11 指南](https://github.com/nihui/ncnn-android-yolo11#guidelines-for-converting-yolo11-models)）：

1. **动态 reshape**：`reshape(1, 51/64/1, N)` → `reshape(1, C, -1).transpose(1, 2)`
2. **concat 轴**：三尺度 head `cat` 改为 `dim=1`
3. **移除外置后处理**：`forward` 仅 `return bbox_tensor, kpt_tensor`
4. **area attention**：`reshape(1, 2, 128, 400)` → `-1`；Q/K 用 `v_95.size(2/3)` 动态

原始 pnnx.py 备份为 `*.py.orig`，patch 摘要见 `patch.log`。

### step05 — 动态 TorchScript

```bash
python3 export_patched_torchscript.py \
  intermediate/step04_pnnx_patched/yolo11n_pose_pnnx_patched.py \
  --output-dir intermediate/step05_torchscript_dyn
# -> yolo11n_pose_pnnx_patched.pt
```

### step06 — pnnx 动态 ncnn

```bash
cd intermediate/step06_ncnn
pnnx ../step05_torchscript_dyn/yolo11n_pose_pnnx_patched.pt \
  inputshape="[1,3,640,640]" \
  inputshape2="[1,3,320,320]"
# -> yolo11n_pose_pnnx_patched.ncnn.param / .bin
```

### deploy

```bash
cp intermediate/step06_ncnn/yolo11n_pose_pnnx_patched.ncnn.* deploy/yolo11n-pose.ncnn.*
# 可选
ncnnoptimize deploy/yolo11n-pose.ncnn.param deploy/yolo11n-pose.ncnn.bin \
  deploy/yolo11n-pose-opt.ncnn.param deploy/yolo11n-pose-opt.ncnn.bin 0
```

### manifest

```bash
python3 write_manifest.py --root . --model-tag yolo11n-pose \
  --output manifest/yolo11n-pose_YYYYMMDD_HHMMSS.json
ln -sfn yolo11n-pose_YYYYMMDD_HHMMSS.json manifest/latest.json
```

---

## 一键执行

```bash
bash scripts/yolo11_pose/download_models.sh
```

换模型规格：

```bash
MODEL_TAG=yolo11s-pose IMGSZ=640 bash scripts/yolo11_pose/convert_official.sh
```

---

## 目录结构

```
yolo11_pose/
├── patch_pnnx_pose.py              # step04 自动 patch
├── export_patched_torchscript.py   # step05 重导出
├── write_manifest.py               # manifest 生成
├── intermediate/
│   ├── step01_official_pt/         # yolo11n-pose.pt + meta.txt
│   ├── step02_torchscript/         # *.torchscript
│   ├── step03_pnnx_static/         # *_pnnx.py / .pnnx.*
│   ├── step04_pnnx_patched/        # *_patched.py + patch.log + *.orig
│   ├── step05_torchscript_dyn/     # *_pnnx_patched.pt
│   └── step06_ncnn/                # *.ncnn.param / .bin
├── deploy/                         # C++ 运行时默认路径
│   ├── yolo11n-pose.ncnn.param
│   └── yolo11n-pose.ncnn.bin
├── deploy_thirdparty/              # [可选] nihui 预转换对照
└── manifest/
    ├── latest.json
    └── yolo11n-pose_*.json
```

---

## 与 C++ 推理的关系

| 项 | 说明 |
|----|------|
| 加载路径 | `deploy/yolo11n-pose.ncnn.*`（`Yolo11PoseAPI` 默认） |
| 输出 blob | `out0`（65×N bbox+score），`out1`（51×N 关键点） |
| 后处理 | `src/yolo11_pose/person_yolo11_pose.cpp`（DFL + NMS） |
| PC demo | `workspace/yolo11_pose/yolo11_pose_main.cpp` |
| 测试脚本 | `scripts/yolo11_pose/test_yolo11_pose.sh` |
| 测试数据 | `demo_dataset/pose/multi_person/`（`download_multi_person_demo.sh`） |

---

## 官方参考

| 阶段 | 链接 |
|------|------|
| 权重 | [ultralytics/assets](https://github.com/ultralytics/assets/releases) |
| 导出 | [Ultralytics NCNN 集成](https://docs.ultralytics.com/integrations/ncnn/) |
| pnnx patch | [ncnn-android-yolo11](https://github.com/nihui/ncnn-android-yolo11#guidelines-for-converting-yolo11-models) |

---

## 第三方预转换（非官方）

仅作对照 / 应急，见 [`archive/README.md`](archive/README.md)：

```bash
bash scripts/yolo11_pose/download_pretrained_thirdparty.sh
# -> deploy_thirdparty/
```

---

## 常见问题

**Q：`pnnx` 找不到？**  
A：`conda activate hand && pip install pnnx`

**Q：step05 trace 报 reshape shape 错误？**  
A：检查 step04 `patch.log` 中 `attention=3`；对比 `*.py.orig` 微调 `patch_pnnx_pose.py`

**Q：如何对比优化前后？**  
A：保留两次 `manifest/*.json` 的 sha256，同一测试集跑 `yolo11_pose_main`

**Q：COCO 下载慢？**  
A：测试图用 `download_multi_person_demo.sh`（Ultralytics + Pexels，不依赖 COCO 服务器）
