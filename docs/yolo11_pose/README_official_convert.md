# YOLO11-Pose 官方转换流程（Ultralytics → ncnn）

本文记录 AlgProject 采用的 **官方途径** 完整转换链路，所有中间文件分 step 保留在 `models/yolo11_pose/intermediate/`，便于后续优化与 diff。

## 流程总览

```mermaid
flowchart LR
    A[step01 Ultralytics .pt] --> B[step02 TorchScript]
    B --> C[step03 pnnx 静态]
    C --> D[step04 patch pnnx.py]
    D --> E[step05 动态 TorchScript]
    E --> F[step06 pnnx 动态 ncnn]
    F --> G[deploy/]
```

| Step | 脚本动作 | 产物目录 |
|------|----------|----------|
| 01 | `YOLO("yolo11n-pose.pt")` 官方下载权重 | `intermediate/step01_official_pt/` |
| 02 | `yolo export format=torchscript` | `intermediate/step02_torchscript/` |
| 03 | `pnnx *.torchscript` | `intermediate/step03_pnnx_static/` |
| 04 | `patch_pnnx_pose.py` | `intermediate/step04_pnnx_patched/` |
| 05 | `export_patched_torchscript.py` | `intermediate/step05_torchscript_dyn/` |
| 06 | `pnnx *.pt inputshape=...` | `intermediate/step06_ncnn/` |
| deploy | 复制 + 可选 ncnnoptimize | `deploy/` |
| manifest | `write_manifest.py` | `manifest/latest.json` |

## 一键执行

```bash
conda activate hand
pip install -U ultralytics pnnx ncnn

bash scripts/yolo11_pose/convert_official.sh
# 或
bash scripts/yolo11_pose/download_models.sh
```

## 环境变量

| 变量 | 默认 | 说明 |
|------|------|------|
| `CONDA_ENV` | `hand` | conda 环境名 |
| `MODEL_TAG` | `yolo11n-pose` | Ultralytics 模型 tag |
| `IMGSZ` | `640` | 导出与 pnnx 输入尺寸 |
| `RUN_OPTIMIZE` | `1` | 是否 ncnnoptimize |

换 s 版：

```bash
MODEL_TAG=yolo11s-pose bash scripts/yolo11_pose/convert_official.sh
```

## Step 04 patch 规则

与 [nihui YOLO11 指南](https://github.com/nihui/ncnn-android-yolo11#guidelines-for-converting-yolo11-models) 一致：

1. **动态 reshape**：`view(1, 51/65, N)` → `view(1, C, -1).transpose(1, 2)`
2. **concat 轴**：三尺度 `cat` 改为 `dim=1`
3. **移除外置后处理**：`forward` 仅 `return bbox_tensor, kpt_tensor`
4. **area attention**：`reshape(1, 2, 128, 400)` → `-1`；Q/K 使用 `v_95.size(2/3)` 动态

脚本：`models/yolo11_pose/patch_pnnx_pose.py`  
原始 pnnx.py 备份为同目录 `*.py.orig`。

## 官方参考链接

- 权重：[ultralytics/assets releases](https://github.com/ultralytics/assets/releases)
- 导出：[Ultralytics NCNN integration](https://docs.ultralytics.com/integrations/ncnn/)
- pnnx 动态 shape：[ncnn-android-yolo11 README](https://github.com/nihui/ncnn-android-yolo11)

## manifest

每次转换结束写入 `models/yolo11_pose/manifest/yolo11n-pose_YYYYMMDD_HHMMSS.json`，包含：

- 各 step 文件路径、size、sha256
- python / ultralytics / pnnx / ncnn 版本

## 第三方预转换（非官方，仅对照）

```bash
bash scripts/yolo11_pose/download_pretrained_thirdparty.sh
# -> models/yolo11_pose/deploy_thirdparty/
```

## 常见问题

**Q：`pnnx` 找不到？**  
A：在 `hand` 环境安装：`pip install pnnx`，脚本会自动 `conda activate hand`。

**Q：patch 后变量名对不上？**  
A：查看 `step04_pnnx_patched/patch.log`，必要时对比 `*.py.orig` 手动微调 `patch_pnnx_pose.py`。

**Q：如何对比优化前后精度？**  
A：保留两次 manifest 的 sha256，用同一测试图跑 `scripts/yolo11_pose/test_yolo11_pose.sh`。
