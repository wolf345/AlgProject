# yolo11_pose — YOLO11-Pose 单阶段姿态（Ultralytics 官方 → ncnn）

当前 **官方** YOLO11-Pose 模型转换与 PC demo 测试入口在本目录。  
模型目录：`models/yolo11_pose/`（`deploy/`、`intermediate/step01..06/`）。

| 脚本 | 说明 |
|------|------|
| `convert_official.sh` | **主流程**：6 步官方转换 + deploy + manifest |
| `download_models.sh` | 等价于 `convert_official.sh` |
| `convert_yolo11_pose_ncnn.sh` | 兼容别名 |
| `download_pretrained_thirdparty.sh` | nihui 预转换（非官方，对照用） |
| `download_multi_person_demo.sh` | 下载多人场景测试图 |
| `test_yolo11_pose.sh` | PC demo 测试（单图 / 文件夹） |

**完整转换文档**：`models/yolo11_pose/README.md`  
**第三方对照**：`models/yolo11_pose/archive/`（可忽略，不影响官方流程）

---

## 准备

```bash
conda activate hand
pip install -U ultralytics pnnx ncnn
```

---

## 脚本一览

| 脚本 | 说明 |
|------|------|
| `convert_official.sh` | **主流程**：6 步官方转换 + deploy + manifest |
| `download_models.sh` | 等价于 `convert_official.sh` |
| `convert_yolo11_pose_ncnn.sh` | 兼容别名 |
| `download_pretrained_thirdparty.sh` | nihui 预转换（非官方，对照用） |
| `download_multi_person_demo.sh` | 下载多人场景测试图 → `demo_dataset/pose/multi_person/` |
| `test_yolo11_pose.sh` | PC demo 测试（单图 / 文件夹） |

---

## 一键转换

```bash
bash scripts/yolo11_pose/download_models.sh
# 或
bash scripts/yolo11_pose/convert_official.sh
```

换 s 版：

```bash
MODEL_TAG=yolo11s-pose IMGSZ=640 bash scripts/yolo11_pose/convert_official.sh
```

---

## 手动逐步执行

与 `convert_official.sh` 内部步骤一致，可在 `AlgProject` 根目录逐条运行：

```bash
conda activate hand
ROOT=$(pwd)
MD=$ROOT/models/yolo11_pose
TAG=yolo11n-pose
STEM=yolo11n_pose
IMGSZ=640

# step01: 官方 .pt
cd $MD/intermediate/step01_official_pt
python3 -c "from ultralytics import YOLO; YOLO('${TAG}.pt')"

# step02: TorchScript
cd $MD/intermediate/step02_torchscript
yolo export model=../step01_official_pt/${TAG}.pt format=torchscript imgsz=$IMGSZ
cp -f ../step01_official_pt/${TAG}.torchscript ./

# step03: pnnx 静态
cd $MD/intermediate/step03_pnnx_static
cp -f ../step02_torchscript/${TAG}.torchscript ./
pnnx ${TAG}.torchscript

# step04: patch
python3 $MD/patch_pnnx_pose.py \
  $MD/intermediate/step03_pnnx_static/${STEM}_pnnx.py \
  --output $MD/intermediate/step04_pnnx_patched/${STEM}_pnnx_patched.py \
  --log $MD/intermediate/step04_pnnx_patched/patch.log

# step05: 动态 TorchScript
python3 $MD/export_patched_torchscript.py \
  $MD/intermediate/step04_pnnx_patched/${STEM}_pnnx_patched.py \
  --output-dir $MD/intermediate/step05_torchscript_dyn

# step06: pnnx 动态 ncnn
cd $MD/intermediate/step06_ncnn
cp -f ../step05_torchscript_dyn/${STEM}_pnnx_patched.pt ./
pnnx ${STEM}_pnnx_patched.pt \
  inputshape="[1,3,${IMGSZ},${IMGSZ}]" \
  inputshape2="[1,3,$((IMGSZ/2)),$((IMGSZ/2))]"

# deploy
cp -f ${STEM}_pnnx_patched.ncnn.param $MD/deploy/yolo11n-pose.ncnn.param
cp -f ${STEM}_pnnx_patched.ncnn.bin   $MD/deploy/yolo11n-pose.ncnn.bin

# manifest
python3 $MD/write_manifest.py --root $MD --model-tag $TAG \
  --output $MD/manifest/${TAG}_manual.json
```

---

## 测试

```bash
# 编译
cd build_person && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j yolo11_pose_main

# 单图
bash scripts/yolo11_pose/test_yolo11_pose.sh demo_dataset/pose/bus.jpg

# 文件夹（含耗时统计）
./bin/yolo11_pose/yolo11_pose_main demo_dataset/pose/multi_person/ result_yolo11_pose/
./bin/yolo11_pose/yolo11_pose_main demo_dataset/face_dataset/ result_yolo11_pose/
```

---

## 环境变量

| 变量 | 默认 | 说明 |
|------|------|------|
| `CONDA_ENV` | `hand` | conda 环境 |
| `MODEL_TAG` | `yolo11n-pose` | Ultralytics 模型 tag |
| `IMGSZ` | `640` | 导出 / pnnx 输入尺寸 |
| `RUN_OPTIMIZE` | `1` | 是否 ncnnoptimize |

---

## 产物目录

```
models/yolo11_pose/
├── intermediate/step01..06/   # 各步中间文件（勿删，供优化对照）
├── deploy/                    # C++ 默认加载
├── manifest/latest.json       # sha256 + 工具链版本
└── deploy_thirdparty/         # [可选] nihui 预转换对照
```
