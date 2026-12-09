# scripts 目录说明

按功能分子目录，**根目录仅保留本 README**，各子目录均有独立 `README.md`（脚本索引 + 用法）。

## 目录结构

```
scripts/
├── build/              # 编译（MNN 库 + AlgProject）          → scripts/build/README.md
├── rtmo/               # RTMO 单阶段姿态（ncnn / MNN）         → scripts/rtmo/README.md
├── yolo11_pose/        # YOLO11-Pose 单阶段姿态（ncnn）       → scripts/yolo11_pose/README.md
├── yolo26_pose/        # YOLO26-Pose 单阶段姿态（ncnn）       → scripts/yolo26_pose/README.md
├── yolo_world/         # YOLOv8-Worldv2 开放词汇检测（ncnn）  → scripts/yolo_world/README.md
├── mobile_sam/         # MobileSAM 点提示分割（ncnn）         → scripts/mobile_sam/README.md
├── face/               # 人脸检测 / 关键点 / 识别             → scripts/face/README.md
├── hand/               # 手部检测 + 21 关键点                 → scripts/hand/README.md
├── reid/               # 人体 ReID                            → scripts/reid/README.md
├── person_attr/        # 行人属性 crossroad-0230 / PP-Human   → scripts/person_attr/README.md
├── pose/               # RTMDet + RTMPose 两阶段               → scripts/pose/README.md
├── people_counting/    # 人流量 / 人体检测批量标注              → scripts/people_counting/README.md
├── scene/              # 场景变化 / 相似度                    → scripts/scene/README.md
└── mediapipe/          # MediaPipe 手势识别                   → scripts/mediapipe/README.md
```

## build/ — 编译

手动逐步执行（风格同 `face/scripts/convert_1k3d68_manual.sh`）：

| 脚本                     | 说明                      |
| ------------------------ | ------------------------- |
| `build_person.sh`      | PC x86：全部算法库 + demo |
| `build_alg_android.sh` | Android：全部算法库 API   |

```bash
bash scripts/build/build_person.sh
bash scripts/build/build_alg_android.sh   # 或 ./build_android.sh
```

RTMO 依赖 MNN，首次编译前各执行一次 `build_mnn_x86.sh` / `build_mnn_android.sh`。详见 `scripts/build/README.md`。

## rtmo/ — RTMO 姿态（bottom-up）

| 脚本                             | 说明                                     |
| -------------------------------- | ---------------------------------------- |
| `convert_rtmo_mnn.sh`          | **一键** end2end ONNX → MNN       |
| `convert_rtmo_end2end_pnnx.sh` | end2end ONNX → backbone ONNX + DCC 权重 |
| `convert_rtmo_backbone_mnn.sh` | backbone ONNX → MNN                     |
| `test_rtmo.sh`                 | PC ncnn demo 测试                        |
| `test_rtmo_mnn.sh`             | PC MNN demo 单图测试                     |

**完整 MNN 转换文档**：`docs/rtmo/README_mnn_convert.md`

```bash
scripts/rtmo/convert_rtmo_mnn.sh          # 一键转换
scripts/rtmo/test_rtmo_mnn.sh demo.jpg out.jpg
```

## yolo11_pose/ — YOLO11-Pose 姿态（单阶段，Ultralytics 官方转换）

| 脚本                                  | 说明                                                              |
| ------------------------------------- | ----------------------------------------------------------------- |
| `download_models.sh`                | **官方** 一键：Ultralytics .pt → ncnn（保留 intermediate） |
| `convert_official.sh`               | 同上，完整 6 步流程                                               |
| `convert_yolo11_pose_ncnn.sh`       | 兼容别名                                                          |
| `download_pretrained_thirdparty.sh` | nihui 预转换（非官方，对照用）                                    |
| `download_multi_person_demo.sh`     | 下载多人场景测试图                                                |
| `test_yolo11_pose.sh`               | PC demo 测试（单图 / 文件夹）                                     |

**完整转换文档**：`models/yolo11_pose/README.md` · `scripts/yolo11_pose/README.md`

```bash
conda activate hand && pip install -U ultralytics pnnx ncnn
bash scripts/yolo11_pose/download_models.sh
bash scripts/yolo11_pose/test_yolo11_pose.sh demo.jpg out.jpg
```

## yolo26_pose/ — YOLO26-Pose 姿态（单阶段，Ultralytics 官方 NCNN）

| 脚本                    | 说明                                           |
| ----------------------- | ---------------------------------------------- |
| `download_models.sh`  | **官方** 一键：Ultralytics .pt → ncnn         |
| `convert_official.sh` | 同上                                           |
| `test_yolo26_pose.sh` | PC demo 测试（单图 / 文件夹）                  |

**文档**：`models/yolo26_pose/README.md` · `docs/yolo26_pose/README.md`

```bash
conda activate hand && pip install -U ultralytics ncnn
bash scripts/yolo26_pose/download_models.sh
bash scripts/yolo26_pose/test_yolo26_pose.sh demo.jpg out.jpg
```

## yolo_world/ — YOLOv8-Worldv2 开放词汇检测

| 脚本                    | 说明                                           |
| ----------------------- | ---------------------------------------------- |
| `download_models.sh`  | 下载基础 `yolov8s-worldv2.pt`                 |
| `test_yolo_world.sh`  | PC demo 测试（`CLASSES=person,car,bus`）       |

**文档**：`models/yolo_world/README.md` · `docs/yolo_world/README.md`

```bash
conda activate hand && pip install -U ultralytics ncnn
bash scripts/yolo_world/download_models.sh
CLASSES=person,car,bus bash scripts/yolo_world/test_yolo_world.sh demo.jpg
```

## mobile_sam/ — MobileSAM 点提示分割

| 脚本                    | 说明                              |
| ----------------------- | --------------------------------- |
| `download_models.sh`  | 下载 pt + ONNX 导出 + pnnx 转 NCNN |
| `test_mobile_sam.sh`  | PC demo（`PX`/`PY` 点击坐标）      |

**文档**：`models/mobile_sam/README.md` · `docs/mobile_sam/README.md`

```bash
bash scripts/mobile_sam/download_models.sh
PX=500 PY=375 bash scripts/mobile_sam/test_mobile_sam.sh bus.jpg
```

## face/ — 人脸

| 脚本                  | 说明                                              |
| --------------------- | ------------------------------------------------- |
| `convert_*_pnnx.sh` | buffalo 系列依赖仓库外的 `../face`；FairFace 等脚本可单独跑 |
| `test_face_*.sh`    | 各 face demo 快捷测试                             |

## pose/ — 两阶段人体姿态

| 脚本             | 说明                                       |
| ---------------- | ------------------------------------------ |
| `test_pose.sh` | `pose_main` 测试（单图 / 视频 / 摄像头） |

## people_counting/ — 人流量

| 脚本                        | 说明                          |
| --------------------------- | ----------------------------- |
| `test_people_counting.sh` | `people_counting_main` 测试 |

## scene/ — 场景分析

| 脚本                         | 说明       |
| ---------------------------- | ---------- |
| `test_frame_diff.sh`       | 帧差法     |
| `test_scene_similarity.sh` | 场景相似度 |

## 常用命令

```bash
# PC 编译全部算法库
bash scripts/build/build_person.sh

# Android 编译全部算法库 API
bash scripts/build/build_alg_android.sh
# 或: ./build_android.sh

# RTMO 模型转换与测试（MNN 首次需 build_mnn_x86.sh）
scripts/rtmo/convert_rtmo_mnn_manual.sh
scripts/rtmo/test_rtmo_mnn.sh demo.jpg out.jpg
```

环境变量：`BUILD_DIR` 可指定编译目录；`MNN_OPENCL=0` 可关闭 PC OpenCL。
