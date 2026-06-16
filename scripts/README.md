# scripts 目录说明

按功能分子目录，**根目录仅保留本 README**，所有脚本在子目录中。

## 目录结构

```
scripts/
├── build/              # 编译（MNN 库 + AlgProject）
├── rtmo/               # RTMO 单阶段姿态（ncnn / MNN）
├── face/               # 人脸检测 / 关键点 / 识别
├── pose/               # RTMDet + RTMPose 两阶段
├── people_counting/    # 人流量
└── scene/              # 场景变化 / 相似度
```

## build/ — 编译

手动逐步执行（风格同 `face/scripts/convert_1k3d68_manual.sh`）：

| 脚本 | 说明 |
|------|------|
| `build_person.sh` | PC x86：全部算法库 + demo |
| `build_alg_android.sh` | Android：全部算法库 API |

```bash
bash scripts/build/build_person.sh
bash scripts/build/build_alg_android.sh   # 或 ./build_android.sh
```

RTMO 依赖 MNN，首次编译前各执行一次 `build_mnn_x86.sh` / `build_mnn_android.sh`。详见 `scripts/build/README.md`。

## rtmo/ — RTMO 姿态（bottom-up）

| 脚本 | 说明 |
|------|------|
| `convert_rtmo_mnn.sh` | **一键** end2end ONNX → MNN |
| `convert_rtmo_end2end_pnnx.sh` | end2end ONNX → backbone ONNX + DCC 权重 |
| `convert_rtmo_backbone_mnn.sh` | backbone ONNX → MNN |
| `test_rtmo.sh` | PC ncnn demo 测试 |
| `test_rtmo_mnn.sh` | PC MNN demo 单图测试 |

**完整 MNN 转换文档**：`docs/README_rtmo_mnn_convert.md`

```bash
scripts/rtmo/convert_rtmo_mnn.sh          # 一键转换
scripts/rtmo/test_rtmo_mnn.sh demo.jpg out.jpg
```

## face/ — 人脸

| 脚本 | 说明 |
|------|------|
| `convert_*_pnnx.sh` | 从 face 工程拷贝 buffalo_s 模型到 `models/face/` |
| `test_face_*.sh` | 各 face demo 快捷测试 |

## pose/ — 两阶段人体姿态

| 脚本 | 说明 |
|------|------|
| `test_pose.sh` | `pose_main` 测试（单图 / 视频 / 摄像头） |

## people_counting/ — 人流量

| 脚本 | 说明 |
|------|------|
| `test_people_counting.sh` | `people_counting_main` 测试 |

## scene/ — 场景分析

| 脚本 | 说明 |
|------|------|
| `test_frame_diff.sh` | 帧差法 |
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
