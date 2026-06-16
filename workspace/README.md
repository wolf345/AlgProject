# workspace — PC 端 Demo 与测试程序

各子目录存放可执行程序的 `main.cpp`，**不在此目录编译**。请在 `AlgProject/build_person` 下通过 CMake 构建。

```bash
cd AlgProject/build_person
cmake -DBUILD_FOR_ANDROID=OFF ..
make -j face_detect_main   # 或 pose_main、people_counting_main 等
```

编译产物目录：

```
build_person/
├── bin/
│   ├── face/              # face_*_main
│   ├── pose/              # pose_main
│   ├── people_counting/   # people_counting_main
│   └── scene/             # frame_diff_main、scene_similarity_test
├── lib/                   # lib*_api.so
└── output_*_x86/          # 部署用拷贝产物
```

模型路径在编译时由 CMake 注入为 `AlgProject/models/` 绝对路径，可从任意工作目录运行。

快捷测试脚本位于 `AlgProject/scripts/<模块>/test_*.sh`（如 `scripts/face/test_face_detect.sh`），在 `build_person` 目录或项目根目录均可调用。

---

## 测试程序一览

| 程序 | CMake 目标 | 快捷脚本 | 状态 |
|------|-----------|---------|------|
| 人脸检测 | `face_detect_main` | `scripts/face/test_face_detect.sh` | 已接入 |
| 106 点关键点 | `face_landmark_main` | `scripts/face/test_face_landmark.sh` | 已接入 |
| 68 点 3D 关键点 | `face_landmark_3d68_main` | `scripts/face/test_face_landmark_3d68.sh` | 已接入 |
| 人脸特征 / 比对 | `face_recognize_main` | `scripts/face/test_face_recognize.sh` | 已接入 |
| 性别年龄 | `face_genderage_main` | `scripts/face/test_face_genderage.sh` | 已接入 |
| 人体姿态 | `pose_main` | `scripts/pose/test_pose.sh` | 已接入 |
| 人流量检测 | `people_counting_main` | `scripts/people_counting/test_people_counting.sh` | 已接入 |
| 帧差法 | `frame_diff_main` | `scripts/scene/test_frame_diff.sh` | 已接入 |
| 场景相似度 | `scene_similarity_test` | `scripts/scene/test_scene_similarity.sh` | 已接入 |
| 鲁棒场景变化 | `robust_scene_change_main` | — | CMake 默认注释 |
| YOLO-Fastest 人体检测 | — | — | 未接入 CMake |
| 手部检测 | — | — | 未接入 CMake |

---

## face/ — 人脸相关

### face_detect_main

**功能**：SCRFD 人脸检测，输出人脸框 + 5 个关键点，保存可视化结果图。

**模型**：`models/det_500m-opt.param` / `.bin`

**用法**：

```bash
./bin/face/face_detect_main <图片或文件夹> [输出目录]
```

| 参数 | 说明 | 默认 |
|------|------|------|
| 输入 | 单张图片或文件夹（递归扫描 jpg/png/bmp/webp） | — |
| 输出目录 | 结果根目录，每次运行创建 `run_时间戳/` 子目录 | `result_face/` |

**输出**：`<输出目录>/run_<时间戳>/` 下按输入路径结构保存带框和关键点的 jpg。

**示例**：

```bash
./scripts/face/test_face_detect.sh demo_dataset/face_dataset/
./bin/face/face_detect_main demo_dataset/face_dataset/ result_face
```

---

### face_landmark_main

**功能**：人脸检测 + 106 点 2D 关键点，绘制关键点可视化。

**模型**：`det_500m-opt` + `2d106det-opt`

**用法**：

```bash
./bin/face/face_landmark_main <图片或文件夹> [输出目录]
```

**输出**：`<输出目录>/<文件名>_landmark.jpg`

**示例**：

```bash
./scripts/face/test_face_landmark.sh demo_dataset/face_dataset/
```

---

### face_landmark_3d68_main

**功能**：人脸检测 + 68 点 3D 关键点，绘制 3D 姿态（pitch/yaw/roll）与关键点。

**模型**：`det_500m-opt` + `1k3d68-opt`

**用法**：

```bash
./bin/face/face_landmark_3d68_main <图片或文件夹> [输出目录]
```

**输出**：`<输出目录>/run_<时间戳>/` 下保存可视化 jpg。

**示例**：

```bash
./scripts/face/test_face_landmark_3d68.sh demo_dataset/face_dataset/
```

---

### face_recognize_main

**功能**：人脸检测 + w600k_mbf 特征提取；支持单图特征打印、双图 1:1 比对、文件夹两两比对。

**模型**：`det_500m-opt` + `w600k_mbf-opt`

**用法**：

```bash
# 单图：打印最大人脸 512 维特征
./bin/face/face_recognize_main <图片>

# 双图 1:1 比对
./bin/face/face_recognize_main <图片1> <图片2> [输出目录]

# 文件夹：两两比对（含自身），生成 pairs.csv
./bin/face/face_recognize_main <文件夹> [输出目录]
```

**输出**：

- 双图/文件夹：`result_face_recognize/run_<时间戳>/` 下拼接对比图 + `pairs.csv`
- 比对阈值：余弦相似度 ≥ 0.4 判定 SAME

**示例**：

```bash
./scripts/face/test_face_recognize.sh demo_dataset/face_dataset/
./bin/face/face_recognize_main img_a.jpg img_b.jpg
```

---

### face_genderage_main

**功能**：人脸检测 + 性别年龄估计，在图上标注 M/F 和年龄。

**模型**：`det_500m-opt` + `genderage-opt`

**用法**：

```bash
./bin/face/face_genderage_main <图片或文件夹> [输出目录]
```

**输出**：`<输出目录>/<文件名>_genderage.jpg`

**示例**：

```bash
./scripts/face/test_face_genderage.sh demo_dataset/face_dataset/
```

---

## pose/ — 人体姿态

### pose_main

**功能**：人体检测 + RTMPose 姿态估计，支持单图、视频、多目标、主目标选取等多种 demo 模式。

**模型**：`person-det-nano` + `person-pose-t`

**用法**：

```bash
./bin/pose/pose_main <mode> <path> [output_path]
```

| mode | 功能 | path | output_path |
|------|------|------|-------------|
| 0 | 摄像头（当前未启用） | 摄像头 ID | — |
| 1 | 单张图片 demo | 图片路径 | — |
| 2 | 视频：全帧姿态 | 输入视频 | 输出视频 |
| 3 | 视频：主目标姿态 | 输入视频 | 输出视频 |
| 4 | 视频：全部目标姿态 | 输入视频 | 输出视频 |
| 5 | 视频：固定参考点主目标 | 输入视频 | 输出视频 |
| 7 | 视频：多目标（topN 选取） | 输入视频 | 输出视频 |
| 8 | 视频：多目标无延时版 | 输入视频 | 输出视频 |
| 9 | 视频：多目标 + 运动检测 | 输入视频 | 输出视频 |
| 10 | 摄像头或视频实时预览 | 摄像头 ID 或视频路径 | — |

**示例**：

```bash
./scripts/pose/test_pose.sh 1 demo_dataset/pose/sample.jpg
./bin/pose/pose_main 2 input.mp4 output.mp4
./bin/pose/pose_main 10 0          # 打开摄像头 0
```

详细算法说明见 `docs/README_multi_target.md`、`docs/README_no_delay_solution.md`。

---

## people_counting/ — 人流量

### people_counting_main

**功能**：人体检测（NanoDet 或 YOLO-Fastest），批量处理图片并输出 VOC 格式预标注 XML，支持断点续跑。

**模型**：

- 默认 NanoDet：`nanodet-plus-260529-op`
- 可选 YOLO-Fastest：`person_counting_fastest_coco`

**用法**：

```bash
./bin/people_counting/people_counting_main <图片或文件夹> [--resume] [yolofast|nanodet] [输出根目录]
```

| 参数 | 说明 |
|------|------|
| `--resume` | 断点续跑，跳过 `processed.txt` 中已处理项 |
| `yolofast` / `nanodet` | 选择检测后端，默认 nanodet |
| 输出根目录 | 默认 `result/` |

**输出**（每次任务创建 `run_<时间戳>/`，`run_active` 为符号链接）：

```
run_<时间戳>/
├── with_target/xml/     # 检测到人的 VOC 标注
├── without_target/xml/  # 无人的空标注
└── processed.txt        # 断点续跑清单
```

**示例**：

```bash
./scripts/people_counting/test_people_counting.sh demo_dataset/20260518-20260529/01012063
./bin/people_counting/people_counting_main demo_dataset/ --resume result
```

---

## scene/ — 场景变化 / 相似度

### frame_diff_main

**功能**：经典帧差法，判断相邻帧是否有运动，输出对比拼接图。

**用法**：

```bash
# 文件夹：按文件名排序相邻帧 1v1 比较
./bin/scene/frame_diff_main <图片文件夹> [像素阈值] [输出目录]

# 视频：逐帧与上一帧比较
./bin/scene/frame_diff_main <视频路径> [像素阈值] [输出目录]

# 双图
./bin/scene/frame_diff_main <图片1> <图片2> [像素阈值] [输出目录]
```

| 参数 | 说明 | 默认 |
|------|------|------|
| 像素阈值 | 灰度差二值化阈值 [0,255] | 25 |
| 输出目录 | | `frame_diff_result/run_<时间戳>/` |

**输出**：`motion/`（有运动）、`no_motion/`（无运动）子目录下的 Prev/Curr/Diff/Mask 拼接图。

**示例**：

```bash
./scripts/scene/test_frame_diff.sh demo_dataset/20260518-20260529/01012063
```

---

### scene_similarity_test

**功能**：调用 `PeopleCounting::similarity()`（RobustSceneChange 多指标融合），对相邻帧或双图计算相似度，保存分类结果。

**用法**：

```bash
./bin/scene/scene_similarity_test <图片文件夹> [skip_threshold] [输出目录]
./bin/scene/scene_similarity_test <图片1> <图片2> [skip_threshold] [输出目录]
```

| 参数 | 说明 | 默认 |
|------|------|------|
| skip_threshold | 相似度门控阈值 [0,1]，≥ 阈值视为 similar | 0.7 |
| 输出目录 | | `scene_similarity_result/` |

**输出**：

```
<out>/run_<文件夹名>_<YYYYMMDD>_<HHMMSS>/
├── similar/<子文件夹>/    # similarity >= threshold
├── different/<子文件夹>/  # 有变化
└── summary.txt
```

**示例**：

```bash
./scripts/scene/test_scene_similarity.sh
# 或指定环境变量
IMG1=a.jpg IMG2=b.jpg THRESHOLD=0.7 FOLDER=demo_dataset/xxx ./scripts/scene/test_scene_similarity.sh
```

---

### robust_scene_change_main

**功能**：与 `scene_similarity_test` 类似，但直接使用 `RobustSceneChange`，输出含 diff/mask 等详细指标的拼接图。

**状态**：CMake 中默认注释，需手动取消注释后编译。

**用法**：

```bash
./bin/scene/robust_scene_change_main <图片文件夹> [skip_threshold] [输出目录]
./bin/scene/robust_scene_change_main <图片1> <图片2> [skip_threshold] [输出目录]
```

默认阈值 0.92（与 scene_similarity_test 的 0.7 不同）。

---

## person_detect/ — 未接入 CMake

### yolo_fastest_main

**功能**：YOLO-Fastestv2 单图人体检测，画框保存。

**模型**：`yolo-fastestv2-opt`

**用法**（需手动编译或自行加入 CMake）：

```bash
./yolo_fastest_main <输入图片> [输出图片路径]
```

默认输出：`person_detect_yolofast_output.png`

---

## hand/ — 未接入 CMake

### hand_demo.cpp / hand_demo_api.cpp

**功能**：手部检测性能 benchmark（循环 100/1000 次测速），硬编码图片路径，仅供开发调试。

**模型**：`hand_detect_opt_0630` 或 `hand_062502_opt`

**状态**：路径写死、未接入 CMake，使用前需修改源码中的模型和图片路径。

---

## 模型与数据

- 模型：`AlgProject/models/`
- 测试数据：`AlgProject/demo_dataset/`

## 相关文档

| 文档 | 内容 |
|------|------|
| `docs/api_v1.0.md` | Android SDK API 说明 |
| `docs/README_multi_target.md` | 多目标姿态选取 |
| `docs/README_no_delay_solution.md` | 无延时多目标方案 |
| `docs/README_simple_edge_detection.md` | 边缘检测说明 |
