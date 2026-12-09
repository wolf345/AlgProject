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
│   ├── pose/              # pose_main（RTMDet + RTMPose 两阶段）
│   ├── rtmo/              # rtmo_main、rtmo_mnn_main
│   ├── yolo11_pose/       # yolo11_pose_main
│   ├── yolo26_pose/       # yolo26_pose_main
│   ├── yolo_world/        # yolo_world_main
│   ├── mobile_sam/        # mobile_sam_main
│   ├── people_counting/   # people_counting_main
│   ├── hand/              # hand_pose_main
│   └── scene/             # frame_diff_main、scene_similarity_test
├── lib/                   # lib*_api.so
└── output_*_x86/          # 部署用拷贝产物
```

源码与头文件按模块分目录（不再全部堆在 `pose/`）：

```
include/ src/ workspace/
├── pose/          # RTMDet + RTMPose 人体姿态
├── rtmo/          # RTMO 单阶段姿态（ncnn / MNN）
├── yolo11_pose/   # YOLO11-Pose
├── yolo26_pose/   # YOLO26-Pose
├── yolo_world/    # 开放词汇检测
├── mobile_sam/    # 点提示分割
└── common/        # 共享工具（jitterfilter、demo_benchmark）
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
| FastFace 性别年龄 | `face_fastface_main` | `scripts/face/test_face_fastface.sh` | 已接入 |
| retail-0013 性别年龄 | `face_age_gender_retail_main` | `scripts/face/test_face_age_gender_retail.sh` | 已接入 |
| MiVOLO 性别年龄 | `face_mivolo_main` | `scripts/face/test_face_mivolo.sh` | 已接入 |
| 静默活体 | `face_liveness_main` | `scripts/face/test_face_liveness.sh` | 已接入 |
| 表情 / 眼镜 / 口罩 | `face_attr_main` | `scripts/face/test_face_attr.sh` | 已接入 |
| FairFace | `face_fairface_main` | `scripts/face/test_face_fairface.sh` | 已接入 |
| 人体姿态（RTMPose） | `pose_main` | `scripts/pose/test_pose.sh` | 已接入 |
| RTMO 姿态 | `rtmo_main` / `rtmo_mnn_main` | `scripts/rtmo/test_rtmo*.sh` | 已接入 |
| YOLO11-Pose | `yolo11_pose_main` | `scripts/yolo11_pose/test_yolo11_pose.sh` | 已接入 |
| YOLO26-Pose | `yolo26_pose_main` | `scripts/yolo26_pose/test_yolo26_pose.sh` | 已接入 |
| YOLO-World | `yolo_world_main` | `scripts/yolo_world/test_yolo_world.sh` | 已接入 |
| MobileSAM | `mobile_sam_main` | `scripts/mobile_sam/test_mobile_sam.sh` | 已接入 |
| 人流量检测 | `people_counting_main` | `scripts/people_counting/test_people_counting.sh` | 已接入 |
| 行人属性（路口） | `person_attr_main` | `scripts/person_attr/test_person_attr.sh` | 已接入 |
| 行人属性（PP-Human） | `paddle_person_attr_main` | `scripts/person_attr/test_paddle_person_attr.sh` | 已接入 |
| 行人 ReID | `reid_main` | `scripts/reid/` | 已接入 |
| 手部 21 点 | `hand_pose_main` | `scripts/hand/` | 已接入 |
| 手势识别 | `gesture_recognizer_main` | `scripts/mediapipe/` | 已有预编译库时接入 |
| 帧差法 | `frame_diff_main` | `scripts/scene/test_frame_diff.sh` | 已接入 |
| 场景相似度 | `scene_similarity_test` | `scripts/scene/test_scene_similarity.sh` | 已接入 |
| 场景去重 / 成对比较 | `scene_dedup_main` / `scene_pairwise_main` | `scripts/scene/` | 已接入 |
| 鲁棒场景变化 | `robust_scene_change_main` | — | CMake 默认注释 |
| YOLO-Fastest 单图检测 | — | — | `yolo_fastest_main` 未接入 CMake |

---

## face/ — 人脸相关

### face_detect_main

**功能**：SCRFD 人脸检测，输出人脸框 + 5 个关键点，保存可视化结果图。

**模型**：`models/face/det_500m-opt.param` / `.bin`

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

**模型**：`det_500m-opt` + `w600k_mbf-opt`（默认）或 `w600k_r50-opt`

**用法**：

```bash
# 单图：打印最大人脸 512 维特征
./bin/face/face_recognize_main [--model mbf|r50] <图片>

# 双图 1:1 比对
./bin/face/face_recognize_main [--model mbf|r50] <图片1> <图片2> [输出目录]

# 文件夹：两两比对（含自身），生成 pairs.csv
./bin/face/face_recognize_main [--model mbf|r50] <文件夹> [输出目录]
```

`mbf` 是 buffalo_s 的 MobileFaceNet，`r50` 是 buffalo_m/l 的 ResNet50。预处理都是 112 对齐、512 维、L2 归一化，但两套特征不能交叉比对。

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

### face_fastface_main

**功能**：人脸检测 + FastFace 性别年龄。5 点对齐后预测女/男和具体岁数。

**模型**：`det_500m-opt` + `fastface-large-128-opt`（默认）、`fastface-small-112-opt` 或 `fastface-teacher-v2s-128-opt`

**用法**：

```bash
./bin/face/face_fastface_main [--model large|small|teacher] <图片或文件夹> [输出目录]
```

**输出**：`<输出目录>/<文件名>_fastface.jpg`

**示例**：

```bash
./scripts/face/test_face_fastface.sh demo_dataset/face_dataset/
./scripts/face/test_face_fastface.sh --model small demo_dataset/face_dataset/
```

---

### face_age_gender_retail_main

**功能**：人脸检测 + OpenVINO `age-gender-recognition-retail-0013`。检测框拉到 62×62。

**模型**：`det_500m-opt` + `age-gender-retail-0013-opt`

**用法**：

```bash
./bin/face/face_age_gender_retail_main <图片或文件夹> [输出目录]
```

**输出**：`<输出目录>/<文件名>_retail.jpg`

**示例**：

```bash
./scripts/face/test_face_age_gender_retail.sh demo_dataset/face_dataset/
```

---

### face_mivolo_main

**功能**：人脸检测 + MiVOLO v2。人脸框 letterbox 到 384。人体通道按缺失人体填空。

**模型**：`det_500m-opt` + `mivolo-v2-d1-384-opt`

**用法**：

```bash
./bin/face/face_mivolo_main <图片或文件夹> [输出目录]
```

**输出**：`<输出目录>/<文件名>_mivolo.jpg`

**示例**：

```bash
./scripts/face/test_face_mivolo.sh demo_dataset/face_dataset/
```

---

### face_liveness_main

**功能**：人脸检测 + MiniFASNet 静默活体。两路模型分别按 2.7 和 4.0 扩边裁成 80×80，概率相加后分类。

**模型**：`det_500m-opt` + `minifasnetv2` + `minifasnetv1se`

**类别**：0 打印攻击，1 真人，2 屏幕翻拍。图上标注类别名和真人概率。

**用法**：

```bash
./bin/face/face_liveness_main <图片或文件夹> [输出目录]
```

**输出**：`<输出目录>/<文件名>_liveness.jpg`

**示例**：

```bash
./scripts/face/test_face_liveness.sh demo_dataset/face_dataset/
```

---

### face_attr_main

**功能**：人脸检测 + 表情 + 眼镜/口罩。表情用 HSEmotion 8 类；眼镜、墨镜、口罩用 FaceAttribNet 的独立二分类头。

**模型**：`det_500m-opt` + `emotion8-opt` + `face_attrib-opt`

**用法**：

```bash
./bin/face/face_attr_main <图片或文件夹> [输出目录]
```

**输出**：`<输出目录>/<文件名>_attr.jpg`。控制台打印中文类别；图上用英文标注表情、glasses/sunglasses、mask。

**示例**：

```bash
./scripts/face/test_face_attr.sh demo_dataset/face_dataset/
```

---

## pose/ — RTMDet + RTMPose 两阶段人体姿态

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

详细算法说明见 `docs/pose/multi_target.md`、`docs/pose/no_delay_solution.md`。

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

## hand/ — 手部 21 点

`hand_pose_main` 已接入 CMake，模型是 `models/hand/hand_detect_opt_0630` 和 `models/hand/hand-pose-m-opt`。用法见 [docs/hand_pose/README.md](../docs/hand_pose/README.md)。

`hand_demo.cpp` / `hand_demo_api.cpp` 是早期测速程序，图片路径写死，没有加入 CMake。

---

## 模型与数据

- 模型：`AlgProject/models/`
- 测试数据：`AlgProject/demo_dataset/`

## 相关文档

| 文档 | 内容 |
|------|------|
| `docs/pose/android_api.md` | Android SDK API 说明 |
| `docs/pose/multi_target.md` | 多目标姿态选取 |
| `docs/pose/no_delay_solution.md` | 无延时多目标方案 |
| `docs/pose/edge_detection.md` | 边缘检测说明 |
