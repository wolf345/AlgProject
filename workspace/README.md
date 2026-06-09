# workspace — PC 端 Demo 源码

各子目录存放可执行程序的 `main.cpp`，**不在此目录编译**。请在 `AlgProject/build_person` 下通过 CMake 构建。

```bash
cd AlgProject/build_person
cmake -DBUILD_FOR_ANDROID=OFF ..
make -j face_detect_main   # 或 pose_main、people_counting_main 等
```

编译产物目录（与 `workspace/` 模块对应）：

```
build_person/
├── bin/
│   ├── face/          # face_*_main
│   ├── pose/          # pose_main
│   ├── people_counting/
│   └── scene/         # frame_diff_main、scene_similarity_test
├── lib/               # lib*_api.so
└── output_*_x86/      # 部署用拷贝产物（.so + 依赖库）
```

模型路径在编译时由 CMake 注入为 `AlgProject/models/` 绝对路径，可从任意工作目录运行：

```bash
# 方式 1：在 build_person 下
cd AlgProject/build_person
./bin/face/face_detect_main ../demo_dataset/face_dataset/

# 方式 2：在 bin 子目录下直接运行
cd AlgProject/build_person/bin/face
./face_genderage_main ../../../demo_dataset/face_dataset/
```

## 目录结构

| 目录 | 可执行目标 | 说明 |
|------|-----------|------|
| `face/` | `face_detect_main` | 人脸检测 + 5 点 |
| | `face_landmark_main` | 106 点关键点 |
| | `face_landmark_3d68_main` | 68 点 3D + 姿态 |
| | `face_recognize_main` | 人脸特征 / 1:1 / 文件夹两两比对 |
| | `face_genderage_main` | 性别年龄 |
| `pose/` | `pose_main` | 人体姿态 |
| `people_counting/` | `people_counting_main` | 人流量统计 |
| `scene/` | `frame_diff_main` | 帧差 |
| | `scene_similarity_test` | 场景相似度 |
| | `robust_scene_change_main` | 鲁棒场景变化（CMake 中默认注释） |
| `person_detect/` | — | YOLO-Fastest 人体检测 demo（未接入 CMake） |
| `hand/` | — | 手部检测 demo（未接入 CMake） |
| `docs/` | — | 设计说明、API 文档、角度示意图等 |

## 测试脚本

人脸相关测试在 `AlgProject/scripts/test_face_*.sh`，在 `build_person` 目录运行可执行文件。

## 模型与数据

- 模型：`AlgProject/models/`
- 测试数据：`AlgProject/demo_dataset/`
