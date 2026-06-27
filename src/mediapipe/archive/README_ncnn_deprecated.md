# ncnn 移植版（已弃用）

以下文件为早期 ncnn 移植实现，**不再参与编译**。官方 MediaPipe 后端见：

- `gesture_recognizer_api.cpp`（调用官方 Tasks C API）
- `docs/README_mediapipe_official.md`
- `scripts/mediapipe/build_official_x86.sh`

| 文件 | 说明 |
|------|------|
| `hand_landmarker.cpp` | palm + landmark ncnn 流水线 |
| `hand_landmark_detect.cpp` | hand landmark 子模块 |
| `gesture_classifier.cpp` | 21 点几何规则分类 |
