# mediapipe — 官方 Gesture Recognizer

当前 MediaPipe 手势识别模型下载、编译与测试入口在本目录。  
模型：`models/mediapipe/gesture_recognizer.task`（官方 `.task`）。

| 脚本 | 说明 |
|------|------|
| `download_official_model.sh` | **当前** 下载官方 gesture_recognizer.task |
| `download_models.sh` | 已弃用，转发到 `download_official_model.sh` |
| `build_official_x86.sh` | Bazel 编译官方 MediaPipe（PC x86） |
| `build_official_android.sh` | Bazel 编译（Android） |
| `install_to_3rdparty.sh` | 安装编译产物到 3rdparty |
| `install_headers_only.sh` | 仅安装头文件 |
| `test_gesture.sh` | PC demo 测试 |

**完整文档**：`docs/mediapipe/README.md`  
ncnn 移植版已弃用，请使用官方 `.task` + Tasks API。

```bash
bash scripts/mediapipe/download_official_model.sh

# 编译官方库（需 clone mediapipe 到 mediapipe/ 或 MP_ROOT）
bash scripts/mediapipe/build_official_x86.sh
bash scripts/mediapipe/test_gesture.sh demo.jpg result_mediapipe_gesture
```
