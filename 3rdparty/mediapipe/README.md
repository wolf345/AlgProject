# 官方 MediaPipe 第三方库

由 `scripts/mediapipe/build_official_x86.sh` 安装：

```
3rdparty/mediapipe/
├── include/mediapipe/tasks/c/   # C API 头文件
└── lib/
    ├── x86/libgesture_recognizer.so
    ├── android_arm64-v8a/libgesture_recognizer.so
    └── android_armeabi-v7a/libgesture_recognizer.so
```

仅头文件（无 .so）时可先运行：

```bash
bash scripts/mediapipe/install_headers_only.sh
```
