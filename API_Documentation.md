# 人体姿态 API

这份说明已并入模块文档，避免和头文件路径不一致。

- C++ 接口：`include/pose/pose_detect_api.h` 的 `PoseDetectAPI`
- 算法与 demo：[docs/pose/README.md](docs/pose/README.md)
- Android / Java：[docs/pose/android_api.md](docs/pose/android_api.md)

模型在 `models/pose/person-det-nano.param`、`person-det-nano.bin`、`person-pose-t.param`、`person-pose-t.bin`。PC demo：

```bash
bash scripts/pose/test_pose.sh 1 /path/to/image.jpg
```
