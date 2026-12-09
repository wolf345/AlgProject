# YOLO26-Pose 脚本

## 一键转换 / 下载模型

```bash
bash scripts/yolo26_pose/download_models.sh
# 或指定型号
MODEL_TAG=yolo26s-pose bash scripts/yolo26_pose/convert_official.sh
```

## PC demo 测试

```bash
cd build_person
cmake -DBUILD_FOR_ANDROID=OFF ..
make -j yolo26_pose_main

bash scripts/yolo26_pose/test_yolo26_pose.sh /path/to/image.jpg
```

## 与 YOLO11-Pose 的差异

| 项目 | YOLO11-Pose | YOLO26-Pose |
|------|-------------|-------------|
| 转换 | TorchScript → pnnx patch → ncnn | Ultralytics 官方 `format=ncnn` |
| 输出 | out0(65×8400) + out1(51×8400) | 单 out0(56×8400) |
| bbox 解码 | C++ DFL softmax | 已在 ncnn 图中完成 |
| 关键点 | C++ 偏移解码 | 已在 ncnn 图中完成 |
| 后处理 | DFL + NMS | 阈值过滤 + NMS |

详细说明见 `docs/yolo26_pose/README.md`。
