# YOLO26-Pose 模型目录

## 默认部署模型

- `deploy/yolo26n-pose.ncnn.param`
- `deploy/yolo26n-pose.ncnn.bin`

## 转换

```bash
bash scripts/yolo26_pose/download_models.sh
```

等价于 `scripts/yolo26_pose/convert_official.sh`，使用 Ultralytics 官方 NCNN 导出。

## 中间产物

自己跑 `download_models.sh` 之后才会出现，不在版本库里：

- `intermediate/step01_official_pt/` — 官方 `.pt`
- `intermediate/step02_ncnn/` — `yolo26n-pose_ncnn_model/`
- `manifest/latest.json` — 转换记录

## 输出格式

NCNN 模型单 blob `out0`，shape 为 **56 × num_anchors**（640 输入时为 8400）：

| 通道 | 含义 |
|------|------|
| 0-3 | bbox **xywh**（letterbox 像素坐标，中心+宽高） |
| 4 | person score（sigmoid 后） |
| 5-55 | 17 关键点 × (x, y, conf) |

C++ 后处理见 `src/yolo26_pose/person_yolo26_pose.cpp`。
