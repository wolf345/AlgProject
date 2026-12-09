# YOLOv8-Worldv2 开放词汇检测

## 概述

基于 Ultralytics YOLOv8s-Worldv2，支持运行时通过 `set_classes()` 自由设置开放词汇类别。

官方 NCNN 导出会将文本 embedding 融合进检测头，因此**每次更换类别列表**需要重新融合导出 NCNN。本模块通过 **cache 目录**缓存已导出的模型，相同类别列表二次调用会直接加载缓存。

## 目录结构

```
models/yolo_world/
  base/yolov8s-worldv2.pt      # 基础权重（download_models.sh）
  fuse_export_ncnn.py          # 融合 + export ncnn
  cache/<hash>/                # 按类别列表缓存
    model.ncnn.param
    model.ncnn.bin
    meta.json
```

## 快速开始

```bash
# 1. 下载基础 .pt
bash scripts/yolo_world/download_models.sh

# 2. 编译
cd build_person && cmake --build . --target yolo_world_main

# 3. 运行 demo
bash scripts/yolo_world/test_yolo_world.sh /path/to/image.jpg

# 自定义类别
CLASSES=person,helmet,vest bash scripts/yolo_world/test_yolo_world.sh bus.jpg
```

## API 用法

```cpp
#include "yolo_world_api.h"

YoloWorldAPI api;
api.set_classes({"person", "helmet", "vest"});  // 首次会融合导出（数秒），之后走缓存
std::vector<YoloWorldObject> objects;
api.detect(bgr, objects, 0.25f, 0.45f);
api.draw(bgr, objects);
```

## 来源

基础权重是 Ultralytics 的 `yolov8s-worldv2.pt`，开放词汇检测，运行时用文本换类别。仓库：[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)。`scripts/yolo_world/download_models.sh` 下载 `.pt`，换类别列表时再融合导出 ncnn。

## 技术说明

| 项目 | 说明 |
|------|------|
| 输入 | 640×640 letterbox 方形 |
| 输出 | 单 blob `out0`，shape `(4+nc)×8400` |
| 后处理 | 多类 argmax + xywh→xyxy + per-class NMS |
| 开放词 | `set_classes` 调 Python `fuse_export_ncnn.py` |

## 依赖

- conda 环境 `hand`（ultralytics、ncnn）
- 首次 `set_classes` 需要本机可执行 `python3` 且能 import ultralytics

## 错误码

| 返回值 | 含义 |
|--------|------|
| -1 | 类别为空 |
| -2 | 基础 .pt 不存在 |
| -3 | fuse 脚本不存在 |
| -4 | 无法创建 cache 目录 |
| -5 | 融合导出失败 |
| -6/-7 | NCNN load 失败 |
| -8 | 未调用 set_classes |
