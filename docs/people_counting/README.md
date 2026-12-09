# 人流量 / 人体检测

批量图片人体检测，输出 VOC 格式预标注；Android 端支持 **场景相似度门控** 跳过无变化帧。

## 算法流程

### PC 批量标注模式

```mermaid
flowchart TD
    A[图片文件夹递归扫描] --> B{断点续跑?}
    B -->|是| C[跳过 processed.txt 已有项]
    B -->|否| D[全量处理]
    C --> E[选择后端]
    D --> E
    E --> F{NanoDet / YoloFast}
    F --> G[letterbox + ncnn 推理]
    G --> H[NMS + 类别过滤 person]
    H --> I{检测到人体?}
    I -->|是| J[with_target/xml VOC 标注]
    I -->|否| K[without_target/xml 空标注]
    J --> L[写入 processed.txt]
    K --> L
```

### Android 实时门控模式

```mermaid
flowchart TD
    A[当前帧 BGR] --> B[similarity 与上一帧]
    B --> C{sim >= 0.7?}
    C -->|是 场景无变化| D[跳过 detect 节省算力]
    C -->|否 场景变化| E[analyze 人体检测]
    E --> F[返回 N×5 框数组]
    D --> G[更新 prev 帧缓存]
    F --> G
```

| 步骤 | 说明 |
|------|------|
| **similarity** | `RobustSceneChange` 多指标融合（直方图、边缘、块相关等），输出 [0,1] |
| **门控阈值** | `DEFAULT_SCENE_THRESHOLD = 0.7`，≥0.7 认为场景静止 |
| **analyze** | NanoDet（默认）或 YoloFastest 检测，返回 `[N, xmin, ymin, xmax, ymax, score, ...]` |

## 模型

| 后端 | 模型 | 说明 |
|------|------|------|
| NanoDet（默认） | `models/people_counting/nanodet-plus-260529-op` | 精度较好 |
| YoloFast | `models/people_counting/person_counting_fastest_coco` | 更快 |

ReID 模块复用同一 NanoDet 权重做 person ROI，见 [reid/README.md](../reid/README.md)。

## 来源

默认检测是 [NanoDet-Plus](https://github.com/RangiLyu/nanodet) 结构。`nanodet-plus-*-op` 文件名里的日期是本仓库导出批次，不是上游发布的 COCO 原包。另一路 `person_counting_fastest_coco` 用 [Yolo-Fastest](https://github.com/dog-qiuqiu/Yolo-Fastest) 结构做人检测。

## API 与 Demo

| 组件 | 路径 |
|------|------|
| API | `include/people_counting/people_counting.h` |
| 动态库 | `libpeople_counting_api.so` |
| PC Demo | `workspace/people_counting/people_counting_main.cpp` |
| Android API | [android_api.md](android_api.md) |
| 脚本 | `scripts/people_counting/test_people_counting.sh` |

## 编译与运行

```bash
cd build_person && make -j people_counting_main
./scripts/people_counting/test_people_counting.sh demo_dataset/20260518-20260529/01012063
./bin/people_counting/people_counting_main demo_dataset/ --resume result nanodet
```

输出目录结构：`run_<时间戳>/with_target/xml/`、`without_target/xml/`、`processed.txt`。
