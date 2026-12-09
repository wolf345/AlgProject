# 场景分析

帧差运动检测、鲁棒场景相似度、场景去重与成对比较。部分能力通过 `PeopleCounting::similarity()` 复用。

## 算法流程

### 1. 帧差法（frame_diff_main）

```mermaid
flowchart TD
    A[帧序列 文件夹/视频/双图] --> B[转灰度]
    B --> C[abs 当前 - 上一帧]
    C --> D[阈值二值化 默认 25]
    D --> E[形态学去噪可选]
    E --> F{运动像素占比 > 阈值?}
    F -->|是| G[motion/ 输出拼接图]
    F -->|否| H[no_motion/ 输出拼接图]
```

| 步骤 | 说明 |
|------|------|
| 输入 | 相邻两帧或视频逐帧 |
| 核心 | `cv::absdiff` + 固定阈值 |
| 输出 | Prev / Curr / Diff / Mask 四联图 |

### 2. 鲁棒场景相似度（scene_similarity_test）

```mermaid
flowchart TD
    A[相邻帧对] --> B[RobustSceneChange]
    B --> C[多子指标加权融合]
    C --> D[similarity ∈ 0,1]
    D --> E{>= skip_threshold?}
    E -->|是 默认 0.7| F[similar/ 目录]
    E -->|否| G[different/ 目录]
    F --> H[summary.txt 统计]
    G --> H
```

与人流量 Android 门控共用同一相似度实现，阈值默认 **0.7**。

### 3. 场景去重（scene_dedup_main）

对文件夹内图片计算 pairwise 相似度，剔除与已保留集高度相似的冗余帧（适用于监控抽帧去重）。

### 4. 成对比较（scene_pairwise_main）

指定两张图或两文件夹，输出相似度与可视化对比。

## Demo 一览

| 程序 | 功能 | 脚本 |
|------|------|------|
| `frame_diff_main` | 经典帧差运动 | `scripts/scene/test_frame_diff.sh` |
| `scene_similarity_test` | 融合相似度分类 | `scripts/scene/test_scene_similarity.sh` |
| `scene_dedup_main` | 批量去重 | — |
| `scene_pairwise_main` | 双图/双夹相似度 | — |

## 编译与运行

```bash
cd build_person && make -j frame_diff_main scene_similarity_test
./scripts/scene/test_frame_diff.sh demo_dataset/20260518-20260529/01012063
./bin/scene/scene_similarity_test demo_dataset/ 0.7
```

详细参数见 [workspace/README.md](../../workspace/README.md#scene--场景变化--相似度)。
