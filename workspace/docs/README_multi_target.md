# 多目标姿态检测功能说明

## 功能概述

新增的 `multi_target_demo` 函数实现了以下功能：

1. **检测补偿机制**：当检测结果不稳定时，使用上一帧的结果进行补偿
2. **面积排序**：按目标面积大小进行降序排序
3. **前N个目标选择**：通过参数设置选择前N个最大的目标
4. **多目标姿态估计**：对选中的目标进行姿态估计和可视化

## 函数签名

```cpp
cv::Mat multi_target_demo(PoseDetectAPI &pose_api, const cv::Mat &input_image, float detThresh, float keypointScoreThresh, int topN)
```

### 参数说明

- `pose_api`: 姿态检测API对象
- `input_image`: 输入图像
- `detThresh`: 检测阈值（默认0.35）
- `keypointScoreThresh`: 关键点置信度阈值（默认0.35）
- `topN`: 选择前N个目标（默认3）

## 使用方法

### 命令行调用

```bash
# 使用mode 7进行多目标检测
./pose_main 7 input_video.mp4 output_video.mp4
```

### 代码调用示例

```cpp
PoseDetectAPI pose_api;
// 初始化API...

cv::Mat input_image = cv::imread("input.jpg");
cv::Mat result = multi_target_demo(pose_api, input_image, 0.35f, 0.35f, 3);
cv::imshow("Multi-Target Result", result);
```

## 功能特点

### 1. 检测补偿机制
- 当检测到的目标数量发生变化时，会使用上一帧的结果进行补偿
- 最大补偿帧数：10帧
- 避免因检测不稳定导致的闪烁

### 2. 面积过滤和排序
- 过滤掉面积过大的目标（面积比例 > 0.8）
- 按目标面积降序排序
- 选择前N个最大的有效目标

### 3. 多目标姿态估计
- 对每个选中的目标进行姿态估计
- 为每个目标分配不同的颜色进行区分
- 显示骨架、关键点和目标信息

### 4. 可视化效果
- 不同颜色的检测框标识不同目标
- 显示目标编号、面积和关键点数量
- 实时显示总体统计信息
- 显示补偿状态

## 输出信息

函数会在控制台输出以下信息：
- 检测到的目标总数
- 有效目标数量
- 选中的目标数量
- 每个目标的面积和关键点数量
- 补偿状态信息

## 参数调整建议

- `detThresh`: 0.25-0.45，根据检测精度需求调整
- `keypointScoreThresh`: 0.25-0.45，根据关键点质量需求调整
- `topN`: 1-5，根据场景中目标数量调整

## 注意事项

1. 函数使用静态变量保存上一帧结果，适合连续视频处理
2. 面积过滤阈值可根据实际场景调整
3. 补偿机制有助于提高检测稳定性，但可能影响实时性
4. 建议在目标数量较少的场景中使用（如监控、体育分析等） 