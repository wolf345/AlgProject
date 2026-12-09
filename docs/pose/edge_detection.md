# 简化边缘检测与智能补偿功能

## 功能概述

`multi_target_demo_with_motion_detection` 函数实现了简化的边缘检测功能，当目标接近图像边缘时，如果后续目标个数减少，就减少或停止补偿，避免在目标离开画面时仍显示旧的关键点。

## 核心功能

### 1. 边缘检测
- **边缘阈值**：`edge_threshold = 0.35f`，表示距离图像边缘35%以内认为接近边缘
- **检测逻辑**：计算目标框边缘到图像边缘的距离
- **触发条件**：当目标框的任何边缘距离图像边界小于阈值时，标记为边缘目标

### 2. 智能补偿决策
```cpp
// 如果目标个数减少，且之前有目标接近边缘，减少补偿
if (objects.size() < last_object_count_multi && edge_target_count > 0) {
    // 目标个数减少且之前有边缘目标，不进行补偿
    should_compensate = false;
    std::cout << "目标个数减少(" << objects.size() << " < " << last_object_count_multi 
              << ")，且之前有边缘目标(" << edge_target_count << ")，跳过补偿" << std::endl;
} else {
    // 正常补偿
    objects = last_objects_multi;
    lost_count_multi++;
}
```

## 使用方法

### 编译和运行
```bash
# 编译
cd AlgProject/build_person
cmake -DBUILD_FOR_ANDROID=OFF .. && make -j pose_main

# 运行带边缘检测的多目标检测（视频文件）
./bin/pose/pose_main 9 input_video.mp4 output_video.mp4

# 运行带边缘检测的多目标检测（摄像头）
./bin/pose/pose_main 10 /dev/video0
```

### 参数说明
- `mode=9`：使用带边缘检测的多目标检测模式（视频文件）
- `mode=10`：使用带边缘检测的多目标检测模式（摄像头）
- `input_video.mp4`：输入视频文件
- `output_video.mp4`：输出视频文件
- `camera_path`：摄像头设备路径（如 `/dev/video0`）

## 参数说明

### 可调参数
```cpp
static float edge_threshold = 0.35f;       // 边缘阈值，距离边缘35%以内
static int max_lost_frames = 10;           // 最大补偿帧数
static int edge_target_count = 0;          // 记录接近边缘的目标数量
```

### 参数调优建议

#### 边缘阈值调优
- **小值（0.2-0.3）**：更早检测到边缘目标，适合快速移动场景
- **大值（0.4-0.5）**：延迟检测，适合慢速移动场景

## 使用场景

### 1. 目标离开画面
- **场景**：人物走向画面边缘
- **效果**：系统检测到边缘目标，当目标个数减少时停止补偿

### 2. 多目标场景
- **场景**：多个目标同时存在，部分接近边缘
- **效果**：根据边缘目标数量和目标个数变化决定是否补偿

## 可视化信息

### 控制台输出
```
目标 0 接近边缘 (左:0.15 右:0.85 上:0.20 下:0.80)
目标 1 接近边缘 (右:0.25 下:0.30)
目标个数减少(2 < 3)，且之前有边缘目标(2)，跳过补偿
```

### 画面显示
- **边缘检测信息**：显示接近边缘的目标数量
- **智能补偿状态**：显示是否跳过补偿及原因
- **补偿状态**：显示当前补偿帧数

## 技术实现

### 1. 框边缘计算
```cpp
// 直接使用目标框的边界进行边缘检测
const cv::Rect& rect = objects[i].rect;
// 计算框的四个边缘到图像边界的距离
```

### 2. 边缘距离计算
```cpp
// 计算框边缘到图像边缘的距离
const cv::Rect& rect = objects[i].rect;
float left_distance = (float)rect.x / image.cols;                    // 左边缘到左边界
float right_distance = (float)(image.cols - rect.x - rect.width) / image.cols;  // 右边缘到右边界
float top_distance = (float)rect.y / image.rows;                     // 上边缘到上边界
float bottom_distance = (float)(image.rows - rect.y - rect.height) / image.rows; // 下边缘到下边界

// 检查是否有任何边缘接近图像边界
bool near_left = left_distance < edge_threshold;
bool near_right = right_distance < edge_threshold;
bool near_top = top_distance < edge_threshold;
bool near_bottom = bottom_distance < edge_threshold;

bool near_edge = near_left || near_right || near_top || near_bottom;
```

## 边缘检测优势

### 框边缘 vs 中心点检测
- **更精确**：直接检测目标框边缘，而不是中心点
- **更敏感**：大目标即使中心点远离边缘，框边缘也可能接近边界
- **更准确**：避免因目标大小不同导致的检测偏差

### 四个方向检测
- **左边缘**：检测目标是否接近图像左边界
- **右边缘**：检测目标是否接近图像右边界
- **上边缘**：检测目标是否接近图像上边界
- **下边缘**：检测目标是否接近图像下边界

## 效果对比

| 场景 | 原始补偿 | 智能补偿 |
|------|----------|----------|
| 目标接近边缘 | 继续补偿，显示旧关键点 | 记录边缘目标数量 |
| 目标个数减少 | 继续补偿，延时显示 | 检查边缘目标，决定是否补偿 |
| 目标离开画面 | 延时显示10帧 | 立即停止显示 |
| 多目标混合 | 统一补偿策略 | 根据边缘目标数量决定 |

## 函数对比

| 函数 | 功能特点 | 适用场景 |
|------|----------|----------|
| `multi_target_demo` | 基础多目标检测，简单补偿 | 一般场景 |
| `multi_target_demo_no_delay` | 避免延时的多目标检测 | 实时应用 |
| `multi_target_demo_with_motion_detection` | 简化边缘检测，智能补偿 | 边缘检测场景 |

## 完整使用示例

### 1. 视频文件处理
```bash
# 编译程序
cd AlgProject/build_person
cmake -DBUILD_FOR_ANDROID=OFF .. && make -j pose_main

# 处理视频文件
./bin/pose/pose_main 9 input_video.mp4 output_video.mp4
```

### 2. 摄像头实时处理
```bash
# 使用默认摄像头
./bin/pose/pose_main 10 /dev/video0

# 使用外接摄像头
./bin/pose/pose_main 10 /dev/video1
```

### 3. 交互控制
- **ESC键**：退出程序
- **Q键**：退出程序
- **实时显示**：边缘检测信息和智能补偿状态

### 4. 参数调优建议
```cpp
// 对于不同场景，可以调整以下参数
static float edge_threshold = 0.35f;       // 边缘阈值，适应摄像头视野
static int max_lost_frames = 10;           // 补偿帧数
```

通过这个简化的边缘检测功能，系统能够智能地处理目标接近边缘的场景，当目标个数减少时，根据之前检测到的边缘目标数量决定是否进行补偿，避免不必要的延时显示。 