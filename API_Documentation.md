# 人体姿态检测API文档

## 概述

本项目提供了一套完整的人体姿态检测解决方案，支持C++和Java接口。主要功能包括人体检测、姿态估计、角度计算等。

## 核心特性

- **人体检测**：基于RTMDet的人体检测算法
- **姿态估计**：基于RTMPose的17关键点姿态估计
- **角度计算**：计算头部-躯干、头部-脚踝的角度
- **补偿机制**：检测丢失补偿和角度NaN补偿
- **主目标跟踪**：智能选择主目标，避免频繁切换
- **多平台支持**：支持Android、Linux等平台

## 目录结构

```
AlgProject/
├── include/                 # 头文件
│   ├── pose_detect_api.h    # 主要API接口
│   ├── person_detetct_rtm.h # 人体检测
│   ├── person_pose_rtm.h    # 姿态估计
│   └── jitterfilter.h       # 抖动滤波
├── src/                     # 源文件
│   ├── pose_detect_api.cpp  # API实现
│   ├── pose_detect_jni.cpp  # JNI接口
│   └── ...
├── java/                    # Java接口
│   ├── PoseDetectAPI.java   # Java API类
│   ├── PoseResult.java      # 结果数据类
│   └── ...
└── models/                  # 模型文件
```

## C++ API

### PoseDetectAPI 类

主要的姿态检测API类，提供检测和姿态估计功能。

#### 构造函数

```cpp
PoseDetectAPI();
~PoseDetectAPI();
```

#### 初始化方法

```cpp
// 初始化模型
bool init(const char* detectParamPath, const char* detectBinPath, 
          const char* poseParamPath, const char* poseBinPath);

// 设置GPU使用
void set_use_gpu(bool use_gpu);
```

**参数说明：**
- `detectParamPath`: 人体检测模型参数文件路径
- `detectBinPath`: 人体检测模型权重文件路径
- `poseParamPath`: 姿态估计模型参数文件路径
- `poseBinPath`: 姿态估计模型权重文件路径
- `use_gpu`: 是否使用GPU加速

#### 检测方法

```cpp
// 人体检测
int detect(const cv::Mat& bgr, std::vector<Object>& objects, float det_thresh);

// 姿态估计（单个目标）
int detect_pose(const cv::Mat& bgr, const Object& obj, std::vector<keypoint>& points);

// 检测+姿态估计（兼容老接口）
int detect_and_pose(const cv::Mat& bgr, std::vector<Object>& objects, 
                   std::vector<std::vector<keypoint>>& all_points, float det_thresh);
```

**参数说明：**
- `bgr`: 输入图像（BGR格式）
- `objects`: 检测结果输出
- `obj`: 单个检测目标
- `points`: 关键点输出
- `all_points`: 所有目标的关键点输出
- `det_thresh`: 检测阈值

### 数据结构

#### Object 结构体

```cpp
struct Object {
    cv::Rect_<float> rect;  // 检测框
    int label;              // 标签
    float prob;             // 置信度
};
```

#### keypoint 结构体

```cpp
struct keypoint {
    float x;     // x坐标
    float y;     // y坐标
    float score; // 置信度
};
```

## Java API

### PoseDetectAPI 类

Java端的姿态检测API类。

#### 构造函数

```java
public PoseDetectAPI();
public void release();
```

#### 初始化方法

```java
// 初始化模型
public boolean init(String detParam, String detBin, String poseParam, String poseBin);

// 设置GPU使用
public void setUseGPU(boolean useGPU);
```

#### 参数设置方法

```java
// 设置最大检测丢失帧数
public void setMaxLostFrames(int maxLost);

// 设置最大角度丢失帧数
public void setMaxAngleNanFrames(int maxAngleNan);

// 设置人体最大面积占比
public void setMaxPersonAreaRatio(float value);
```

#### 检测方法

```java
// 主目标检测+姿态估计（推荐使用）
public PoseResult[] detectAndPoseNV21MainTarget(byte[] nv21, int width, int height, 
                                               float detThresh, float keypointScoreThresh);
```

**参数说明：**
- `nv21`: NV21格式的图像数据
- `width`: 图像宽度
- `height`: 图像高度
- `detThresh`: 检测阈值
- `keypointScoreThresh`: 关键点置信度阈值

### PoseResult 类

姿态检测结果数据类。

```java
public class PoseResult {
    public float x, y, w, h, prob;           // 检测框信息
    public int[] keypoints;                  // 关键点坐标数组
    public float angleTrunkX, angleTrunkY;   // 头-躯干角度
    public float angleAnkleX, angleAnkleY;   // 头-脚踝角度
    public float trunkCenterX, trunkCenterY; // 躯干重心
    public float ankleCenterX, ankleCenterY; // 脚踝中点
}
```

## 使用示例

### C++ 示例

```cpp
#include "pose_detect_api.h"

int main() {
    // 创建API实例
    PoseDetectAPI api;
    
    // 初始化模型
    api.set_use_gpu(true);
    api.init("../models/person-det-nano.param", "../models/person-det-nano.bin",
             "../models/person-pose-t.param", "../models/person-pose-t.bin");
    
    // 读取图像
    cv::Mat image = cv::imread("test.jpg");
    
    // 检测
    std::vector<Object> objects;
    api.detect(image, objects, 0.25f);
    
    // 对主目标做姿态估计
    if (!objects.empty()) {
        std::vector<keypoint> points;
        api.detect_pose(image, objects[0], points);
        
        // 处理结果
        for (const auto& kp : points) {
            if (kp.score > 0.35f) {
                // 处理有效关键点
            }
        }
    }
    
    return 0;
}
```

### Java 示例

```java
import com.example.posedetect.PoseDetectAPI;
import com.example.posedetect.PoseResult;

public class PoseDetectExample {
    public static void main(String[] args) {
        // 创建API实例
        PoseDetectAPI api = new PoseDetectAPI();
        
        // 设置参数
        api.setUseGPU(true);
        api.setMaxLostFrames(5);
        api.setMaxAngleNanFrames(5);
        api.setMaxPersonAreaRatio(0.8f);
        
        // 初始化模型
        boolean success = api.init("models/person-det-nano.param", "models/person-det-nano.bin",
                                  "models/person-pose-t.param", "models/person-pose-t.bin");
        
        if (success) {
            // 获取NV21图像数据
            byte[] nv21Data = getNV21Data(); // 从相机获取
            int width = 640, height = 480;
            
            // 检测+姿态估计
            PoseResult[] results = api.detectAndPoseNV21MainTarget(nv21Data, width, height, 
                                                                  0.25f, 0.35f);
            
            // 处理结果
            if (results != null && results.length > 0) {
                PoseResult result = results[0];
                
                // 检查角度有效性
                if (!Float.isNaN(result.angleTrunkX)) {
                    System.out.println("躯干X角度: " + result.angleTrunkX);
                }
                if (!Float.isNaN(result.angleAnkleX)) {
                    System.out.println("脚踝X角度: " + result.angleAnkleX);
                }
            }
        }
        
        // 释放资源
        api.release();
    }
}
```

## 关键点定义

姿态估计输出17个关键点，索引定义如下：

```
0: 鼻子
1: 左眼
2: 右眼
3: 左耳
4: 右耳
5: 左肩
6: 右肩
7: 左肘
8: 右肘
9: 左手腕
10: 右手腕
11: 左髋
12: 右髋
13: 左膝
14: 右膝
15: 左脚踝
16: 右脚踝
```

## 角度计算说明

### 角度定义

- **angleTrunkX**: 头部重心到躯干重心的向量与地面（X轴）的夹角
- **angleTrunkY**: 头部重心到躯干重心的向量与竖直方向（Y轴）的夹角
- **angleAnkleX**: 头部重心到脚踝中点的向量与地面（X轴）的夹角
- **angleAnkleY**: 头部重心到脚踝中点的向量与竖直方向（Y轴）的夹角

### 角度有效性判断

```java
// Java中判断角度是否有效
if (!Float.isNaN(result.angleTrunkX)) {
    // 角度有效，可以使用
}
```

```cpp
// C++中判断角度是否有效
if (std::isfinite(angleTrunkX)) {
    // 角度有效，可以使用
}
```

## 补偿机制

### 检测补偿

当检测结果数量发生变化时，如果丢失帧数未超过设定阈值，会使用上一帧的检测结果进行补偿。

### 角度补偿

当角度计算结果为NaN时，如果NaN帧数未超过设定阈值，会使用上一帧的角度值进行补偿。

### 参数设置

```java
// 设置补偿参数
api.setMaxLostFrames(5);        // 最大检测丢失帧数
api.setMaxAngleNanFrames(5);    // 最大角度NaN帧数
api.setMaxPersonAreaRatio(0.8f); // 人体最大面积占比
```

## 性能优化建议

1. **GPU加速**：在支持的设备上启用GPU加速
2. **参数调优**：根据实际场景调整检测阈值和关键点置信度阈值
3. **图像预处理**：确保输入图像质量良好
4. **资源管理**：及时释放API实例

## 错误处理

### 常见错误

1. **模型加载失败**：检查模型文件路径和格式
2. **检测结果为空**：调整检测阈值或检查图像质量
3. **角度计算失败**：检查关键点置信度阈值设置

### 调试建议

1. 启用详细日志输出
2. 检查输入图像格式和尺寸
3. 验证模型文件完整性
4. 监控内存使用情况

## 版本信息

- **当前版本**: 1.0.0
- **支持平台**: Android, Linux
- **依赖库**: OpenCV, NCNN
- **模型格式**: RTMDet, RTMPose

## 更新日志

### v1.0.0
- 初始版本发布
- 支持人体检测和姿态估计
- 实现角度计算功能
- 添加补偿机制
- 提供C++和Java接口 