# 角度计算ASCII图示

## 1. 相对角度计算图示

### 头部-躯干角度 (angleTrunkX, angleTrunkY)

```
图像坐标系 (OpenCV标准)
    (0,0) ────────────────→ (640,0) X轴
    ↓
    |
    |    头部重心 (320,150)
    |         ↓
    |         | angleTrunkX = atan2(dy, dx)
    |         | dy = 150 - 250 = -100
    |         | dx = 320 - 320 = 0
    |         | angleTrunkX = atan2(-100, 0) = -90°
    |         |
    |    躯干重心 (320,250)
    |         ↓
    |         | angleTrunkY = atan2(dx, dy)
    |         | dx = 320 - 320 = 0
    |         | dy = 150 - 250 = -100
    |         | angleTrunkY = atan2(0, -100) = 180°
    |         |
    |    脚踝中点 (320,450)
    |
    ↓ Y轴
    (0,480)
```

### 头部-脚踝角度 (angleAnkleX, angleAnkleY)

```
图像坐标系 (OpenCV标准)
    (0,0) ────────────────→ (640,0) X轴
    ↓
    |
    |    头部重心 (320,150)
    |         ↓
    |         | angleAnkleX = atan2(dy, dx)
    |         | dy = 150 - 450 = -300
    |         | dx = 320 - 320 = 0
    |         | angleAnkleX = atan2(-300, 0) = -90°
    |         |
    |    脚踝中点 (320,450)
    |    = (left_ankle + right_ankle) / 2
    |
    ↓ Y轴
    (0,480)
```

## 2. 固定点角度计算图示

### 固定点-躯干角度 (angleTrunkX, angleTrunkY)

```
图像坐标系 (OpenCV标准)
    (0,0) ────────────────→ (640,0) X轴
    ↓
    |
    |    固定点 (320,240) ← 屏幕中心
    |         ↓
    |         | angleTrunkX = atan2(dy, dx)
    |         | dy = 250 - 240 = 10
    |         | dx = 320 - 320 = 0
    |         | angleTrunkX = atan2(10, 0) = 90°
    |         |
    |    躯干重心 (320,250)
    |
    ↓ Y轴
    (0,480)
```

### 固定点-头部角度 (angleHeadX, angleHeadY)

```
图像坐标系 (OpenCV标准)
    (0,0) ────────────────→ (640,0) X轴
    ↓
    |
    |    固定点 (320,240) ← 屏幕中心
    |         ↓
    |         | angleHeadX = atan2(dy, dx)
    |         | dy = 150 - 240 = -90
    |         | dx = 320 - 320 = 0
    |         | angleHeadX = atan2(-90, 0) = -90°
    |         |
    |    头部重心 (320,150)
    |
    ↓ Y轴
    (0,480)
```

## 3. 关键点分布图示

### 17个关键点位置

```
头部区域 (索引 0-4):
    左耳(3) ← 左眼(1) ← 鼻子(0) → 右眼(2) → 右耳(4)

躯干区域 (索引 5-12):
    左肩(5) ← 右肩(6)
    左髋(11) ← 右髋(12)

四肢区域 (索引 7-10, 13-16):
    左肘(7) ← 左手腕(9)
    右肘(8) → 右手腕(10)
    左膝(13) ← 左脚踝(15)
    右膝(14) → 右脚踝(16)
```

### 重心计算区域

```
头部重心计算区域:
    [0, 1, 2, 3, 4] = [鼻子, 左眼, 右眼, 左耳, 右耳]

躯干重心计算区域:
    [5, 6, 11, 12] = [左肩, 右肩, 左髋, 右髋]

脚踝中点计算:
    (左脚踝 + 右脚踝) / 2 = (points[15] + points[16]) / 2
```

## 4. 角度计算流程

### 相对角度计算流程

```
1. 检测人体目标
   ↓
2. 选择主目标（最中心且最大）
   ↓
3. 姿态估计获取17个关键点
   ↓
4. 计算头部重心（关键点0-4）
   ↓
5. 计算躯干重心（关键点5,6,11,12）
   ↓
6. 计算脚踝中点（关键点15,16）
   ↓
7. 计算角度：
   - angleTrunkX = atan2(head_y - trunk_y, head_x - trunk_x)
   - angleTrunkY = atan2(head_x - trunk_x, head_y - trunk_y)
   - angleAnkleX = atan2(head_y - ankle_y, head_x - ankle_x)
   - angleAnkleY = atan2(head_x - ankle_x, head_y - ankle_y)
```

### 固定点角度计算流程

```
1. 检测人体目标
   ↓
2. 选择主目标（最中心且最大）
   ↓
3. 姿态估计获取17个关键点
   ↓
4. 计算头部重心（关键点0-4）
   ↓
5. 计算躯干重心（关键点5,6,11,12）
   ↓
6. 计算角度：
   - angleTrunkX = atan2(trunk_y - fixedPointY, trunk_x - fixedPointX)
   - angleTrunkY = atan2(trunk_x - fixedPointX, trunk_y - fixedPointY)
   - angleHeadX = atan2(head_y - fixedPointY, head_x - fixedPointX)
   - angleHeadY = atan2(head_x - fixedPointX, head_y - fixedPointY)
```

## 5. 角度范围说明

### atan2函数角度范围

```
角度分布图:
        90° (0, +)
         |
180° ----+---- 0° (+)
         |
       -90° (0, -)

实际含义:
- 0°: 向量指向正右方
- 90°: 向量指向正下方
- 180°: 向量指向正左方
- -90°: 向量指向正上方
```

## 6. 实际应用示例

### 场景1：人体姿态分析

```
站立姿态:
    头部重心 (320, 150)
         ↑
         | angleTrunkX = -90° (头部在躯干上方)
         |
    躯干重心 (320, 250)
         ↑
         | angleAnkleX = -90° (头部在脚踝上方)
         |
    脚踝中点 (320, 450)
```

### 场景2：固定点导航

```
以屏幕中心为固定点:
    固定点 (320, 240)
         ↑
         | angleTrunkX = 90° (躯干在固定点下方)
         |
    躯干重心 (320, 250)
         ↑
         | angleHeadX = -90° (头部在固定点上方)
         |
    头部重心 (320, 150)
```

## 7. 角度补偿机制

### NaN角度处理

```
当前帧角度为NaN:
    ↓
检查上一帧是否有有效角度
    ↓
如果有且NaN计数 < 阈值:
    ↓
使用上一帧角度进行补偿
    ↓
NaN计数 + 1

当前帧角度有效:
    ↓
保存当前角度为上一帧角度
    ↓
重置NaN计数为0
```

### 重心跳变检测

```
检测重心跳变:
    ↓
计算当前重心与上一帧重心的距离
    ↓
如果距离 > 阈值:
    ↓
使用上一帧的有效结果
    ↓
连续跳变计数 + 1

如果没有跳变:
    ↓
使用当前帧结果
    ↓
重置连续跳变计数为0
```

## 8. 代码示例

### 角度计算核心代码

```cpp
// 躯干角度计算（固定点）
if (trunk_valid) {
    float dx_trunk = trunk_gravity.x - fixedPointX;
    float dy_trunk = trunk_gravity.y - fixedPointY;
    angleTrunkX = atan2(dy_trunk, dx_trunk) * 180.0f / CV_PI;
    angleTrunkY = atan2(dx_trunk, dy_trunk) * 180.0f / CV_PI;
}

// 头部角度计算（固定点）
if (valid_head >= 2 && std::isfinite(head_gravity.x)) {
    float dx_head = head_gravity.x - fixedPointX;
    float dy_head = head_gravity.y - fixedPointY;
    angleHeadX = atan2(dy_head, dx_head) * 180.0f / CV_PI;
    angleHeadY = atan2(dx_head, dy_head) * 180.0f / CV_PI;
}
```

### Java端使用示例

```java
// 检查角度有效性
if (!Float.isNaN(result.angleTrunkX)) {
    System.out.println("躯干X角度: " + result.angleTrunkX);
}
if (!Float.isNaN(result.angleHeadX)) {
    System.out.println("头部X角度: " + result.angleHeadX);
}

// 检查重心坐标
if (!Float.isNaN(result.trunkCenterX)) {
    System.out.println("躯干重心: (" + result.trunkCenterX + ", " + result.trunkCenterY + ")");
}
if (!Float.isNaN(result.headCenterX)) {
    System.out.println("头部重心: (" + result.headCenterX + ", " + result.headCenterY + ")");
}
``` 