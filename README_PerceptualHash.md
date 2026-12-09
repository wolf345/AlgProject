# 感知哈希算法 (Perceptual Hashing)

当前工程没有编进 `perceptual_hash.h`。`src/archive/perceptual_hash_demo.cpp` 还在引用它，默认不参与 CMake。正在维护的场景比较是帧差和鲁棒相似度，见 [docs/scene/README.md](docs/scene/README.md)。

下面保留当时的算法说明，方便对照，不能按这里的头文件直接编译。

本项目实现了四种主要的感知哈希算法，用于图像相似性比较、去重和搜索。

## 算法概述

### 1. **Average Hash (aHash)**
- **原理**: 计算图像的平均像素值，将每个像素与平均值比较
- **特点**: 计算速度快，但对光照变化敏感
- **适用场景**: 快速去重，对精度要求不高的场景

### 2. **Difference Hash (dHash)**
- **原理**: 比较相邻像素的差值
- **特点**: 对缩放和压缩有较好的鲁棒性
- **适用场景**: 图像压缩后的相似性检测

### 3. **Perceptual Hash (pHash)**
- **原理**: 使用DCT（离散余弦变换）提取低频特征
- **特点**: 对缩放、压缩、轻微旋转都有很好的鲁棒性
- **适用场景**: 高精度的图像相似性检测（推荐）

### 4. **Wavelet Hash (wHash)**
- **原理**: 使用小波变换的多尺度分析
- **特点**: 对噪声和压缩有很好的鲁棒性
- **适用场景**: 需要抗噪声的图像分析

## 核心功能

### 基础哈希计算
```cpp
#include "perceptual_hash.h"

cv::Mat image = cv::imread("image.jpg");

// 计算各种哈希值
std::string aHash = calculateAverageHash(image, 8);      // 8x8 = 64位
std::string dHash = calculateDifferenceHash(image, 8);   // 8x8 = 64位
std::string pHash = calculatePerceptualHash(image, 8);   // 8x8 = 64位
std::string wHash = calculateWaveletHash(image, 8);      // 8x8 = 64位
```

### 图像指纹（组合哈希）
```cpp
// 计算完整的图像指纹
ImageFingerprint fingerprint = calculateImageFingerprint(image, 8);

// 访问各种哈希值
std::string aHash = fingerprint.aHash;
std::string dHash = fingerprint.dHash;
std::string pHash = fingerprint.pHash;
std::string wHash = fingerprint.wHash;
```

### 相似性比较
```cpp
// 计算两个哈希值的相似度
double similarity = calculateSimilarity(hash1, hash2);

// 计算汉明距离
int distance = calculateHammingDistance(hash1, hash2);

// 计算指纹相似度（加权）
std::vector<double> weights = {0.1, 0.2, 0.5, 0.2}; // aHash, dHash, pHash, wHash
double fingerprintSimilarity = calculateFingerprintSimilarity(fp1, fp2, weights);
```

### 批量处理
```cpp
std::vector<cv::Mat> images = loadImages();
std::vector<std::string> hashes = calculateBatchHashes(images, HashType::PHASH, 8);
```

### 图像搜索
```cpp
// 查找相似图像
std::vector<std::pair<int, double>> similarImages = 
    findSimilarImages(targetHash, imageHashes, 0.8); // 相似度阈值0.8

for (const auto& [index, similarity] : similarImages) {
    std::cout << "图像 " << index << " 相似度: " << similarity << std::endl;
}
```

### 图像去重
```cpp
// 去除重复图像
std::vector<int> uniqueIndices = removeDuplicateImages(imageHashes, 0.95);
std::cout << "去重后保留 " << uniqueIndices.size() << " 张图像" << std::endl;
```

## 工具函数

### 哈希分析
```cpp
// 分析哈希值统计信息
auto stats = HashUtils::analyzeHash(hash);
std::cout << "1的个数: " << stats.ones << std::endl;
std::cout << "0的个数: " << stats.zeros << std::endl;
std::cout << "平衡性: " << stats.balance << std::endl;
std::cout << "信息熵: " << stats.entropy << std::endl;
```

### 格式转换
```cpp
// 二进制哈希转十六进制
std::string hexHash = HashUtils::hashToHex(binaryHash);

// 十六进制转二进制哈希
std::string binaryHash = HashUtils::hexToHash(hexString);
```

### 可视化
```cpp
// 可视化哈希值
cv::Mat hashVis = HashUtils::visualizeHash(hash, 128);
cv::Mat hashColor = HashUtils::visualizeHashColor(hash, 128);

// 比较两个哈希值
cv::Mat comparison = HashUtils::visualizeHashComparison(hash1, hash2, 128);

// 保存结果
cv::imwrite("hash_visualization.jpg", hashVis);
```

## 性能特点

### 计算复杂度
- **aHash**: O(n²) - 最快
- **dHash**: O(n²) - 快
- **pHash**: O(n² log n) - 中等（DCT计算）
- **wHash**: O(n²) - 中等（高斯模糊）

### 鲁棒性排序
1. **pHash** - 最高（推荐用于生产环境）
2. **wHash** - 高
3. **dHash** - 中等
4. **aHash** - 最低

### 典型性能（512x512图像，100次迭代）
- **aHash**: ~50 微秒
- **dHash**: ~60 微秒
- **pHash**: ~200 微秒
- **wHash**: ~150 微秒

## 使用建议

### 选择算法
- **高精度需求**: 使用 pHash
- **速度优先**: 使用 aHash
- **平衡考虑**: 使用 dHash
- **抗噪声**: 使用 wHash

### 哈希大小
- **8x8 (64位)**: 平衡精度和速度，推荐
- **16x16 (256位)**: 更高精度，但计算更慢
- **4x4 (16位)**: 最快，但精度较低

### 相似度阈值
- **0.95+**: 几乎相同的图像
- **0.8-0.95**: 高度相似的图像
- **0.6-0.8**: 中等相似的图像
- **<0.6**: 不同的图像

## 编译和运行

### 依赖
- OpenCV 4.x
- C++14 或更高版本

### 编译
```bash
# 添加到CMakeLists.txt
add_executable(perceptual_hash_demo src/perceptual_hash_demo.cpp src/perceptual_hash.cpp src/hash_utils.cpp)
target_link_libraries(perceptual_hash_demo ${OpenCV_LIBRARIES})

# 编译
mkdir build && cd build
cmake ..
make
```

### 运行演示
```bash
./perceptual_hash_demo
```

## 应用场景

### 1. **图像去重**
- 照片库管理
- 社交媒体内容审核
- 电商产品图片去重

### 2. **相似图像搜索**
- 以图搜图
- 版权侵权检测
- 内容推荐系统

### 3. **图像质量评估**
- 重复内容检测
- 图像完整性验证
- 数据清洗

### 4. **实时监控**
- 视频帧去重
- 异常检测
- 内容变化监控

## 注意事项

1. **光照影响**: aHash对光照变化敏感，建议在光照稳定的环境下使用
2. **旋转敏感**: 所有算法对大幅旋转都敏感，如需处理旋转，建议预处理
3. **哈希长度**: 哈希长度越长，精度越高，但计算和存储成本也越高
4. **阈值选择**: 相似度阈值需要根据具体应用场景调整

## 扩展功能

### 自定义权重
```cpp
// 自定义指纹相似度权重
std::vector<double> customWeights = {0.3, 0.1, 0.4, 0.2}; // 更重视aHash和pHash
double similarity = calculateFingerprintSimilarity(fp1, fp2, customWeights);
```

### 批量优化
```cpp
// 并行处理大量图像
#pragma omp parallel for
for (size_t i = 0; i < images.size(); ++i) {
    hashes[i] = calculatePerceptualHash(images[i], 8);
}
```

### 数据库集成
```cpp
// 将哈希值存储到数据库进行快速检索
// 使用B-tree或LSH索引优化搜索性能
```

## 许可证

本项目采用 MIT 许可证，详见 LICENSE 文件。 