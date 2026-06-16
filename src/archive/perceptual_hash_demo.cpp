#include "perceptual_hash.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <filesystem>

void printHashInfo(const std::string& hash, const std::string& name) {
    std::cout << name << " (" << hash.length() << " bits): " << hash << std::endl;
    
    // 分析哈希值
    auto stats = HashUtils::analyzeHash(hash);
    std::cout << "  统计: 1s=" << stats.ones << ", 0s=" << stats.zeros 
              << ", 平衡性=" << std::fixed << std::setprecision(3) << stats.balance
              << ", 熵=" << stats.entropy << std::endl;
    
    // 转换为十六进制
    std::string hexHash = HashUtils::hashToHex(hash);
    std::cout << "  十六进制: " << hexHash << std::endl;
}

void demoBasicHashing() {
    std::cout << "\n=== 基础哈希算法演示 ===" << std::endl;
    
    // 加载测试图像
    cv::Mat image = cv::imread("demo_dataset/test_image.jpg");
    if (image.empty()) {
        std::cout << "无法加载测试图像，使用随机图像" << std::endl;
        image = cv::Mat(256, 256, CV_8UC3);
        cv::randu(image, cv::Scalar(0, 0, 0), cv::Scalar(255, 255, 255));
    }
    
    std::cout << "图像尺寸: " << image.cols << "x" << image.rows << std::endl;
    
    // 计算各种哈希值
    auto start = std::chrono::high_resolution_clock::now();
    
    std::string aHash = calculateAverageHash(image, 8);
    std::string dHash = calculateDifferenceHash(image, 8);
    std::string pHash = calculatePerceptualHash(image, 8);
    std::string wHash = calculateWaveletHash(image, 8);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    std::cout << "哈希计算耗时: " << duration.count() << " 微秒" << std::endl;
    
    // 打印哈希信息
    printHashInfo(aHash, "Average Hash");
    printHashInfo(dHash, "Difference Hash");
    printHashInfo(pHash, "Perceptual Hash");
    printHashInfo(wHash, "Wavelet Hash");
    
    // 计算图像指纹
    ImageFingerprint fingerprint = calculateImageFingerprint(image, 8);
    std::cout << "\n图像指纹计算完成" << std::endl;
}

void demoSimilarityComparison() {
    std::cout << "\n=== 相似性比较演示 ===" << std::endl;
    
    // 创建测试图像（模拟相似图像）
    cv::Mat original = cv::Mat(256, 256, CV_8UC3);
    cv::rectangle(original, cv::Point(50, 50), cv::Point(200, 200), cv::Scalar(0, 255, 0), -1);
    
    // 创建稍微不同的图像
    cv::Mat modified = original.clone();
    cv::rectangle(modified, cv::Point(55, 55), cv::Point(195, 195), cv::Scalar(0, 0, 255), -1);
    
    // 创建完全不同的图像
    cv::Mat different = cv::Mat(256, 256, CV_8UC3);
    cv::circle(different, cv::Point(128, 128), 80, cv::Scalar(255, 0, 0), -1);
    
    std::vector<cv::Mat> images = {original, modified, different};
    std::vector<std::string> names = {"原始图像", "修改图像", "不同图像"};
    
    // 计算所有图像的pHash
    std::vector<std::string> hashes;
    for (const auto& img : images) {
        hashes.push_back(calculatePerceptualHash(img, 8));
    }
    
    // 比较相似性
    std::cout << "使用Perceptual Hash (pHash) 进行相似性比较:" << std::endl;
    for (size_t i = 0; i < images.size(); ++i) {
        for (size_t j = i + 1; j < images.size(); ++j) {
            double similarity = calculateSimilarity(hashes[i], hashes[j]);
            int distance = calculateHammingDistance(hashes[i], hashes[j]);
            
            std::cout << names[i] << " vs " << names[j] 
                      << ": 相似度=" << std::fixed << std::setprecision(3) << similarity
                      << ", 汉明距离=" << distance << std::endl;
        }
    }
}

void demoBatchProcessing() {
    std::cout << "\n=== 批量处理演示 ===" << std::endl;
    
    // 创建多个测试图像
    std::vector<cv::Mat> images;
    std::vector<std::string> labels;
    
    for (int i = 0; i < 5; ++i) {
        cv::Mat img(128, 128, CV_8UC3);
        cv::randu(img, cv::Scalar(0, 0, 0), cv::Scalar(255, 255, 255));
        
        // 添加一些几何形状
        if (i % 2 == 0) {
            cv::circle(img, cv::Point(64, 64), 30, cv::Scalar(255, 0, 0), -1);
        } else {
            cv::rectangle(img, cv::Point(40, 40), cv::Point(88, 88), cv::Scalar(0, 255, 0), -1);
        }
        
        images.push_back(img);
        labels.push_back("图像" + std::to_string(i + 1));
    }
    
    // 批量计算哈希值
    std::vector<std::string> aHashes = calculateBatchHashes(images, HashType::AHASH, 8);
    std::vector<std::string> pHashes = calculateBatchHashes(images, HashType::PHASH, 8);
    
    std::cout << "批量计算完成，共处理 " << images.size() << " 张图像" << std::endl;
    
    // 显示部分哈希值
    for (size_t i = 0; i < std::min(images.size(), size_t(3)); ++i) {
        std::cout << labels[i] << ":" << std::endl;
        std::cout << "  aHash: " << aHashes[i].substr(0, 16) << "..." << std::endl;
        std::cout << "  pHash: " << pHashes[i].substr(0, 16) << "..." << std::endl;
    }
}

void demoImageDeduplication() {
    std::cout << "\n=== 图像去重演示 ===" << std::endl;
    
    // 创建包含重复的图像集合
    std::vector<cv::Mat> images;
    
    // 原始图像
    cv::Mat original = cv::Mat(128, 128, CV_8UC3);
    cv::circle(original, cv::Point(64, 64), 40, cv::Scalar(255, 0, 0), -1);
    images.push_back(original);
    
    // 轻微修改的图像（应该被认为是重复的）
    cv::Mat modified1 = original.clone();
    cv::circle(modified1, cv::Point(65, 65), 40, cv::Scalar(255, 0, 0), -1);
    images.push_back(modified1);
    
    // 另一个轻微修改的图像
    cv::Mat modified2 = original.clone();
    cv::circle(modified2, cv::Point(63, 63), 40, cv::Scalar(255, 0, 0), -1);
    images.push_back(modified2);
    
    // 完全不同的图像
    cv::Mat different = cv::Mat(128, 128, CV_8UC3);
    cv::rectangle(different, cv::Point(30, 30), cv::Point(98, 98), cv::Scalar(0, 255, 0), -1);
    images.push_back(different);
    
    // 计算所有图像的哈希值
    std::vector<std::string> hashes;
    for (const auto& img : images) {
        hashes.push_back(calculatePerceptualHash(img, 8));
    }
    
    std::cout << "原始图像数量: " << images.size() << std::endl;
    
    // 去重
    std::vector<int> uniqueIndices = removeDuplicateImages(hashes, 0.9);
    
    std::cout << "去重后图像数量: " << uniqueIndices.size() << std::endl;
    std::cout << "保留的图像索引: ";
    for (int idx : uniqueIndices) {
        std::cout << idx << " ";
    }
    std::cout << std::endl;
}

void demoHashVisualization() {
    std::cout << "\n=== 哈希可视化演示 ===" << std::endl;
    
    // 创建测试图像
    cv::Mat image = cv::Mat(128, 128, CV_8UC3);
    cv::circle(image, cv::Point(64, 64), 50, cv::Scalar(255, 0, 0), -1);
    
    // 计算哈希值
    std::string hash = calculatePerceptualHash(image, 8);
    
    // 可视化哈希值
    cv::Mat hashVis = HashUtils::visualizeHash(hash, 128);
    cv::Mat hashColor = HashUtils::visualizeHashColor(hash, 128);
    
    // 保存可视化结果
    cv::imwrite("hash_visualization_gray.jpg", hashVis);
    cv::imwrite("hash_visualization_color.jpg", hashColor);
    
    std::cout << "哈希值: " << hash << std::endl;
    std::cout << "可视化结果已保存为 hash_visualization_gray.jpg 和 hash_visualization_color.jpg" << std::endl;
}

void demoPerformanceBenchmark() {
    std::cout << "\n=== 性能基准测试 ===" << std::endl;
    
    // 创建测试图像
    cv::Mat image = cv::Mat(512, 512, CV_8UC3);
    cv::randu(image, cv::Scalar(0, 0, 0), cv::Scalar(255, 255, 255));
    
    const int iterations = 100;
    
    // 测试各种哈希算法的性能
    std::vector<std::pair<HashType, std::string>> algorithms = {
        {HashType::AHASH, "Average Hash"},
        {HashType::DHASH, "Difference Hash"},
        {HashType::PHASH, "Perceptual Hash"},
        {HashType::WHASH, "Wavelet Hash"}
    };
    
    for (const auto& [type, name] : algorithms) {
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int i = 0; i < iterations; ++i) {
            switch (type) {
                case HashType::AHASH:
                    calculateAverageHash(image, 8);
                    break;
                case HashType::DHASH:
                    calculateDifferenceHash(image, 8);
                    break;
                case HashType::PHASH:
                    calculatePerceptualHash(image, 8);
                    break;
                case HashType::WHASH:
                    calculateWaveletHash(image, 8);
                    break;
            }
        }
        
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        
        double avgTime = static_cast<double>(duration.count()) / iterations;
        std::cout << name << ": 平均耗时 " << std::fixed << std::setprecision(2) 
                  << avgTime << " 微秒" << std::endl;
    }
}

int main() {
    std::cout << "感知哈希算法演示程序" << std::endl;
    std::cout << "====================" << std::endl;
    
    try {
        // 基础哈希演示
        demoBasicHashing();
        
        // 相似性比较演示
        demoSimilarityComparison();
        
        // 批量处理演示
        demoBatchProcessing();
        
        // 图像去重演示
        demoImageDeduplication();
        
        // 哈希可视化演示
        demoHashVisualization();
        
        // 性能基准测试
        demoPerformanceBenchmark();
        
        std::cout << "\n所有演示完成！" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "错误: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
} 