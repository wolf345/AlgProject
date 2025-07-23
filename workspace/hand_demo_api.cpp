#include "hand_detector_api.h"
#include <opencv2/opencv.hpp>
#include <iostream>
//#include <chrono>

int main() {
    HandDetectorAPI detector;
    detector.SetPowerSave(2);
    detector.SetNumThreads(1);
    
    if (!detector.Init("../models/hand_detect_opt_0630.param", "../models/hand_detect_opt_0630.bin")) {
        std::cerr << "模型加载失败！" << std::endl;
        return -1;
    }

    cv::Mat img = cv::imread("../workspace/datasets/0a00b8b7-ea31-4288-a70c-d1e852be3167.jpg");
    if (img.empty()) {
        std::cerr << "图片读取失败！" << std::endl;
        return -1;
    }

    std::vector<TargetBox> results;
    
    double total_elapsed = 0.0;
    int count = 1000;
    int run_times = count;
    while(count --)
    {
        results.clear();
        auto start = std::chrono::high_resolution_clock::now();
        if (!detector.Detect(img, results, 0.3)) {
            std::cerr << "检测失败！" << std::endl;
            return -1;
        }
        // 结束计时
        auto end = std::chrono::high_resolution_clock::now();

        // 计算耗时（毫秒）
        std::chrono::duration<double, std::milli> elapsed = end - start;
        total_elapsed += elapsed.count();

        // 打印耗时
        std::cout << "Detection cost " << elapsed.count() << " ms." << std::endl;

    }
    std::cout << "1000次检测平均耗时: " << (total_elapsed / run_times) << " ms." << std::endl;
   

    for (const auto& box : results) {
        cv::rectangle(img, cv::Point(box.x1, box.y1), cv::Point(box.x2, box.y2), cv::Scalar(0,255,0), 2);
        std::cout << "检测到手，分数: " << box.score << " 坐标: [" << box.x1 << "," << box.y1 << "," << box.x2 << "," << box.y2 << "]" << std::endl;
    }

    cv::imwrite("result.jpg", img);
    std::cout << "检测结果已保存到 result.jpg" << std::endl;
    return 0;
}