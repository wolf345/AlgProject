#ifndef HAND_DETECTOR_API_H_
#define HAND_DETECTOR_API_H_

#include <vector>
#include <memory>
#include <opencv2/opencv.hpp>
#include "hand_detect.h"

class HandDetectorAPI {
public:
    HandDetectorAPI();
    ~HandDetectorAPI();

    // 初始化模型
    bool Init(const char* paramPath, const char* binPath);

    // 检测接口
    bool Detect(const cv::Mat& img, std::vector<TargetBox>& results, float thresh = 0.3);

    // 设置线程数
    void SetNumThreads(int num_threads);
    // 设置能耗模式（1=小核，2=大核）
    void SetPowerSave(int powersave);
    // 设置是否使用GPU
    void SetUseGPU(bool use_gpu);

private:
    std::unique_ptr<handDetect> detector_;
};

#endif 