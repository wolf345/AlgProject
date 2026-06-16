#ifndef HAND_DETECTOR_API_H_
#define HAND_DETECTOR_API_H_

/**
 * @file hand_detector_api.h
 * @brief 手部检测对外 API（封装 handDetect）
 *
 * 提供 Init / Detect 等高层接口，隐藏底层 ncnn 细节。
 * 对应动态库 hand_detector_api.so（Android）。
 */

#include <vector>
#include <memory>
#include <opencv2/opencv.hpp>
#include "hand_detect.h"

/** 手部检测组合 API */
class HandDetectorAPI {
public:
    HandDetectorAPI();
    ~HandDetectorAPI();

    /**
     * 初始化并加载模型。
     * @return true 成功
     */
    bool Init(const char* paramPath, const char* binPath);

    /**
     * 检测图像中的手部。
     * @param img BGR 输入图
     * @param results 输出检测框列表
     * @param thresh 置信度阈值
     */
    bool Detect(const cv::Mat& img, std::vector<TargetBox>& results, float thresh = 0.3);

    /** 设置推理线程数 */
    void SetNumThreads(int num_threads);
    /** 设置 CPU 能耗模式：1=小核，2=大核 */
    void SetPowerSave(int powersave);
    /** 设置是否使用 GPU */
    void SetUseGPU(bool use_gpu);

private:
    std::unique_ptr<handDetect> detector_;
};

#endif
