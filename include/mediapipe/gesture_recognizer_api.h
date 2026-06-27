#ifndef MEDIAPIPE_GESTURE_RECOGNIZER_API_H_
#define MEDIAPIPE_GESTURE_RECOGNIZER_API_H_

/**
 * @file gesture_recognizer_api.h
 * @brief MediaPipe 手势识别对外 API
 *
 * 封装 HandLandmarker + GestureClassifier，提供 Init / Recognize 高层接口。
 * 对应动态库 gesture_recognizer_api.so。
 */

#include <memory>
#include <opencv2/core/core.hpp>
#include <vector>

#include "hand_types.h"

class GestureRecognizerAPI
{
public:
    GestureRecognizerAPI();
    ~GestureRecognizerAPI();

    /**
     * 初始化模型。
     * @param palm_param palm 检测 .param
     * @param palm_bin palm 检测 .bin
     * @param landmark_param hand landmark .param
     * @param landmark_bin hand landmark .bin
     */
    bool Init(const char *palm_param, const char *palm_bin,
              const char *landmark_param, const char *landmark_bin,
              bool use_gpu = false);

    /**
     * 识别图像中的手势。
     * @param bgr BGR 输入图
     * @param results 每只手一条结果（关键点 + 手势）
     * @param prob_threshold palm 检测阈值
     * @param gesture_threshold 手势分类阈值
     * @param max_hands 最多检测手数
     */
    bool Recognize(const cv::Mat &bgr, std::vector<MpGestureResult> &results,
                   float prob_threshold = 0.55f, float gesture_threshold = 0.5f,
                   int max_hands = 2);

    void SetNumThreads(int num_threads);
    void SetUseGPU(bool use_gpu);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif
