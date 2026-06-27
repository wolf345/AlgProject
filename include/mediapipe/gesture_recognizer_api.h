#ifndef MEDIAPIPE_GESTURE_RECOGNIZER_API_H_
#define MEDIAPIPE_GESTURE_RECOGNIZER_API_H_

/**
 * @file gesture_recognizer_api.h
 * @brief MediaPipe 官方 Gesture Recognizer 对外 API
 *
 * 封装官方 Tasks C API（libgesture_recognizer.so + gesture_recognizer.task）。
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
     * 初始化官方 Gesture Recognizer。
     * @param task_model_path gesture_recognizer.task 绝对或相对路径
     * @param num_hands 最多检测手数
     * @param gesture_threshold 手势分类 score 阈值
     */
    bool Init(const char *task_model_path, int num_hands = 2, float gesture_threshold = 0.5f);

    /**
     * 识别图像中的手势。
     * @param bgr BGR 输入图
     * @param results 每只手一条结果（关键点 + 手势）
     * @param prob_threshold 手掌检测置信度（映射 min_hand_detection_confidence）
     * @param gesture_threshold 手势分类阈值（覆盖 Init 默认值）
     * @param max_hands 最多检测手数（覆盖 Init 默认值）
     */
    bool Recognize(const cv::Mat &bgr, std::vector<MpGestureResult> &results,
                   float prob_threshold = 0.5f, float gesture_threshold = 0.5f,
                   int max_hands = 2);

    /** 官方后端暂不支持运行时改线程数，调用为 no-op */
    void SetNumThreads(int num_threads);

    /** 官方 C API 当前为 CPU 推理，调用为 no-op */
    void SetUseGPU(bool use_gpu);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif
