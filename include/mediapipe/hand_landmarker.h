#ifndef MEDIAPIPE_HAND_LANDMARKER_H_
#define MEDIAPIPE_HAND_LANDMARKER_H_

/**
 * @file hand_landmarker.h
 * @brief MediaPipe 手部检测 + 21 关键点定位（ncnn）
 *
 * 两阶段流水线：palm detection → hand landmark。
 * 参考 FeiGeChuanShu/ncnn-Android-mediapipe_hand，适配 AlgProject 文件加载方式。
 *
 * 模型：
 *   - palm-lite-op / palm-full-op
 *   - hand_lite-op / hand_full-op
 */

#include <memory>
#include <opencv2/opencv.hpp>
#include <vector>

#include "hand_types.h"

class MpHandLandmarker
{
public:
    MpHandLandmarker();
    ~MpHandLandmarker();

    /**
     * 加载 palm + landmark 模型。
     */
    int loadModel(const char *palm_param, const char *palm_bin,
                  const char *landmark_param, const char *landmark_bin,
                  bool useGPU = false, int target_size = 192);

    /**
     * 检测图像中所有手部及 21 关键点。
     */
    int detect(const cv::Mat &bgr, std::vector<MpHandResult> &results,
               float prob_threshold = 0.55f, float nms_threshold = 0.3f,
               int max_hands = 2);

    void setNumThreads(int num_threads);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif
