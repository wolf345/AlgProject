#ifndef PERSONRTMO_MNN_H
#define PERSONRTMO_MNN_H

/**
 * @file person_rtmo_mnn.h
 * @brief RTMO 推理（MNN backbone + CPU 后处理）
 */

#include <memory>
#include <opencv2/core/core.hpp>
#include <string>
#include <vector>

#include "person_rtmo.h"
#include "rtmo_postprocess.h"

struct RtmoMnnDetectTiming
{
    double backbone_ms = 0.0;
    double dcc_ms = 0.0;
};

class PersonRtmoMnn
{
public:
    PersonRtmoMnn();
    ~PersonRtmoMnn();

    /** @param mnn_path MNN 模型，如 models/rtmo/deploy/rtmo-t-backbone.mnn */
    int load(const char *mnn_path, const char *weights_path = nullptr, bool use_gpu = false);

    int detect(const cv::Mat &bgr, std::vector<RtmoObject> &objects,
               float score_threshold = 0.1f, float nms_threshold = 0.65f, int max_per_img = 7,
               RtmoMnnDetectTiming *timing = nullptr);

    int draw(cv::Mat &bgr, const std::vector<RtmoObject> &objects);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    RtmoDccWeights dcc_;
    bool dcc_loaded_;
    std::string weights_path_;
    int input_size_;
    int num_threads_;
};

#endif // PERSONRTMO_MNN_H
