#ifndef RTMO_MNN_API_H
#define RTMO_MNN_API_H

/**
 * @file rtmo_mnn_api.h
 * @brief RTMO MNN 对外 API（Android JNI / 内部封装）
 */

#include <memory>
#include <opencv2/core/core.hpp>
#include <vector>

#include "rtmo_postprocess.h"

class RtmoMnnAPI
{
public:
    RtmoMnnAPI();
    ~RtmoMnnAPI();

    void set_use_gpu(bool use_gpu);
    void set_num_threads(int num_threads);

    /** @return 0 成功 */
    int load(const char *mnn_path, const char *weights_path = nullptr);

    int detect(const cv::Mat &bgr, std::vector<RtmoObject> &objects,
               float score_threshold = 0.3f, float nms_threshold = 0.65f, int max_per_img = 7);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // RTMO_MNN_API_H
