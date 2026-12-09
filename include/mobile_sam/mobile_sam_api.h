#ifndef MOBILE_SAM_API_H
#define MOBILE_SAM_API_H

/**
 * @file mobile_sam_api.h
 * @brief MobileSAM 对外 API
 */

#include <memory>
#include <opencv2/core/core.hpp>
#include <vector>

#include "mobile_sam_types.h"

class MobileSamAPI
{
public:
    MobileSamAPI();
    ~MobileSamAPI();

    void set_use_gpu(bool use_gpu);

    int load(const char *encoder_mnn = nullptr, const char *decoder_mnn = nullptr,
             const char *prompt_weights = nullptr);

    int set_image(const cv::Mat &bgr);

    int predict(const std::vector<MobileSamPoint> &points, MobileSamResult &result);

    int draw(cv::Mat &bgr, const MobileSamResult &result);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // MOBILE_SAM_API_H
