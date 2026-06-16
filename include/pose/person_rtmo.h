#ifndef PERSONRTMO_H
#define PERSONRTMO_H

/**
 * @file person_rtmo.h
 * @brief RTMO 单阶段人体检测 + 17 关键点（bottom-up）
 */

#include <opencv2/core/core.hpp>
#include <string>
#include <vector>
#include <net.h>

#include "rtmo_postprocess.h"

class PersonRtmo
{
public:
    PersonRtmo();
    ~PersonRtmo();

    /** @param weights_path DCC 权重，传 nullptr 则使用 models/rtmo/deploy/rtmo_dcc_weights.bin */
    int load(const char *parampath, const char *modelpath,
             const char *weights_path = nullptr, bool use_gpu = false);

    int detect(const cv::Mat &bgr, std::vector<RtmoObject> &objects,
               float score_threshold = 0.1f, float nms_threshold = 0.65f, int max_per_img = 7);

    int draw(cv::Mat &bgr, const std::vector<RtmoObject> &objects);

private:
    struct LetterboxInfo
    {
        float scale;
        int pad_left;
        int pad_top;
    };

    ncnn::Mat preprocess(const cv::Mat &bgr, LetterboxInfo &info) const;
    void map_to_image(float x, float y, const LetterboxInfo &info, float &ox, float &oy) const;

    ncnn::Net net;
    RtmoDccWeights dcc;
    bool dcc_loaded;
    std::string weights_path;
    int input_size;
    ncnn::UnlockedPoolAllocator blob_pool_allocator;
    ncnn::PoolAllocator workspace_pool_allocator;
    int num_threads;
};

#endif // PERSONRTMO_H
