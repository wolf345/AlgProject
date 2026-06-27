#ifndef REID_API_H_
#define REID_API_H_

/**
 * @file reid_api.h
 * @brief ReID 特征提取 API（默认加载 models/reid/yolo26n-reid-opt）
 */

#include "yolo26m_reid.h"

#include <opencv2/core/core.hpp>
#include <vector>

/** YOLO26 ReID 模型规格（m / n 等同输入输出，仅 backbone 规模不同） */
enum class ReidModelVariant
{
    M = 0,
    N = 1,
};

/** 返回展示名，如 "yolo26m-reid" */
const char *reidModelVariantName(ReidModelVariant variant);

class ReidAPI
{
public:
    ReidAPI();
    ~ReidAPI();

    bool load(bool use_gpu = false);
    bool load(ReidModelVariant variant, bool use_gpu = false);

    bool init(const char *param_path, const char *bin_path, bool use_gpu = false);

    void set_num_threads(int num_threads);

    int extract(const cv::Mat &bgr, std::vector<float> &embedding);

    int extract(const cv::Mat &bgr, const cv::Rect &box, std::vector<float> &embedding);

    static float cosineSimilarity(const std::vector<float> &feat1, const std::vector<float> &feat2);

private:
    Yolo26mReid model_;
};

#endif
