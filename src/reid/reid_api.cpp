#include "reid_api.h"

#ifndef ALG_MODELS_DIR
#define ALG_MODELS_DIR "models"
#endif

namespace {

bool reidModelPaths(ReidModelVariant variant, const char **param_path, const char **bin_path)
{
    switch (variant)
    {
    case ReidModelVariant::N:
        *param_path = ALG_MODELS_DIR "/reid/yolo26n-reid-opt.param";
        *bin_path = ALG_MODELS_DIR "/reid/yolo26n-reid-opt.bin";
        return true;
    case ReidModelVariant::M:
    default:
        *param_path = ALG_MODELS_DIR "/reid/yolo26m-reid-opt.param";
        *bin_path = ALG_MODELS_DIR "/reid/yolo26m-reid-opt.bin";
        return true;
    }
}

} // namespace

const char *reidModelVariantName(ReidModelVariant variant)
{
    switch (variant)
    {
    case ReidModelVariant::N:
        return "yolo26n-reid";
    case ReidModelVariant::M:
    default:
        return "yolo26m-reid";
    }
}

ReidAPI::ReidAPI() = default;
ReidAPI::~ReidAPI() = default;

bool ReidAPI::load(bool use_gpu)
{
    return load(ReidModelVariant::N, use_gpu);
}

bool ReidAPI::load(ReidModelVariant variant, bool use_gpu)
{
    const char *param_path = nullptr;
    const char *bin_path = nullptr;
    reidModelPaths(variant, &param_path, &bin_path);
    return init(param_path, bin_path, use_gpu);
}

bool ReidAPI::init(const char *param_path, const char *bin_path, bool use_gpu)
{
    return model_.loadModel(param_path, bin_path, use_gpu) == 0;
}

void ReidAPI::set_num_threads(int num_threads)
{
    model_.setNumThreads(num_threads);
}

int ReidAPI::extract(const cv::Mat &bgr, std::vector<float> &embedding)
{
    return model_.extract(bgr, embedding);
}

int ReidAPI::extract(const cv::Mat &bgr, const cv::Rect &box, std::vector<float> &embedding)
{
    return model_.extract(bgr, box, embedding);
}

float ReidAPI::cosineSimilarity(const std::vector<float> &feat1, const std::vector<float> &feat2)
{
    return Yolo26mReid::cosineSimilarity(feat1, feat2);
}
