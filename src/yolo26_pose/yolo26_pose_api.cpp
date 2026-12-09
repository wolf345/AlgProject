#include "yolo26_pose_api.h"

#include <string>

#include "person_yolo26_pose.h"

#ifndef ALG_MODELS_DIR
#define ALG_MODELS_DIR "models"
#endif

struct Yolo26PoseAPI::Impl
{
    PersonYolo26Pose detector;
    bool use_gpu = false;
};

Yolo26PoseAPI::Yolo26PoseAPI() : impl_(new Impl) {}

Yolo26PoseAPI::~Yolo26PoseAPI() = default;

void Yolo26PoseAPI::set_use_gpu(bool use_gpu)
{
    impl_->use_gpu = use_gpu;
}

void Yolo26PoseAPI::set_target_size(int size)
{
    impl_->detector.set_target_size(size);
}

int Yolo26PoseAPI::load(const char *parampath, const char *modelpath)
{
    const std::string default_param =
        std::string(ALG_MODELS_DIR) + "/yolo26_pose/deploy/yolo26n-pose.ncnn.param";
    const std::string default_bin =
        std::string(ALG_MODELS_DIR) + "/yolo26_pose/deploy/yolo26n-pose.ncnn.bin";
    const char *p = (parampath && parampath[0]) ? parampath : default_param.c_str();
    const char *m = (modelpath && modelpath[0]) ? modelpath : default_bin.c_str();
    return impl_->detector.load(p, m, impl_->use_gpu);
}

int Yolo26PoseAPI::detect(const cv::Mat &bgr, std::vector<Yolo26PoseObject> &objects,
                          float score_threshold, float nms_threshold)
{
    return impl_->detector.detect(bgr, objects, score_threshold, nms_threshold);
}

int Yolo26PoseAPI::draw(cv::Mat &bgr, const std::vector<Yolo26PoseObject> &objects)
{
    return impl_->detector.draw(bgr, objects);
}
