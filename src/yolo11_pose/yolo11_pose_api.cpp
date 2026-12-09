#include "yolo11_pose_api.h"

#include <string>

#include "person_yolo11_pose.h"

#ifndef ALG_MODELS_DIR
#define ALG_MODELS_DIR "models"
#endif

struct Yolo11PoseAPI::Impl
{
    PersonYolo11Pose detector;
    bool use_gpu = false;
};

Yolo11PoseAPI::Yolo11PoseAPI() : impl_(new Impl) {}

Yolo11PoseAPI::~Yolo11PoseAPI() = default;

void Yolo11PoseAPI::set_use_gpu(bool use_gpu)
{
    impl_->use_gpu = use_gpu;
}

void Yolo11PoseAPI::set_target_size(int size)
{
    impl_->detector.set_target_size(size);
}

int Yolo11PoseAPI::load(const char *parampath, const char *modelpath)
{
    const std::string default_param = std::string(ALG_MODELS_DIR) + "/yolo11_pose/deploy/yolo11n-pose.ncnn.param";
    const std::string default_bin = std::string(ALG_MODELS_DIR) + "/yolo11_pose/deploy/yolo11n-pose.ncnn.bin";
    const char *p = (parampath && parampath[0]) ? parampath : default_param.c_str();
    const char *m = (modelpath && modelpath[0]) ? modelpath : default_bin.c_str();
    return impl_->detector.load(p, m, impl_->use_gpu);
}

int Yolo11PoseAPI::detect(const cv::Mat &bgr, std::vector<Yolo11PoseObject> &objects,
                          float score_threshold, float nms_threshold)
{
    return impl_->detector.detect(bgr, objects, score_threshold, nms_threshold);
}

int Yolo11PoseAPI::draw(cv::Mat &bgr, const std::vector<Yolo11PoseObject> &objects)
{
    return impl_->detector.draw(bgr, objects);
}
