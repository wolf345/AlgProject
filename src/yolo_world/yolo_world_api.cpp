#include "yolo_world_api.h"

#include "person_yolo_world.h"

struct YoloWorldAPI::Impl
{
    PersonYoloWorld detector;
};

YoloWorldAPI::YoloWorldAPI() : impl_(new Impl) {}

YoloWorldAPI::~YoloWorldAPI() = default;

void YoloWorldAPI::set_use_gpu(bool use_gpu)
{
    impl_->detector.set_use_gpu(use_gpu);
}

void YoloWorldAPI::set_target_size(int size)
{
    impl_->detector.set_target_size(size);
}

int YoloWorldAPI::set_classes(const std::vector<std::string> &classes)
{
    return impl_->detector.set_classes(classes);
}

int YoloWorldAPI::detect(const cv::Mat &bgr, std::vector<YoloWorldObject> &objects,
                         float score_threshold, float nms_threshold)
{
    return impl_->detector.detect(bgr, objects, score_threshold, nms_threshold);
}

int YoloWorldAPI::draw(cv::Mat &bgr, const std::vector<YoloWorldObject> &objects)
{
    return impl_->detector.draw(bgr, objects);
}

const std::vector<std::string> &YoloWorldAPI::classes() const
{
    return impl_->detector.classes();
}
