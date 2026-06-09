/**
 * @file scene_change_api.cpp
 * @brief SceneChangeAPI 实现，转发至 RobustSceneChange
 */

#include "scene_change_api.h"

#include "robust_scene_change.h"

class SceneChangeAPI::Impl
{
public:
    RobustSceneChange detector;
};

SceneChangeAPI::SceneChangeAPI() : impl_(new Impl()) {}

SceneChangeAPI::~SceneChangeAPI()
{
    delete impl_;
}

float SceneChangeAPI::similarity(const cv::Mat &current, const cv::Mat &previous)
{
    return impl_->detector.similarity(current, previous);
}

// bool SceneChangeAPI::compare(const cv::Mat &current, const cv::Mat &previous, float &threshold)
// {
//     return impl_->detector.compare(current, previous, threshold);
// }
//
// bool SceneChangeAPI::process(const cv::Mat &frame, float &threshold)
// {
//     return impl_->detector.process(frame, threshold);
// }
//
// void SceneChangeAPI::reset()
// {
//     impl_->detector.reset();
// }
