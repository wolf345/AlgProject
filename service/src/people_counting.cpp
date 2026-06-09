/**
 * @file people_counting.cpp
 * @brief PeopleCounting 实现：ncnn 人体检测 + SceneChangeAPI 帧差转发
 */

#include "people_counting.h"

#include "person_detect_nanodet.h"
#include "person_detect_yolofast.h"
#include "scene_change_api.h"

struct PeopleCounting::Impl
{
    bool model_ready = false;
    PeopleCountingBackend backend = PeopleCountingBackend::NanoDet;
    PersonDetectYolofast yolo;
    PersonDetectNanodet nanodet;
    SceneChangeAPI scene_gate; ///< 帧差，无状态（similarity 不缓存帧）
};

PeopleCounting::PeopleCounting() : impl_(std::make_unique<Impl>()) {}

PeopleCounting::~PeopleCounting() = default;

PeopleCounting::PeopleCounting(PeopleCounting &&) noexcept = default;

PeopleCounting &PeopleCounting::operator=(PeopleCounting &&) noexcept = default;

bool PeopleCounting::init(const char *param_path, const char *bin_path, PeopleCountingBackend backend)
{
    impl_->model_ready = false;
    impl_->backend = backend;
    if (!param_path || !bin_path)
        return false;

    int ret = -1;
    if (backend == PeopleCountingBackend::NanoDet)
        ret = impl_->nanodet.loadModel(param_path, bin_path);
    else
        ret = impl_->yolo.loadModel(param_path, bin_path);

    impl_->model_ready = (ret == 0);
    return impl_->model_ready;
}

float PeopleCounting::similarity(const cv::Mat &current, const cv::Mat &previous)
{
    return impl_->scene_gate.similarity(current, previous);
}

// bool PeopleCounting::compareScene(const cv::Mat &current, const cv::Mat &previous, float &threshold)
// {
//     const float gate = threshold;
//     threshold = similarity(current, previous);
//     return threshold >= gate;
// }

std::vector<PeopleCountingResult> PeopleCounting::analyze(const cv::Mat &frame)
{
    std::vector<PeopleCountingResult> results;
    if (!impl_->model_ready || frame.empty())
        return results;

    if (impl_->backend == PeopleCountingBackend::NanoDet)
    {
        std::vector<NanoDetBox> boxes;
        /*
         * 0.4f: 置信度阈值
         * 0.5f: NMS 阈值
        */
        impl_->nanodet.detection(frame, boxes, 0.4f, 0.5f);

        for (const auto &box : boxes)
        {
            if (box.label != 0) // 0 = person
                continue;

            PeopleCountingResult r{};
            r.xmin = static_cast<int>(box.x1);
            r.ymin = static_cast<int>(box.y1);
            r.xmax = static_cast<int>(box.x2);
            r.ymax = static_cast<int>(box.y2);
            r.score = box.score;
            results.push_back(r);
        }
    }
    else
    {
        std::vector<TargetBox> boxes;
        impl_->yolo.detection(frame, boxes, 0.3f);

        for (const auto &box : boxes)
        {
            if (box.cate != 0) // 0 = person
                continue;

            PeopleCountingResult r{};
            r.xmin = box.x1;
            r.ymin = box.y1;
            r.xmax = box.x2;
            r.ymax = box.y2;
            r.score = box.score;
            results.push_back(r);
        }
    }
    return results;
}
