#include "people_counting.h"

#include "person_detect_nanodet.h"
#include "person_detect_yolofast.h"

struct PeopleCounting::Impl
{
    bool model_ready = false;
    PeopleCountingBackend backend = PeopleCountingBackend::NanoDet;
    PersonDetectYolofast yolo;
    PersonDetectNanodet nanodet;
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

std::vector<PeopleCountingResult> PeopleCounting::analyze(const cv::Mat &frame)
{
    std::vector<PeopleCountingResult> results;
    if (!impl_->model_ready || frame.empty())
        return results;

    if (impl_->backend == PeopleCountingBackend::NanoDet)
    {
        std::vector<NanoDetBox> boxes;
        impl_->nanodet.detection(frame, boxes, 0.4f, 0.5f);

        for (const auto &box : boxes)
        {
            if (box.label != 0)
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
            if (box.cate != 0)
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
