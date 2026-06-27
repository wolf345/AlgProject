#include "hand_pose_detect_api.h"

#include <algorithm>
#include <thread>
#include <vector>

#ifndef ALG_MODELS_DIR
#define ALG_MODELS_DIR "models"
#endif

HandPoseDetectAPI::HandPoseDetectAPI() = default;
HandPoseDetectAPI::~HandPoseDetectAPI() = default;

namespace {

const char *pose_paths(HandPoseModelVariant variant, const char **pose_bin)
{
    switch (variant)
    {
    case HandPoseModelVariant::S:
        *pose_bin = ALG_MODELS_DIR "/hand/hand-pose-s-opt.bin";
        return ALG_MODELS_DIR "/hand/hand-pose-s-opt.param";
    case HandPoseModelVariant::M:
    default:
        *pose_bin = ALG_MODELS_DIR "/hand/hand-pose-m-opt.bin";
        return ALG_MODELS_DIR "/hand/hand-pose-m-opt.param";
    }
}

} // namespace

bool HandPoseDetectAPI::load(bool use_gpu)
{
    return load(HandPoseModelVariant::M, use_gpu);
}

bool HandPoseDetectAPI::load(HandPoseModelVariant variant, bool use_gpu)
{
    variant_ = variant;
    use_gpu_ = use_gpu;
    const char *pose_bin = nullptr;
    const char *pose_param = pose_paths(variant, &pose_bin);
    return init(ALG_MODELS_DIR "/hand/hand_detect_opt_0630.param",
                ALG_MODELS_DIR "/hand/hand_detect_opt_0630.bin", pose_param, pose_bin);
}

const char *HandPoseDetectAPI::variant_name() const
{
    return variant_ == HandPoseModelVariant::S ? "s" : "m";
}

bool HandPoseDetectAPI::init(const char *detect_param, const char *detect_bin, const char *pose_param,
                             const char *pose_bin)
{
    if (det_.loadModel(detect_param, detect_bin) != 0)
        return false;
    det_.setUseGPU(use_gpu_);
    if (pose_.load(pose_param, pose_bin, pose_target_size_, pose_mean_vals_, pose_norm_vals_, use_gpu_) != 0)
        return false;
    return true;
}

void HandPoseDetectAPI::set_use_gpu(bool use_gpu)
{
    use_gpu_ = use_gpu;
    det_.setUseGPU(use_gpu);
}

int HandPoseDetectAPI::detect_and_pose(const cv::Mat &bgr, std::vector<HandPoseResult> &results, float det_thresh)
{
    results.clear();
    if (bgr.empty())
        return -1;

    std::vector<TargetBox> boxes;
    if (det_.detection(bgr, boxes, det_thresh) != 0)
        return -1;

    pose_.reset_filters();
    results.resize(boxes.size());
    for (size_t i = 0; i < boxes.size(); ++i)
        results[i].box = boxes[i];

    const auto run_pose = [&](size_t index) {
        cv::Rect rect(static_cast<int>(boxes[index].x1), static_cast<int>(boxes[index].y1),
                      static_cast<int>(boxes[index].x2 - boxes[index].x1),
                      static_cast<int>(boxes[index].y2 - boxes[index].y1));
        pose_.detect_pose(bgr, rect, results[index].landmarks);
    };

    // 同一张 Net 可并行 create_extractor（CPU）；GPU/Vulkan 仍串行
    const bool parallel_pose = !use_gpu_ && boxes.size() > 1;
    if (!parallel_pose)
    {
        for (size_t i = 0; i < boxes.size(); ++i)
            run_pose(i);
        return 0;
    }

    const size_t worker_count = std::min(boxes.size(), static_cast<size_t>(4));
    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    for (size_t w = 0; w < worker_count; ++w)
    {
        workers.emplace_back([&, w]() {
            for (size_t i = w; i < boxes.size(); i += worker_count)
                run_pose(i);
        });
    }
    for (auto &worker : workers)
        worker.join();
    return 0;
}

int HandPoseDetectAPI::estimate_pose(const cv::Mat &bgr, const TargetBox &box, std::vector<HandKeypoint> &landmarks)
{
    cv::Rect rect(static_cast<int>(box.x1), static_cast<int>(box.y1), static_cast<int>(box.x2 - box.x1),
                  static_cast<int>(box.y2 - box.y1));
    pose_.detect_pose(bgr, rect, landmarks);
    return landmarks.empty() ? -1 : 0;
}

void HandPoseDetectAPI::set_num_threads(int num_threads)
{
    if (num_threads > 0)
    {
        det_.setNumThreads(num_threads);
        pose_.set_num_threads(num_threads);
    }
}

void HandPoseDetectAPI::set_power_save(int powersave)
{
    det_.setPowerSave(powersave);
}
