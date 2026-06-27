#include "person_reid_api.h"

#ifndef ALG_MODELS_DIR
#define ALG_MODELS_DIR "models"
#endif

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc/imgproc.hpp>

namespace {

cv::Rect boxToRect(const NanoDetBox &box, int img_w, int img_h)
{
    const int x1 = std::max(0, static_cast<int>(box.x1));
    const int y1 = std::max(0, static_cast<int>(box.y1));
    const int x2 = std::min(img_w - 1, static_cast<int>(box.x2));
    const int y2 = std::min(img_h - 1, static_cast<int>(box.y2));
    return cv::Rect(x1, y1, std::max(0, x2 - x1 + 1), std::max(0, y2 - y1 + 1));
}

const NanoDetBox *largestPerson(const std::vector<NanoDetBox> &boxes)
{
    const NanoDetBox *best = nullptr;
    float best_area = 0.f;
    for (const auto &box : boxes)
    {
        if (box.label != 0)
            continue;
        const float area = (box.x2 - box.x1) * (box.y2 - box.y1);
        if (area > best_area)
        {
            best_area = area;
            best = &box;
        }
    }
    return best;
}

cv::Rect clipRect(const cv::Rect &box, int img_w, int img_h)
{
    const int x1 = std::max(0, box.x);
    const int y1 = std::max(0, box.y);
    const int x2 = std::min(img_w, box.x + box.width);
    const int y2 = std::min(img_h, box.y + box.height);
    return cv::Rect(x1, y1, std::max(0, x2 - x1), std::max(0, y2 - y1));
}

} // namespace

PersonReidAPI::PersonReidAPI() = default;
PersonReidAPI::~PersonReidAPI() = default;

bool PersonReidAPI::load(bool use_gpu)
{
    return load(ReidModelVariant::N, use_gpu);
}

bool PersonReidAPI::load(ReidModelVariant reid_variant, bool use_gpu)
{
    reid_variant_ = reid_variant;
    const char *reid_param = nullptr;
    const char *reid_bin = nullptr;
    switch (reid_variant)
    {
    case ReidModelVariant::N:
        reid_param = ALG_MODELS_DIR "/reid/yolo26n-reid-opt.param";
        reid_bin = ALG_MODELS_DIR "/reid/yolo26n-reid-opt.bin";
        break;
    case ReidModelVariant::M:
    default:
        reid_param = ALG_MODELS_DIR "/reid/yolo26m-reid-opt.param";
        reid_bin = ALG_MODELS_DIR "/reid/yolo26m-reid-opt.bin";
        break;
    }
    return init(ALG_MODELS_DIR "/people_counting/nanodet-plus-260529-op.param",
                ALG_MODELS_DIR "/people_counting/nanodet-plus-260529-op.bin", reid_param, reid_bin, use_gpu);
}

bool PersonReidAPI::init(const char *det_param_path, const char *det_bin_path, const char *reid_param_path,
                         const char *reid_bin_path, bool use_gpu)
{
    if (detector_.loadModel(det_param_path, det_bin_path, use_gpu) != 0)
        return false;
    return reid_.init(reid_param_path, reid_bin_path, use_gpu);
}

void PersonReidAPI::set_num_threads(int num_threads)
{
    reid_.set_num_threads(num_threads);
}

void PersonReidAPI::set_det_threshold(float score_threshold, float nms_threshold)
{
    score_threshold_ = score_threshold;
    nms_threshold_ = nms_threshold;
}

void PersonReidAPI::set_roi_jitter_range(float scale_min, float scale_max)
{
    roi_scale_min_ = std::min(scale_min, scale_max);
    roi_scale_max_ = std::max(scale_min, scale_max);
}

cv::Rect PersonReidAPI::jitterBox(const cv::Rect &det_box, int img_w, int img_h, float &out_scale) const
{
    std::uniform_real_distribution<float> dist(roi_scale_min_, roi_scale_max_);
    out_scale = dist(rng_);

    const float cx = det_box.x + det_box.width * 0.5f;
    const float cy = det_box.y + det_box.height * 0.5f;
    const int new_w = std::max(1, static_cast<int>(std::lround(det_box.width * out_scale)));
    const int new_h = std::max(1, static_cast<int>(std::lround(det_box.height * out_scale)));

    cv::Rect roi(static_cast<int>(std::lround(cx - new_w * 0.5f)), static_cast<int>(std::lround(cy - new_h * 0.5f)),
                 new_w, new_h);
    return clipRect(roi, img_w, img_h);
}

void PersonReidAPI::drawResultVis(cv::Mat &bgr, const cv::Rect &det_box, const cv::Rect &roi_box,
                                  float det_score) const
{
    cv::rectangle(bgr, det_box, cv::Scalar(0, 255, 0), 2);
    char det_text[64];
    snprintf(det_text, sizeof(det_text), "det %.2f", det_score);
    cv::putText(bgr, det_text, cv::Point(det_box.x, std::max(0, det_box.y - 8)), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                cv::Scalar(0, 255, 0), 2, cv::LINE_AA);

    if (roi_box.x == det_box.x && roi_box.y == det_box.y && roi_box.width == det_box.width &&
        roi_box.height == det_box.height)
        return;

    cv::rectangle(bgr, roi_box, cv::Scalar(0, 165, 255), 2);
    cv::putText(bgr, "reid roi", cv::Point(roi_box.x, std::min(bgr.rows - 4, roi_box.y + roi_box.height + 16)),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 165, 255), 2, cv::LINE_AA);
}

int PersonReidAPI::detect(const cv::Mat &bgr, cv::Rect &det_box, float &det_score)
{
    det_box = cv::Rect();
    det_score = 0.f;
    if (bgr.empty())
        return -1;

    std::vector<NanoDetBox> boxes;
    if (detector_.detection(bgr, boxes, score_threshold_, nms_threshold_) != 0)
        return -2;

    const NanoDetBox *best = largestPerson(boxes);
    if (best == nullptr)
        return -2;

    det_box = boxToRect(*best, bgr.cols, bgr.rows);
    if (det_box.width <= 0 || det_box.height <= 0)
        return -2;

    det_score = best->score;
    return 0;
}

int PersonReidAPI::extractReid(const cv::Mat &bgr, const cv::Rect &det_box, float det_score,
                               PersonReidResult &result, bool roi_jitter)
{
    result = PersonReidResult{};
    if (bgr.empty() || det_box.width <= 0 || det_box.height <= 0)
        return -1;

    result.det_box = det_box;
    result.det_score = det_score;
    result.roi_scale = 1.f;
    result.box = det_box;
    if (roi_jitter)
        result.box = jitterBox(det_box, bgr.cols, bgr.rows, result.roi_scale);
    if (result.box.width <= 0 || result.box.height <= 0)
        return -3;

    result.vis_bgr = bgr.clone();
    drawResultVis(result.vis_bgr, result.det_box, result.box, result.det_score);
    result.crop_bgr = bgr(result.box).clone();

    if (reid_.extract(bgr, result.box, result.embedding) != 0)
        return -3;

    return 0;
}

int PersonReidAPI::extract(const cv::Mat &bgr, PersonReidResult &result, bool roi_jitter)
{
    cv::Rect det_box;
    float det_score = 0.f;
    const int det_ret = detect(bgr, det_box, det_score);
    if (det_ret != 0)
        return det_ret;
    return extractReid(bgr, det_box, det_score, result, roi_jitter);
}

float PersonReidAPI::cosineSimilarity(const std::vector<float> &feat1, const std::vector<float> &feat2)
{
    return ReidAPI::cosineSimilarity(feat1, feat2);
}
