#include "robust_scene_change.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace
{

/** 将指标 value 映射为相似度分量：value=0 -> 1, value>=ref -> 0 */
float valueToSimilarity(float value, float ref)
{
    if (ref <= 0.f)
        return value <= 0.f ? 1.f : 0.f;
    const float n = std::min(1.f, std::max(0.f, value / ref));
    return 1.f - n;
}

} // namespace

RobustSceneChange::RobustSceneChange() = default;

// void RobustSceneChange::setDownscaleWidth(int width)
// {
//     downscale_width_ = std::max(32, width);
// }
//
// int RobustSceneChange::getDownscaleWidth() const
// {
//     return downscale_width_;
// }
//
// void RobustSceneChange::setPixelThreshold(int threshold)
// {
//     pixel_threshold_ = std::max(0, std::min(threshold, 255));
// }
//
// int RobustSceneChange::getPixelThreshold() const
// {
//     return pixel_threshold_;
// }
//
// void RobustSceneChange::setBlurSize(int blur_size)
// {
//     if (blur_size <= 0)
//     {
//         blur_size_ = 0;
//         return;
//     }
//     blur_size_ = blur_size | 1;
//     blur_size_ = std::max(3, blur_size_);
// }
//
// int RobustSceneChange::getBlurSize() const
// {
//     return blur_size_;
// }
//
// void RobustSceneChange::setAdaptiveStdFactor(float factor)
// {
//     adaptive_std_factor_ = std::max(0.f, factor);
// }
//
// float RobustSceneChange::getAdaptiveStdFactor() const
// {
//     return adaptive_std_factor_;
// }
//
// void RobustSceneChange::setUseMorphology(bool enable)
// {
//     use_morphology_ = enable;
// }
//
// bool RobustSceneChange::getUseMorphology() const
// {
//     return use_morphology_;
// }
//
// void RobustSceneChange::setUseEdgeDiff(bool enable)
// {
//     use_edge_diff_ = enable;
// }
//
// bool RobustSceneChange::getUseEdgeDiff() const
// {
//     return use_edge_diff_;
// }
//
// void RobustSceneChange::setMeanDiffRef(float ref)
// {
//     mean_diff_ref_ = std::max(1e-3f, ref);
// }
//
// float RobustSceneChange::getMeanDiffRef() const
// {
//     return mean_diff_ref_;
// }
//
// void RobustSceneChange::setMotionRatioRef(float ref)
// {
//     motion_ratio_ref_ = std::max(1e-6f, ref);
// }
//
// float RobustSceneChange::getMotionRatioRef() const
// {
//     return motion_ratio_ref_;
// }
//
// void RobustSceneChange::setEdgeMeanDiffRef(float ref)
// {
//     edge_mean_diff_ref_ = std::max(1e-3f, ref);
// }
//
// float RobustSceneChange::getEdgeMeanDiffRef() const
// {
//     return edge_mean_diff_ref_;
// }
//
// void RobustSceneChange::setMaxRegionAreaRef(float ref)
// {
//     max_region_area_ref_ = std::max(1.f, ref);
// }
//
// float RobustSceneChange::getMaxRegionAreaRef() const
// {
//     return max_region_area_ref_;
// }
//
// void RobustSceneChange::setMinArea(int min_area)
// {
//     min_area_ = std::max(0, min_area);
// }
//
// int RobustSceneChange::getMinArea() const
// {
//     return min_area_;
// }
//
// void RobustSceneChange::reset()
// {
//     prev_gray_ds_.release();
//     has_prev_ = false;
// }

cv::Mat RobustSceneChange::toGray(const cv::Mat &frame) const
{
    cv::Mat gray;
    if (frame.channels() == 1)
        gray = frame;
    else if (frame.channels() == 3)
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    else if (frame.channels() == 4)
        cv::cvtColor(frame, gray, cv::COLOR_BGRA2GRAY);
    else
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    return gray;
}

/** 缩小到 downscale_width_ 宽，INTER_AREA 适合缩小 */
cv::Mat RobustSceneChange::downscaleGray(const cv::Mat &gray) const
{
    if (gray.empty())
        return gray;

    const int src_w = gray.cols;
    const int src_h = gray.rows;
    if (src_w <= downscale_width_)
        return gray;

    const int dst_w = downscale_width_;
    const int dst_h = std::max(1, static_cast<int>(std::lround(
                                       static_cast<double>(src_h) * dst_w / src_w)));
    cv::Mat small;
    cv::resize(gray, small, cv::Size(dst_w, dst_h), 0, 0, cv::INTER_AREA);
    return small;
}

cv::Mat RobustSceneChange::preprocessGray(const cv::Mat &gray) const
{
    cv::Mat out = gray;
    if (blur_size_ > 0)
        cv::GaussianBlur(out, out, cv::Size(blur_size_, blur_size_), 0);
    return out;
}

/** Sobel 梯度幅值，用于边缘差分（抗缓慢光照变化） */
cv::Mat RobustSceneChange::computeEdgeMag(const cv::Mat &gray) const
{
    cv::Mat gx;
    cv::Mat gy;
    cv::Sobel(gray, gx, CV_16S, 1, 0, 3);
    cv::Sobel(gray, gy, CV_16S, 0, 1, 3);
    cv::Mat abs_gx;
    cv::Mat abs_gy;
    cv::convertScaleAbs(gx, abs_gx);
    cv::convertScaleAbs(gy, abs_gy);
    cv::Mat edge;
    cv::max(abs_gx, abs_gy, edge);
    return edge;
}

float RobustSceneChange::computeMeanAbsDiff(const cv::Mat &a, const cv::Mat &b,
                                            cv::Mat *diff_out) const
{
    cv::Mat diff;
    cv::absdiff(a, b, diff);
    if (diff_out)
        *diff_out = diff;
    return static_cast<float>(cv::mean(diff)[0]);
}

/** 自适应二值化：thresh = max(pixel_threshold_, mean + k*std) */
void RobustSceneChange::buildMask(const cv::Mat &diff, cv::Mat &mask, int *motion_pixel_count,
                                  float *motion_ratio) const
{
    cv::Scalar mean;
    cv::Scalar stddev;
    cv::meanStdDev(diff, mean, stddev);
    const double adaptive =
        std::max(static_cast<double>(pixel_threshold_), mean[0] + adaptive_std_factor_ * stddev[0]);
    cv::threshold(diff, mask, adaptive, 255, cv::THRESH_BINARY);

    if (use_morphology_)
    {
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    }

    const int count = cv::countNonZero(mask);
    const int total = mask.rows * mask.cols;
    if (motion_pixel_count)
        *motion_pixel_count = count;
    if (motion_ratio)
        *motion_ratio = total > 0 ? static_cast<float>(count) / total : 0.f;
}

void RobustSceneChange::extractRegions(const cv::Mat &mask, int src_width, int src_height,
                                       std::vector<cv::Rect> *boxes, int *max_area) const
{
    if (!boxes && !max_area)
        return;

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    const float scale_x =
        mask.cols > 0 ? static_cast<float>(src_width) / mask.cols : 1.f;
    const float scale_y =
        mask.rows > 0 ? static_cast<float>(src_height) / mask.rows : 1.f;

    int largest = 0;
    if (boxes)
        boxes->clear();

    for (const auto &contour : contours)
    {
        const double area = cv::contourArea(contour);
        if (area < min_area_)
            continue;

        largest = std::max(largest, static_cast<int>(area));
        if (!boxes)
            continue;

        cv::Rect r = cv::boundingRect(contour);
        r.x = static_cast<int>(r.x * scale_x);
        r.y = static_cast<int>(r.y * scale_y);
        r.width = static_cast<int>(std::ceil(r.width * scale_x));
        r.height = static_cast<int>(std::ceil(r.height * scale_y));
        r &= cv::Rect(0, 0, src_width, src_height);
        if (r.width > 0 && r.height > 0)
            boxes->push_back(r);
    }

    if (max_area)
        *max_area = largest;
}

/** 从降采样 mask 提取指标；boxes 坐标映射回原图 */
RobustSceneChange::Metrics RobustSceneChange::computeMetrics(const cv::Mat &current_ds,
                                                             const cv::Mat &previous_ds)
{
    Metrics m;
    if (current_ds.empty() || previous_ds.empty())
        return m;

    cv::Mat prev = previous_ds;
    if (prev.size() != current_ds.size())
        cv::resize(prev, prev, current_ds.size());

    cv::Mat diff;
    m.mean_diff = computeMeanAbsDiff(current_ds, prev, &diff);

    cv::Mat mask;
    int motion_pixel_count = 0;
    buildMask(diff, mask, &motion_pixel_count, &m.motion_ratio);
    (void)motion_pixel_count;

    extractRegions(mask, current_ds.cols, current_ds.rows, nullptr, &m.max_region_area);

    if (use_edge_diff_)
    {
        const cv::Mat curr_edge = computeEdgeMag(current_ds);
        const cv::Mat prev_edge = computeEdgeMag(prev);
        m.edge_mean_diff = computeMeanAbsDiff(curr_edge, prev_edge, nullptr);
    }

    return m;
}

/** 取各分量相似度的最小值（任一维度变化大则整体相似度低） */
float RobustSceneChange::computeSimilarity(const Metrics &m) const
{
    const float sim_mean = valueToSimilarity(m.mean_diff, mean_diff_ref_);
    const float sim_ratio = valueToSimilarity(m.motion_ratio, motion_ratio_ref_);
    const float sim_region =
        valueToSimilarity(static_cast<float>(m.max_region_area), max_region_area_ref_);

    float sim = std::min(sim_mean, sim_ratio);
    sim = std::min(sim, sim_region);

    if (use_edge_diff_)
    {
        const float sim_edge = valueToSimilarity(m.edge_mean_diff, edge_mean_diff_ref_);
        sim = std::min(sim, sim_edge);
    }

    return std::max(0.f, std::min(1.f, sim));
}

// RobustSceneChangeResult RobustSceneChange::buildResult(const cv::Mat &current_ds,
//                                                        const cv::Mat &previous_ds, int src_width,
//                                                        int src_height)
// {
//     RobustSceneChangeResult result;
//     if (current_ds.empty() || previous_ds.empty())
//         return result;
//
//     cv::Mat prev = previous_ds;
//     if (prev.size() != current_ds.size())
//         cv::resize(prev, prev, current_ds.size());
//
//     result.mean_diff = computeMeanAbsDiff(current_ds, prev, &result.diff);
//     buildMask(result.diff, result.mask, &result.motion_pixel_count, &result.motion_ratio);
//
//     const int map_w = src_width > 0 ? src_width : current_ds.cols;
//     const int map_h = src_height > 0 ? src_height : current_ds.rows;
//     extractRegions(result.mask, map_w, map_h, &result.change_boxes, &result.max_region_area);
//
//     if (use_edge_diff_)
//     {
//         const cv::Mat curr_edge = computeEdgeMag(current_ds);
//         const cv::Mat prev_edge = computeEdgeMag(prev);
//         result.edge_mean_diff = computeMeanAbsDiff(curr_edge, prev_edge, nullptr);
//     }
//
//     Metrics m;
//     m.mean_diff = result.mean_diff;
//     m.edge_mean_diff = result.edge_mean_diff;
//     m.motion_ratio = result.motion_ratio;
//     m.max_region_area = result.max_region_area;
//     result.similarity = computeSimilarity(m);
//     return result;
// }

float RobustSceneChange::similarity(const cv::Mat &current, const cv::Mat &previous)
{
    if (current.empty() || previous.empty())
        return 0.f;

    const cv::Mat curr_ds = preprocessGray(downscaleGray(toGray(current)));
    const cv::Mat prev_ds = preprocessGray(downscaleGray(toGray(previous)));
    return computeSimilarity(computeMetrics(curr_ds, prev_ds));
}

// bool RobustSceneChange::compare(const cv::Mat &current, const cv::Mat &previous, float &threshold)
// {
//     const float gate = threshold;
//     threshold = similarity(current, previous);
//     return threshold >= gate;
// }
//
// bool RobustSceneChange::process(const cv::Mat &frame, float &threshold)
// {
//     const float gate = threshold;
//
//     if (frame.empty())
//     {
//         threshold = 0.f;
//         return false;
//     }
//
//     const cv::Mat curr_ds = preprocessGray(downscaleGray(toGray(frame)));
//     if (!has_prev_)
//     {
//         prev_gray_ds_ = curr_ds.clone();
//         has_prev_ = true;
//         threshold = 0.f;
//         return false;
//     }
//
//     const float sim = computeSimilarity(computeMetrics(curr_ds, prev_gray_ds_));
//     prev_gray_ds_ = curr_ds.clone();
//     threshold = sim;
//     return sim >= gate;
// }
//
// RobustSceneChangeResult RobustSceneChange::analyze(const cv::Mat &current,
//                                                    const cv::Mat &previous)
// {
//     if (current.empty() || previous.empty())
//         return RobustSceneChangeResult{};
//
//     const cv::Mat curr_ds = preprocessGray(downscaleGray(toGray(current)));
//     const cv::Mat prev_ds = preprocessGray(downscaleGray(toGray(previous)));
//     return buildResult(curr_ds, prev_ds, current.cols, current.rows);
// }
