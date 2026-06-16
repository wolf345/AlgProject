#include "frame_diff.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

FrameDiff::FrameDiff() = default;

void FrameDiff::setThreshold(int threshold)
{
    threshold_ = std::max(0, std::min(threshold, 255));
}

int FrameDiff::getThreshold() const
{
    return threshold_;
}

void FrameDiff::setMotionRatioThreshold(float ratio)
{
    motion_ratio_threshold_ = std::max(0.f, ratio);
}

float FrameDiff::getMotionRatioThreshold() const
{
    return motion_ratio_threshold_;
}

void FrameDiff::setMinArea(int min_area)
{
    min_area_ = std::max(0, min_area);
}

int FrameDiff::getMinArea() const
{
    return min_area_;
}

void FrameDiff::setBlurSize(int blur_size)
{
    if (blur_size <= 0)
    {
        blur_size_ = 0;
        return;
    }
    blur_size_ = blur_size | 1; // 保证为奇数
    blur_size_ = std::max(3, blur_size_);
}

int FrameDiff::getBlurSize() const
{
    return blur_size_;
}

void FrameDiff::setUseMorphology(bool enable)
{
    use_morphology_ = enable;
}

bool FrameDiff::getUseMorphology() const
{
    return use_morphology_;
}

void FrameDiff::reset()
{
    prev_gray_.release();
    has_prev_ = false;
}

cv::Mat FrameDiff::toGray(const cv::Mat &frame) const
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

cv::Mat FrameDiff::preprocessGray(const cv::Mat &gray) const
{
    cv::Mat out = gray;
    if (blur_size_ > 0)
        cv::GaussianBlur(out, out, cv::Size(blur_size_, blur_size_), 0);
    return out;
}

FrameDiffResult FrameDiff::compute(const cv::Mat &current_gray, const cv::Mat &previous_gray)
{
    FrameDiffResult result;

    if (current_gray.empty() || previous_gray.empty())
        return result;

    cv::Mat prev = previous_gray;
    cv::Mat curr = current_gray;
    if (prev.size() != curr.size())
        cv::resize(prev, prev, curr.size());

    cv::absdiff(curr, prev, result.diff);
    cv::threshold(result.diff, result.mask, threshold_, 255, cv::THRESH_BINARY);

    if (use_morphology_)
    {
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
        cv::morphologyEx(result.mask, result.mask, cv::MORPH_OPEN, kernel);
        cv::morphologyEx(result.mask, result.mask, cv::MORPH_CLOSE, kernel);
    }

    result.motion_pixel_count = cv::countNonZero(result.mask);
    const int total_pixels = result.mask.rows * result.mask.cols;
    result.motion_ratio =
        total_pixels > 0 ? static_cast<float>(result.motion_pixel_count) / total_pixels : 0.f;
    result.has_motion = result.motion_ratio >= motion_ratio_threshold_;

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(result.mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (const auto &contour : contours)
    {
        const double area = cv::contourArea(contour);
        if (area < min_area_)
            continue;
        result.motion_boxes.push_back(cv::boundingRect(contour));
    }

    if (!result.motion_boxes.empty())
        result.has_motion = true;

    return result;
}

FrameDiffResult FrameDiff::compare(const cv::Mat &current, const cv::Mat &previous)
{
    if (current.empty() || previous.empty())
        return FrameDiffResult{};

    const cv::Mat curr_gray = preprocessGray(toGray(current));
    const cv::Mat prev_gray = preprocessGray(toGray(previous));
    return compute(curr_gray, prev_gray);
}

FrameDiffResult FrameDiff::process(const cv::Mat &frame)
{
    FrameDiffResult result;
    if (frame.empty())
        return result;

    const cv::Mat curr_gray = preprocessGray(toGray(frame));
    if (!has_prev_)
    {
        prev_gray_ = curr_gray.clone();
        has_prev_ = true;
        return result;
    }

    result = compute(curr_gray, prev_gray_);
    prev_gray_ = curr_gray.clone();
    return result;
}
