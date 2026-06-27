#include "hand_pose_rtm.h"

#include <algorithm>
#include <opencv2/imgproc/imgproc.hpp>
#include <thread>

#ifdef ANDROID_PLATFORM
#include <android/log.h>
#endif

namespace {

cv::Point2f RotatePoint(cv::Point2f pt, float rot_rad)
{
    const float cos_r = std::cos(rot_rad);
    const float sin_r = std::sin(rot_rad);
    return cv::Point2f(pt.x * cos_r - pt.y * sin_r, pt.x * sin_r + pt.y * cos_r);
}

cv::Point2f Get3rdPoint(cv::Point2f a, cv::Point2f b)
{
    const cv::Point2f dir = a - b;
    return cv::Point2f(b.x - dir.y, b.y + dir.x);
}

/** MMPose TopdownAffine / get_warp_matrix，与训练预处理一致 */
cv::Mat GetWarpMatrix(float center_x, float center_y, float scale_w, float scale_h, int dst_w, int dst_h,
                      float rot_deg = 0.f, bool inverse = false)
{
    const float rot_rad = rot_deg * static_cast<float>(CV_PI) / 180.f;
    const cv::Point2f center(center_x, center_y);
    const cv::Point2f src_dir = RotatePoint(cv::Point2f(scale_w * -0.5f, 0.f), rot_rad);
    const cv::Point2f dst_dir(dst_w * -0.5f, 0.f);

    cv::Point2f src[3];
    src[0] = center;
    src[1] = center + src_dir;
    src[2] = Get3rdPoint(src[0], src[1]);

    cv::Point2f dst[3];
    dst[0] = cv::Point2f(dst_w * 0.5f, dst_h * 0.5f);
    dst[1] = dst[0] + dst_dir;
    dst[2] = Get3rdPoint(dst[0], dst[1]);

    return inverse ? cv::getAffineTransform(dst, src) : cv::getAffineTransform(src, dst);
}

} // namespace

HandPoseRtm::HandPoseRtm()
{
    blob_pool_allocator_.set_size_compare_ratio(0.f);
    workspace_pool_allocator_.set_size_compare_ratio(0.f);
}

HandPoseRtm::~HandPoseRtm() = default;

int HandPoseRtm::load(const char *parampath, const char *modelpath, const int *target_size,
                      const float *mean_vals, const float *norm_vals, bool use_gpu)
{
    net_.clear();
    ncnn::set_cpu_powersave(2);
    ncnn::set_omp_num_threads(num_threads_);

    net_.opt = ncnn::Option();
#if NCNN_VULKAN
    net_.opt.use_vulkan_compute = use_gpu;
#endif
    net_.opt.num_threads = num_threads_;

    if (net_.load_param(parampath) != 0)
        return -1;
    if (net_.load_model(modelpath) != 0)
        return -1;

    net_w_ = target_size[0];
    net_h_ = target_size[1];
    for (int i = 0; i < 3; ++i)
    {
        mean_vals_[i] = mean_vals[i];
        norm_vals_[i] = norm_vals[i];
    }
    return 0;
}

std::pair<cv::Mat, cv::Mat> HandPoseRtm::preprocess(const cv::Mat &input_image, const cv::Rect &box)
{
    std::pair<cv::Mat, cv::Mat> result;
    if (!input_image.data)
        return result;

    int box_width = box.width;
    int box_height = box.height;
    const float center_x = box.x + box_width * 0.5f;
    const float center_y = box.y + box_height * 0.5f;

    float scale_w = box_width * 1.25f;
    float scale_h = box_height * 1.25f;

    const float aspect_ratio = static_cast<float>(net_w_) / static_cast<float>(net_h_);
    if (scale_w > aspect_ratio * scale_h)
        scale_h = scale_w / aspect_ratio;
    else if (scale_w < aspect_ratio * scale_h)
        scale_w = scale_h * aspect_ratio;

    cv::Mat affine_transform = GetWarpMatrix(center_x, center_y, scale_w, scale_h, net_w_, net_h_);
    cv::Mat affine_transform_reverse = GetWarpMatrix(center_x, center_y, scale_w, scale_h, net_w_, net_h_, 0.f, true);

    cv::Mat affine_image;
    cv::warpAffine(input_image, affine_image, affine_transform, cv::Size(net_w_, net_h_), cv::INTER_LINEAR);
    return {affine_image, affine_transform_reverse};
}

void HandPoseRtm::set_num_threads(int num_threads)
{
    if (num_threads > 0)
    {
        num_threads_ = num_threads;
        net_.opt.num_threads = num_threads_;
        ncnn::set_omp_num_threads(num_threads_);
    }
}

void HandPoseRtm::detect_pose(const cv::Mat &bgr, const cv::Rect &bbox, std::vector<HandKeypoint> &points)
{
    points.clear();
    if (bgr.empty())
        return;

    const auto crop_pair = preprocess(bgr, bbox);
    cv::Mat crop_mat = crop_pair.first;
    cv::Mat affine_transform_reverse = crop_pair.second;
    if (crop_mat.empty())
        return;

    ncnn::Mat in = ncnn::Mat::from_pixels(crop_mat.data, ncnn::Mat::PIXEL_BGR, net_w_, net_h_);
    in.substract_mean_normalize(mean_vals_, norm_vals_);

    ncnn::Extractor ex = net_.create_extractor();
    ex.set_light_mode(true);
    ex.input("in0", in);

    ncnn::Mat simcc_x, simcc_y;
    ex.extract("out0", simcc_x);
    ex.extract("out1", simcc_y);

    const int simcc_x_width = simcc_x.w;
    const int simcc_y_height = simcc_y.w;
    float *simcc_x_result = (float *)simcc_x;
    float *simcc_y_result = (float *)simcc_y;

    points.reserve(HAND_NUM_JOINTS);
    for (int i = 0; i < HAND_NUM_JOINTS; ++i)
    {
        auto x_iter = std::max_element(simcc_x_result + i * simcc_x_width,
                                       simcc_x_result + i * simcc_x_width + simcc_x_width);
        const int max_x_pos = static_cast<int>(std::distance(simcc_x_result + i * simcc_x_width, x_iter));
        const int pose_x = max_x_pos / 2;
        const float score_x = *x_iter;

        auto y_iter = std::max_element(simcc_y_result + i * simcc_y_height,
                                       simcc_y_result + i * simcc_y_height + simcc_y_height);
        const int max_y_pos = static_cast<int>(std::distance(simcc_y_result + i * simcc_y_height, y_iter));
        const int pose_y = max_y_pos / 2;
        const float score_y = *y_iter;

        HandKeypoint kp;
        kp.x = static_cast<float>(pose_x);
        kp.y = static_cast<float>(pose_y);
        kp.score = std::max(0.f, std::min(1.f, std::max(score_x, score_y)));
        points.push_back(kp);
    }

    for (auto &kp : points)
    {
        cv::Mat origin_point = (cv::Mat_<double>(3, 1) << kp.x, kp.y, 1.0);
        cv::Mat mapped = affine_transform_reverse * origin_point;
        kp.x = static_cast<float>(mapped.at<double>(0, 0));
        kp.y = static_cast<float>(mapped.at<double>(1, 0));
    }
}

int HandPoseRtm::draw(cv::Mat &bgr, const std::vector<HandKeypoint> &points) const
{
    static const int kEdges[][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 4},       {0, 5},  {5, 6},  {6, 7},  {7, 8},  {0, 9},
        {9, 10}, {10, 11}, {11, 12},           {0, 13}, {13, 14}, {14, 15}, {15, 16}, {0, 17},
        {17, 18}, {18, 19}, {19, 20},           {5, 9},  {9, 13}, {13, 17}};

    for (const auto &edge : kEdges)
    {
        const HandKeypoint &a = points[edge[0]];
        const HandKeypoint &b = points[edge[1]];
        if (a.score > 0.1f && b.score > 0.1f)
            cv::line(bgr, cv::Point(static_cast<int>(a.x), static_cast<int>(a.y)),
                     cv::Point(static_cast<int>(b.x), static_cast<int>(b.y)), cv::Scalar(0, 255, 0), 2);
    }
    for (const auto &kp : points)
    {
        if (kp.score > 0.1f)
            cv::circle(bgr, cv::Point(static_cast<int>(kp.x), static_cast<int>(kp.y)), 3, cv::Scalar(0, 0, 255), -1);
    }
    return 0;
}

void HandPoseRtm::reset_filters()
{
    joint_filters_ = OneEuroFilterJoints(HAND_NUM_JOINTS);
}
