#include "yolo26m_reid.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc/imgproc.hpp>
#include <cpu.h>

namespace {

void l2Normalize(std::vector<float> &feat)
{
    double sum = 0.0;
    for (float v : feat)
        sum += static_cast<double>(v) * static_cast<double>(v);
    if (sum <= 1e-12)
        return;
    const float inv = static_cast<float>(1.0 / std::sqrt(sum));
    for (float &v : feat)
        v *= inv;
}

} // namespace

Yolo26mReid::Yolo26mReid() = default;
Yolo26mReid::~Yolo26mReid() = default;

int Yolo26mReid::loadModel(const char *param_path, const char *bin_path, bool use_gpu)
{
    use_gpu_ = use_gpu;
    net_.clear();
    ncnn::set_cpu_powersave(2);
    ncnn::set_omp_num_threads(num_threads_);

    net_.opt = ncnn::Option();
#if NCNN_VULKAN
    net_.opt.use_vulkan_compute = use_gpu_;
#endif
    net_.opt.num_threads = num_threads_;

    if (net_.load_param(param_path) != 0)
        return -1;
    if (net_.load_model(bin_path) != 0)
        return -2;
    return 0;
}

void Yolo26mReid::setNumThreads(int num_threads)
{
    if (num_threads > 0)
    {
        num_threads_ = num_threads;
        net_.opt.num_threads = num_threads_;
        ncnn::set_omp_num_threads(num_threads_);
    }
}

int Yolo26mReid::extractFromCrop(const cv::Mat &crop_bgr, std::vector<float> &embedding)
{
    embedding.clear();
    if (crop_bgr.empty())
        return -1;

    cv::Mat resized;
    if (crop_bgr.cols != input_size_ || crop_bgr.rows != input_size_)
        cv::resize(crop_bgr, resized, cv::Size(input_size_, input_size_));
    else
        resized = crop_bgr;

    ncnn::Mat in = ncnn::Mat::from_pixels(resized.data, ncnn::Mat::PIXEL_BGR, input_size_, input_size_);
    const float mean_vals[3] = {0.f, 0.f, 0.f};
    const float norm_vals[3] = {1.f / 255.f, 1.f / 255.f, 1.f / 255.f};
    in.substract_mean_normalize(mean_vals, norm_vals);

    ncnn::Extractor ex = net_.create_extractor();
    ex.set_light_mode(true);
    ex.input("in0", in);

    ncnn::Mat out;
    ex.extract("out0", out);

    if (out.w < YOLO26M_REID_DIM)
        return -3;

    const float *ptr = out;
    embedding.assign(ptr, ptr + YOLO26M_REID_DIM);
    l2Normalize(embedding);
    return 0;
}

int Yolo26mReid::extract(const cv::Mat &bgr, std::vector<float> &embedding)
{
    return extractFromCrop(bgr, embedding);
}

int Yolo26mReid::extract(const cv::Mat &bgr, const cv::Rect &box, std::vector<float> &embedding)
{
    if (bgr.empty())
        return -1;

    cv::Rect rect = box & cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (rect.width <= 0 || rect.height <= 0)
        return -1;

    return extractFromCrop(bgr(rect), embedding);
}

float Yolo26mReid::cosineSimilarity(const std::vector<float> &feat1, const std::vector<float> &feat2)
{
    if (feat1.size() != feat2.size() || feat1.empty())
        return 0.f;

    double dot = 0.0;
    for (size_t i = 0; i < feat1.size(); ++i)
        dot += static_cast<double>(feat1[i]) * static_cast<double>(feat2[i]);
    return static_cast<float>(dot);
}
