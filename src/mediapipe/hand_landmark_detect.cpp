#include "hand_landmark_detect.h"

#include <cpu.h>
#include <gpu.h>

#ifdef ANDROID_PLATFORM
#include <android/log.h>
#endif

MpHandLandmarkDetect::MpHandLandmarkDetect() = default;

MpHandLandmarkDetect::~MpHandLandmarkDetect() = default;

int MpHandLandmarkDetect::loadModel(const char *paramPath, const char *binPath, bool useGPU)
{
    net_.clear();
    hasGPU_ = useGPU;

#ifdef ANDROID_PLATFORM
    if (useGPU)
        ncnn::create_gpu_instance();
#endif

    net_.opt = ncnn::Option();
    net_.opt.num_threads = numThreads_;
#if NCNN_VULKAN
    net_.opt.use_vulkan_compute = useGPU;
#endif

    if (net_.load_param(paramPath) != 0)
        return -1;
    if (net_.load_model(binPath) != 0)
        return -1;

    return 0;
}

void MpHandLandmarkDetect::setNumThreads(int num_threads)
{
    if (num_threads > 0)
    {
        numThreads_ = num_threads;
        net_.opt.num_threads = num_threads;
    }
}

float MpHandLandmarkDetect::detect(const cv::Mat &rgb, const cv::Mat &trans_mat_inv,
                                   std::vector<cv::Point2f> &landmarks)
{
    landmarks.clear();

    ncnn::Mat in = ncnn::Mat::from_pixels(rgb.data, ncnn::Mat::PIXEL_RGB, rgb.cols, rgb.rows);
    const float norm_vals[3] = {1 / 255.f, 1 / 255.f, 1 / 255.f};
    in.substract_mean_normalize(nullptr, norm_vals);

    ncnn::Mat points, score;
    ncnn::Extractor ex = net_.create_extractor();
    ex.input("input", in);
    ex.extract("points", points);
    ex.extract("score", score);

    const float *points_data = points;
    const float *score_data = score;

    landmarks.reserve(21);
    for (int i = 0; i < 21; ++i)
    {
        const float x = points_data[i * 3];
        const float y = points_data[i * 3 + 1];
        cv::Point2f pt;
        pt.x = x * trans_mat_inv.at<double>(0, 0) + y * trans_mat_inv.at<double>(0, 1) +
               trans_mat_inv.at<double>(0, 2);
        pt.y = x * trans_mat_inv.at<double>(1, 0) + y * trans_mat_inv.at<double>(1, 1) +
               trans_mat_inv.at<double>(1, 2);
        landmarks.push_back(pt);
    }

    return score_data[0];
}
