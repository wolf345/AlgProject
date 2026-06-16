#include "face_landmark_2d106.h"

#include <algorithm>
#include <cmath>

namespace {

cv::Mat buildCropAffine(const cv::Point2f &center, float scale, int output_size)
{
    cv::Mat m = (cv::Mat_<float>(2, 3) << scale, 0.f, output_size * 0.5f - scale * center.x, 0.f, scale,
                 output_size * 0.5f - scale * center.y);
    return m;
}

void mapLandmarksToOriginal(const cv::Mat &inv_affine, std::vector<FaceLandmark2d106Point> &landmarks)
{
    for (auto &pt : landmarks)
    {
        const float x = inv_affine.at<float>(0, 0) * pt.x + inv_affine.at<float>(0, 1) * pt.y +
                        inv_affine.at<float>(0, 2);
        const float y = inv_affine.at<float>(1, 0) * pt.x + inv_affine.at<float>(1, 1) * pt.y +
                        inv_affine.at<float>(1, 2);
        pt.x = x;
        pt.y = y;
    }
}

} // namespace

FaceLandmark2d106::FaceLandmark2d106() = default;

FaceLandmark2d106::~FaceLandmark2d106() { net.clear(); }

int FaceLandmark2d106::loadModel(const char *paramPath, const char *binPath, bool useGPU)
{
    net.clear();
    hasGPU = useGPU;
    net.opt.use_vulkan_compute = useGPU;
    net.opt.num_threads = numThreads;

    if (net.load_param(paramPath) != 0)
        return -1;
    if (net.load_model(binPath) != 0)
        return -1;
    return 0;
}

int FaceLandmark2d106::detect(const cv::Mat &srcImg, const ScrfdFaceBox &box,
                              std::vector<FaceLandmark2d106Point> &landmarks)
{
    landmarks.clear();
    if (srcImg.empty())
        return -1;

    const float bw = box.x2 - box.x1;
    const float bh = box.y2 - box.y1;
    if (bw <= 0.f || bh <= 0.f)
        return -1;

    const cv::Point2f center((box.x1 + box.x2) * 0.5f, (box.y1 + box.y2) * 0.5f);
    const float scale = static_cast<float>(inputSize) / (std::max(bw, bh) * 1.5f);

    const cv::Mat affine = buildCropAffine(center, scale, inputSize);
    cv::Mat cropped;
    cv::warpAffine(srcImg, cropped, affine, cv::Size(inputSize, inputSize), cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    ncnn::Mat in =
        ncnn::Mat::from_pixels(cropped.data, ncnn::Mat::PIXEL_BGR2RGB, inputSize, inputSize);

    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", in);

    ncnn::Mat out;
    ex.extract("out0", out);

    if (out.w < FACE_LANDMARK_2D106_NUM * 2)
        return -1;

    const float *ptr = out;
    const float half = static_cast<float>(inputSize) * 0.5f;
    landmarks.resize(FACE_LANDMARK_2D106_NUM);
    for (int i = 0; i < FACE_LANDMARK_2D106_NUM; ++i)
    {
        float x = (ptr[i * 2 + 0] + 1.f) * half;
        float y = (ptr[i * 2 + 1] + 1.f) * half;
        landmarks[static_cast<size_t>(i)] = {x, y};
    }

    cv::Mat inv_affine;
    cv::invertAffineTransform(affine, inv_affine);
    mapLandmarksToOriginal(inv_affine, landmarks);

    const int width = srcImg.cols;
    const int height = srcImg.rows;
    for (auto &pt : landmarks)
    {
        pt.x = std::max(0.f, std::min(pt.x, static_cast<float>(width - 1)));
        pt.y = std::max(0.f, std::min(pt.y, static_cast<float>(height - 1)));
    }
    return 0;
}
