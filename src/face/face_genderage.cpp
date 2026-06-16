#include "face_genderage.h"

#include <algorithm>
#include <cmath>

namespace {

cv::Mat buildCropAffine(const cv::Point2f &center, float scale, int output_size)
{
    cv::Mat m = (cv::Mat_<float>(2, 3) << scale, 0.f, output_size * 0.5f - scale * center.x, 0.f, scale,
                 output_size * 0.5f - scale * center.y);
    return m;
}

} // namespace

FaceGenderAge::FaceGenderAge() = default;

FaceGenderAge::~FaceGenderAge() { net.clear(); }

int FaceGenderAge::loadModel(const char *paramPath, const char *binPath, bool useGPU)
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

int FaceGenderAge::predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceGenderAgeResult &result)
{
    result = FaceGenderAgeResult{};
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

    if (out.w < FACE_GENDERAGE_OUTPUT_DIM)
        return -1;

    const float *ptr = out;
    result.female_score = ptr[0];
    result.male_score = ptr[1];
    result.age_raw = ptr[2];
    result.gender = (result.male_score > result.female_score) ? 1 : 0;
    result.age = static_cast<int>(std::lround(result.age_raw * 100.f));
    result.age = std::max(0, result.age);
    result.valid = true;
    return 0;
}
