#include "face_age_gender_retail.h"

#include <algorithm>
#include <cmath>

namespace {

float atIndex(const ncnn::Mat &blob, int index)
{
    if (blob.dims == 1)
        return blob[index];
    if (blob.dims == 2 && blob.h >= 1 && blob.w > index)
        return blob.row(0)[index];
    return blob[index];
}

} // namespace

FaceAgeGenderRetail::FaceAgeGenderRetail() = default;

FaceAgeGenderRetail::~FaceAgeGenderRetail() { net.clear(); }

int FaceAgeGenderRetail::loadModel(const char *paramPath, const char *binPath, bool useGPU)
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

int FaceAgeGenderRetail::predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceAgeGenderRetailResult &result)
{
    result = FaceAgeGenderRetailResult{};
    if (srcImg.empty())
        return -1;

    const int x1 = std::max(0, static_cast<int>(std::floor(box.x1)));
    const int y1 = std::max(0, static_cast<int>(std::floor(box.y1)));
    const int x2 = std::min(srcImg.cols, static_cast<int>(std::ceil(box.x2)));
    const int y2 = std::min(srcImg.rows, static_cast<int>(std::ceil(box.y2)));
    if (x2 - x1 < 2 || y2 - y1 < 2)
        return -1;

    cv::Mat face;
    cv::resize(srcImg(cv::Rect(x1, y1, x2 - x1, y2 - y1)), face, cv::Size(inputSize, inputSize), 0, 0,
               cv::INTER_LINEAR);

    ncnn::Mat in = ncnn::Mat::from_pixels(face.data, ncnn::Mat::PIXEL_BGR, inputSize, inputSize);

    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", in);

    ncnn::Mat gender_blob;
    ncnn::Mat age_blob;
    if (ex.extract("out0", gender_blob) != 0)
        return -1;
    if (ex.extract("out1", age_blob) != 0)
        return -1;
    if (gender_blob.w * gender_blob.h * gender_blob.c < 2 || age_blob.w * age_blob.h * age_blob.c < 1)
        return -1;

    result.female_prob = atIndex(gender_blob, 0);
    result.male_prob = atIndex(gender_blob, 1);
    result.gender = result.male_prob > result.female_prob ? 1 : 0;
    result.age_raw = atIndex(age_blob, 0) * 100.f;
    result.age = std::max(0, static_cast<int>(std::lround(result.age_raw)));
    result.valid = true;
    return 0;
}
