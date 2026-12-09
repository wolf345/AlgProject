#include "face_mivolo.h"

#include <algorithm>
#include <cmath>

namespace {

cv::Mat letterbox(const cv::Mat &bgr, int size)
{
    const int height = bgr.rows;
    const int width = bgr.cols;
    if (height == size && width == size)
        return bgr;

    const float scale = std::min(static_cast<float>(size) / static_cast<float>(height),
                                  static_cast<float>(size) / static_cast<float>(width));
    const int new_w = static_cast<int>(std::round(width * scale));
    const int new_h = static_cast<int>(std::round(height * scale));
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    const float dw = (size - new_w) * 0.5f;
    const float dh = (size - new_h) * 0.5f;
    const int top = static_cast<int>(std::round(dh - 0.1f));
    const int bottom = static_cast<int>(std::round(dh + 0.1f));
    const int left = static_cast<int>(std::round(dw - 0.1f));
    const int right = static_cast<int>(std::round(dw + 0.1f));

    cv::Mat out;
    cv::copyMakeBorder(resized, out, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    if (out.cols != size || out.rows != size)
        cv::resize(out, out, cv::Size(size, size), 0, 0, cv::INTER_LINEAR);
    return out;
}

float atIndex(const ncnn::Mat &blob, int index)
{
    if (blob.dims == 1)
        return blob[index];
    if (blob.dims == 2 && blob.h >= 1 && blob.w > index)
        return blob.row(0)[index];
    return blob[index];
}

void softmax2(float &a, float &b)
{
    const float m = std::max(a, b);
    a = std::exp(a - m);
    b = std::exp(b - m);
    const float s = a + b;
    if (s <= 1e-12f)
        return;
    a /= s;
    b /= s;
}

} // namespace

FaceMivolo::FaceMivolo() = default;

FaceMivolo::~FaceMivolo() { net.clear(); }

int FaceMivolo::loadModel(const char *paramPath, const char *binPath, bool useGPU)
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

int FaceMivolo::predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceMivoloResult &result)
{
    result = FaceMivoloResult{};
    if (srcImg.empty())
        return -1;

    const int x1 = std::max(0, static_cast<int>(std::floor(box.x1)));
    const int y1 = std::max(0, static_cast<int>(std::floor(box.y1)));
    const int x2 = std::min(srcImg.cols, static_cast<int>(std::ceil(box.x2)));
    const int y2 = std::min(srcImg.rows, static_cast<int>(std::ceil(box.y2)));
    if (x2 - x1 < 2 || y2 - y1 < 2)
        return -1;

    const cv::Mat face_bgr = letterbox(srcImg(cv::Rect(x1, y1, x2 - x1, y2 - y1)), inputSize);
    ncnn::Mat face = ncnn::Mat::from_pixels(face_bgr.data, ncnn::Mat::PIXEL_BGR2RGB, inputSize, inputSize);
    const float mean_vals[3] = {255.f * 0.485f, 255.f * 0.456f, 255.f * 0.406f};
    const float norm_vals[3] = {1.f / (255.f * 0.229f), 1.f / (255.f * 0.224f), 1.f / (255.f * 0.225f)};
    face.substract_mean_normalize(mean_vals, norm_vals);

    ncnn::Mat in(inputSize, inputSize, 6);
    const int plane = inputSize * inputSize;
    for (int c = 0; c < 3; ++c)
    {
        const float *src = face.channel(c);
        float *dst = in.channel(c);
        for (int i = 0; i < plane; ++i)
            dst[i] = src[i];

        // 缺失人体：对全 0 图做 ImageNet 归一化，得到常数 -mean/std
        const float empty = (0.f - mean_vals[c]) * norm_vals[c];
        float *body = in.channel(c + 3);
        for (int i = 0; i < plane; ++i)
            body[i] = empty;
    }

    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", in);

    ncnn::Mat out;
    if (ex.extract("out0", out) != 0)
        return -1;
    if (out.w * out.h * out.c < 3)
        return -1;

    float male = atIndex(out, 0);
    float female = atIndex(out, 1);
    softmax2(male, female);

    result.male_prob = male;
    result.female_prob = female;
    result.gender = male > female ? 1 : 0;
    const float age_raw_head = atIndex(out, 2);
    result.age_raw = age_raw_head * 122.f + 61.f;
    result.age = std::max(0, static_cast<int>(std::lround(result.age_raw)));
    result.valid = true;
    return 0;
}
