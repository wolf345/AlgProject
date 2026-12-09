#include "face_attrib.h"

#include <algorithm>
#include <cmath>

namespace {

cv::Mat letterbox(const cv::Mat &image, int dst_size)
{
    const int h = image.rows;
    const int w = image.cols;
    const float scale = std::min(static_cast<float>(dst_size) / static_cast<float>(h),
                                  static_cast<float>(dst_size) / static_cast<float>(w));
    int new_h = static_cast<int>(std::floor(h * scale));
    int new_w = static_cast<int>(std::floor(w * scale));
    if (static_cast<float>(dst_size) / static_cast<float>(h) < static_cast<float>(dst_size) / static_cast<float>(w))
        new_h = dst_size;
    else
        new_w = dst_size;
    new_h = std::max(1, std::min(dst_size, new_h));
    new_w = std::max(1, std::min(dst_size, new_w));

    cv::Mat resized;
    const int interp = scale < 1.f ? cv::INTER_AREA : cv::INTER_LINEAR;
    cv::resize(image, resized, cv::Size(new_w, new_h), 0, 0, interp);

    cv::Mat canvas(dst_size, dst_size, image.type(), cv::Scalar(0, 0, 0));
    const int top = (dst_size - new_h) / 2;
    const int left = (dst_size - new_w) / 2;
    resized.copyTo(canvas(cv::Rect(left, top, new_w, new_h)));
    return canvas;
}

void sigmoidInplace(float *v, int n)
{
    for (int i = 0; i < n; ++i)
        v[i] = 1.f / (1.f + std::exp(-v[i]));
}

} // namespace

FaceAttrib::FaceAttrib() = default;

FaceAttrib::~FaceAttrib() { net.clear(); }

int FaceAttrib::loadModel(const char *paramPath, const char *binPath, bool useGPU)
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

int FaceAttrib::predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceAttribResult &result)
{
    result = FaceAttribResult{};
    if (srcImg.empty())
        return -1;

    int x1 = static_cast<int>(std::round(box.x1));
    int y1 = static_cast<int>(std::round(box.y1));
    int x2 = static_cast<int>(std::round(box.x2));
    int y2 = static_cast<int>(std::round(box.y2));
    x1 = std::max(0, std::min(x1, srcImg.cols - 1));
    y1 = std::max(0, std::min(y1, srcImg.rows - 1));
    x2 = std::max(0, std::min(x2, srcImg.cols));
    y2 = std::max(0, std::min(y2, srcImg.rows));
    if (x2 <= x1 || y2 <= y1)
        return -1;

    const cv::Mat crop = srcImg(cv::Rect(x1, y1, x2 - x1, y2 - y1));
    const cv::Mat padded = letterbox(crop, inputSize);

    ncnn::Mat in = ncnn::Mat::from_pixels(padded.data, ncnn::Mat::PIXEL_BGR2RGB, inputSize, inputSize);
    const float norm_vals[3] = {1.f / 255.f, 1.f / 255.f, 1.f / 255.f};
    in.substract_mean_normalize(nullptr, norm_vals);

    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", in);
    ncnn::Mat out;
    if (ex.extract("out0", out) != 0)
        return -1;
    if (out.w * out.h * out.c < FACE_ATTRIB_NUM)
        return -1;

    float probs[FACE_ATTRIB_NUM];
    const float *ptr = out;
    bool looks_like_logit = false;
    for (int i = 0; i < FACE_ATTRIB_NUM; ++i)
    {
        probs[i] = ptr[i];
        if (probs[i] < -0.01f || probs[i] > 1.01f)
            looks_like_logit = true;
    }
    if (looks_like_logit)
        sigmoidInplace(probs, FACE_ATTRIB_NUM);

    result.left_eye_open = probs[0];
    result.right_eye_open = probs[1];
    result.eyeglasses = probs[2];
    result.mask = probs[3];
    result.sunglasses = probs[4];
    result.valid = true;
    return 0;
}
