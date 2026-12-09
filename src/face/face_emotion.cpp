#include "face_emotion.h"

#include <algorithm>
#include <cmath>

namespace {

void softmax(float *probs, int n)
{
    float max_v = probs[0];
    for (int i = 1; i < n; ++i)
        max_v = std::max(max_v, probs[i]);
    float denom = 0.f;
    for (int i = 0; i < n; ++i)
    {
        probs[i] = std::exp(probs[i] - max_v);
        denom += probs[i];
    }
    if (denom <= 1e-12f)
        return;
    for (int i = 0; i < n; ++i)
        probs[i] /= denom;
}

} // namespace

FaceEmotion::FaceEmotion() = default;

FaceEmotion::~FaceEmotion() { net.clear(); }

int FaceEmotion::loadModel(const char *paramPath, const char *binPath, bool useGPU)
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

int FaceEmotion::predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceEmotionResult &result)
{
    result = FaceEmotionResult{};
    if (srcImg.empty())
        return -1;

    const float bw = box.x2 - box.x1;
    const float bh = box.y2 - box.y1;
    if (bw < 2.f || bh < 2.f)
        return -1;

    const float margin = 0.1f;
    int x1 = static_cast<int>(std::floor(box.x1 - bw * margin));
    int y1 = static_cast<int>(std::floor(box.y1 - bh * margin));
    int x2 = static_cast<int>(std::ceil(box.x2 + bw * margin));
    int y2 = static_cast<int>(std::ceil(box.y2 + bh * margin));
    x1 = std::max(0, x1);
    y1 = std::max(0, y1);
    x2 = std::min(srcImg.cols, x2);
    y2 = std::min(srcImg.rows, y2);
    if (x2 <= x1 || y2 <= y1)
        return -1;

    cv::Mat cropped;
    cv::resize(srcImg(cv::Rect(x1, y1, x2 - x1, y2 - y1)), cropped, cv::Size(inputSize, inputSize), 0, 0,
               cv::INTER_LINEAR);

    ncnn::Mat in = ncnn::Mat::from_pixels(cropped.data, ncnn::Mat::PIXEL_BGR2RGB, inputSize, inputSize);
    const float mean_vals[3] = {255.f * 0.485f, 255.f * 0.456f, 255.f * 0.406f};
    const float norm_vals[3] = {1.f / (255.f * 0.229f), 1.f / (255.f * 0.224f), 1.f / (255.f * 0.225f)};
    in.substract_mean_normalize(mean_vals, norm_vals);

    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", in);
    ncnn::Mat out;
    if (ex.extract("out0", out) != 0)
        return -1;

    const int count = out.w * out.h * out.c;
    if (count < FACE_EMOTION_NUM_CLASS)
        return -1;

    const float *ptr = out;
    int label = 0;
    for (int i = 0; i < FACE_EMOTION_NUM_CLASS; ++i)
    {
        result.probs[i] = ptr[i];
        if (result.probs[i] > result.probs[label])
            label = i;
    }
    softmax(result.probs, FACE_EMOTION_NUM_CLASS);
    label = 0;
    for (int i = 1; i < FACE_EMOTION_NUM_CLASS; ++i)
    {
        if (result.probs[i] > result.probs[label])
            label = i;
    }
    result.label = label;
    result.score = result.probs[label];
    result.valid = true;
    return 0;
}

const char *FaceEmotion::labelName(int label)
{
    static const char *kNames[FACE_EMOTION_NUM_CLASS] = {
        "生气", "轻蔑", "厌恶", "恐惧", "高兴", "平静", "悲伤", "惊讶",
    };
    if (label < 0 || label >= FACE_EMOTION_NUM_CLASS)
        return "未知";
    return kNames[label];
}
