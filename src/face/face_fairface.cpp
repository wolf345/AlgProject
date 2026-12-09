#include "face_fairface.h"

#include <algorithm>
#include <cmath>

namespace {

void softmaxRange(float *values, int begin, int end)
{
    float max_v = values[begin];
    for (int i = begin + 1; i < end; ++i)
        max_v = std::max(max_v, values[i]);
    float denom = 0.f;
    for (int i = begin; i < end; ++i)
    {
        values[i] = std::exp(values[i] - max_v);
        denom += values[i];
    }
    if (denom <= 1e-12f)
        return;
    for (int i = begin; i < end; ++i)
        values[i] /= denom;
}

int argmaxRange(const float *values, int begin, int end)
{
    int best = begin;
    for (int i = begin + 1; i < end; ++i)
    {
        if (values[i] > values[best])
            best = i;
    }
    return best;
}

float atIndex(const ncnn::Mat &blob, int index)
{
    if (blob.dims == 1)
        return blob[index];
    if (blob.dims == 2 && blob.h >= 1 && blob.w > index)
        return blob.row(0)[index];
    return blob[index];
}

} // namespace

FaceFairface::FaceFairface() = default;

FaceFairface::~FaceFairface() { net.clear(); }

int FaceFairface::loadModel(const char *paramPath, const char *binPath, bool useGPU)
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

int FaceFairface::predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceFairfaceResult &result)
{
    result = FaceFairfaceResult{};
    if (srcImg.empty())
        return -1;

    const float bw = box.x2 - box.x1;
    const float bh = box.y2 - box.y1;
    if (bw < 2.f || bh < 2.f)
        return -1;

    // 对齐官方 dlib get_face_chips 的 padding=0.25：四周各扩四分之一脸宽高
    const float margin = 0.25f;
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
    if (out.w * out.h * out.c < FACE_FAIRFACE_OUTPUT_DIM)
        return -1;

    float logits[FACE_FAIRFACE_OUTPUT_DIM];
    for (int i = 0; i < FACE_FAIRFACE_OUTPUT_DIM; ++i)
        logits[i] = atIndex(out, i);
    softmaxRange(logits, 0, FACE_FAIRFACE_RACE_NUM);
    softmaxRange(logits, FACE_FAIRFACE_RACE_NUM, FACE_FAIRFACE_RACE_NUM + FACE_FAIRFACE_GENDER_NUM);
    softmaxRange(logits, FACE_FAIRFACE_RACE_NUM + FACE_FAIRFACE_GENDER_NUM, FACE_FAIRFACE_OUTPUT_DIM);

    result.race = argmaxRange(logits, 0, FACE_FAIRFACE_RACE_NUM);
    result.gender = argmaxRange(logits, FACE_FAIRFACE_RACE_NUM, FACE_FAIRFACE_RACE_NUM + FACE_FAIRFACE_GENDER_NUM) -
                    FACE_FAIRFACE_RACE_NUM;
    result.age = argmaxRange(logits, FACE_FAIRFACE_RACE_NUM + FACE_FAIRFACE_GENDER_NUM, FACE_FAIRFACE_OUTPUT_DIM) -
                 (FACE_FAIRFACE_RACE_NUM + FACE_FAIRFACE_GENDER_NUM);
    for (int i = 0; i < FACE_FAIRFACE_RACE_NUM; ++i)
        result.race_prob[i] = logits[i];
    for (int i = 0; i < FACE_FAIRFACE_GENDER_NUM; ++i)
        result.gender_prob[i] = logits[FACE_FAIRFACE_RACE_NUM + i];
    for (int i = 0; i < FACE_FAIRFACE_AGE_NUM; ++i)
        result.age_prob[i] = logits[FACE_FAIRFACE_RACE_NUM + FACE_FAIRFACE_GENDER_NUM + i];
    result.valid = true;
    return 0;
}
