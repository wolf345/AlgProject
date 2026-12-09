#include "face_liveness.h"

#include <algorithm>
#include <cmath>

namespace {

int cropScaledFace(const cv::Mat &src, const ScrfdFaceBox &box, float scale, int out_size, cv::Mat &dst)
{
    dst.release();
    if (src.empty() || out_size <= 0)
        return -1;

    const float box_w = box.x2 - box.x1;
    const float box_h = box.y2 - box.y1;
    if (box_w < 2.f || box_h < 2.f)
        return -1;

    const int src_w = src.cols;
    const int src_h = src.rows;
    const float max_w = static_cast<float>(src_w - 1) / box_w;
    const float max_h = static_cast<float>(src_h - 1) / box_h;
    const float used_scale = std::min(max_h, std::min(max_w, scale));

    const float new_width = box_w * used_scale;
    const float new_height = box_h * used_scale;
    const float center_x = box.x1 + box_w * 0.5f;
    const float center_y = box.y1 + box_h * 0.5f;

    float left = center_x - new_width * 0.5f;
    float top = center_y - new_height * 0.5f;
    float right = center_x + new_width * 0.5f;
    float bottom = center_y + new_height * 0.5f;

    if (left < 0.f)
    {
        right -= left;
        left = 0.f;
    }
    if (top < 0.f)
    {
        bottom -= top;
        top = 0.f;
    }
    if (right > static_cast<float>(src_w - 1))
    {
        left -= right - static_cast<float>(src_w - 1);
        right = static_cast<float>(src_w - 1);
    }
    if (bottom > static_cast<float>(src_h - 1))
    {
        top -= bottom - static_cast<float>(src_h - 1);
        bottom = static_cast<float>(src_h - 1);
    }

    const int x1 = std::max(0, std::min(static_cast<int>(left), src_w - 1));
    const int y1 = std::max(0, std::min(static_cast<int>(top), src_h - 1));
    const int x2 = std::max(0, std::min(static_cast<int>(right), src_w - 1));
    const int y2 = std::max(0, std::min(static_cast<int>(bottom), src_h - 1));
    if (x2 <= x1 || y2 <= y1)
        return -1;

    const cv::Rect roi(x1, y1, x2 - x1 + 1, y2 - y1 + 1);
    cv::resize(src(roi), dst, cv::Size(out_size, out_size), 0, 0, cv::INTER_LINEAR);
    return dst.empty() ? -1 : 0;
}

void softmaxIfNeeded(float probs[FACE_LIVENESS_NUM_CLASS])
{
    float sum = 0.f;
    for (int i = 0; i < FACE_LIVENESS_NUM_CLASS; ++i)
        sum += probs[i];
    if (sum > 0.5f && sum < 1.5f)
        return;

    float max_v = probs[0];
    for (int i = 1; i < FACE_LIVENESS_NUM_CLASS; ++i)
        max_v = std::max(max_v, probs[i]);
    float denom = 0.f;
    for (int i = 0; i < FACE_LIVENESS_NUM_CLASS; ++i)
    {
        probs[i] = std::exp(probs[i] - max_v);
        denom += probs[i];
    }
    if (denom <= 1e-12f)
        return;
    for (int i = 0; i < FACE_LIVENESS_NUM_CLASS; ++i)
        probs[i] /= denom;
}

} // namespace

FaceLiveness::FaceLiveness() = default;

FaceLiveness::~FaceLiveness()
{
    branch_v2_.net.clear();
    branch_v1se_.net.clear();
}

int FaceLiveness::loadBranch(Branch &branch, const char *paramPath, const char *binPath, float scale,
                             bool useGPU)
{
    branch.ready = false;
    branch.scale = scale;
    branch.net.clear();
    if (paramPath == nullptr || binPath == nullptr || paramPath[0] == '\0' || binPath[0] == '\0')
        return -1;

    branch.net.opt.use_vulkan_compute = useGPU;
    branch.net.opt.num_threads = numThreads;
    if (branch.net.load_param(paramPath) != 0)
        return -1;
    if (branch.net.load_model(binPath) != 0)
        return -1;
    branch.ready = true;
    return 0;
}

int FaceLiveness::loadModel(const char *v2Param, const char *v2Bin, const char *v1seParam, const char *v1seBin,
                            bool useGPU)
{
    hasGPU = useGPU;
    const int v2_ok = loadBranch(branch_v2_, v2Param, v2Bin, 2.7f, useGPU);
    const int v1se_ok = loadBranch(branch_v1se_, v1seParam, v1seBin, 4.0f, useGPU);
    return (v2_ok == 0 || v1se_ok == 0) ? 0 : -1;
}

int FaceLiveness::inferBranch(Branch &branch, const cv::Mat &srcImg, const ScrfdFaceBox &box, float probs[3])
{
    for (int i = 0; i < FACE_LIVENESS_NUM_CLASS; ++i)
        probs[i] = 0.f;
    if (!branch.ready)
        return -1;

    cv::Mat cropped;
    if (cropScaledFace(srcImg, box, branch.scale, inputSize, cropped) != 0)
        return -1;

    ncnn::Mat in = ncnn::Mat::from_pixels(cropped.data, ncnn::Mat::PIXEL_BGR, inputSize, inputSize);
    ncnn::Extractor ex = branch.net.create_extractor();
    ex.input("data", in);

    ncnn::Mat out;
    if (ex.extract("softmax", out) != 0)
        return -1;

    const int count = out.w * out.h * out.c;
    if (count < FACE_LIVENESS_NUM_CLASS)
        return -1;

    const float *ptr = out;
    for (int i = 0; i < FACE_LIVENESS_NUM_CLASS; ++i)
        probs[i] = ptr[i];
    softmaxIfNeeded(probs);
    return 0;
}

int FaceLiveness::predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceLivenessResult &result)
{
    result = FaceLivenessResult{};
    if (srcImg.empty())
        return -1;

    float sum[FACE_LIVENESS_NUM_CLASS] = {0.f, 0.f, 0.f};
    int used = 0;

    Branch *branches[2] = {&branch_v2_, &branch_v1se_};
    for (Branch *branch : branches)
    {
        float probs[FACE_LIVENESS_NUM_CLASS];
        if (inferBranch(*branch, srcImg, box, probs) != 0)
            continue;
        for (int i = 0; i < FACE_LIVENESS_NUM_CLASS; ++i)
            sum[i] += probs[i];
        ++used;
    }
    if (used == 0)
        return -1;

    int label = 0;
    for (int i = 1; i < FACE_LIVENESS_NUM_CLASS; ++i)
    {
        if (sum[i] > sum[label])
            label = i;
    }

    const float inv = 1.f / static_cast<float>(used);
    for (int i = 0; i < FACE_LIVENESS_NUM_CLASS; ++i)
        result.probs[i] = sum[i] * inv;
    result.label = label;
    result.score = result.probs[label];
    result.live_score = result.probs[FACE_LIVENESS_LABEL_REAL];
    result.is_live = label == FACE_LIVENESS_LABEL_REAL;
    result.valid = true;
    return 0;
}

const char *FaceLiveness::labelName(int label)
{
    switch (label)
    {
    case 0:
        return "打印";
    case 1:
        return "真人";
    case 2:
        return "翻拍";
    default:
        return "未知";
    }
}
