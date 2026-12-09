#ifndef FACE_FASTFACE_H_
#define FACE_FASTFACE_H_

/**
 * @file face_fastface.h
 * @brief FastFace 性别 + 具体年龄（MobileNetV3 / EfficientNetV2-S）
 *
 * 用 SCRFD 的 5 点做 ArcFace 对齐。三套权重输入尺寸不同，输出相同：
 * 性别 2 维 logits（0 女，1 男），年龄是 0–100 岁分布的期望。
 */

#include <net.h>

#include <opencv2/opencv.hpp>

#include "face_detect_scrfd.h"

enum class FaceFastfaceVariant
{
    Large128 = 0,  ///< fastface-large-128，MobileNetV3-Large，默认
    Small112 = 1,  ///< fastface-small-112，MobileNetV3-Small
    TeacherV2s = 2 ///< fastface-teacher-v2s-128，EfficientNetV2-S
};

inline const char *faceFastfaceVariantName(FaceFastfaceVariant variant)
{
    switch (variant)
    {
    case FaceFastfaceVariant::Small112:
        return "fastface-small-112";
    case FaceFastfaceVariant::TeacherV2s:
        return "fastface-teacher-v2s-128";
    default:
        return "fastface-large-128";
    }
}

inline const char *faceFastfaceModelStem(FaceFastfaceVariant variant)
{
    switch (variant)
    {
    case FaceFastfaceVariant::Small112:
        return "fastface-small-112-opt";
    case FaceFastfaceVariant::TeacherV2s:
        return "fastface-teacher-v2s-128-opt";
    default:
        return "fastface-large-128-opt";
    }
}

inline int faceFastfaceInputSize(FaceFastfaceVariant variant)
{
    return variant == FaceFastfaceVariant::Small112 ? 112 : 128;
}

struct FaceFastfaceResult
{
    bool valid = false;
    /** 0=女，1=男 */
    int gender = 0;
    int age = 0;
    float age_raw = 0.f;
    float female_prob = 0.f;
    float male_prob = 0.f;
};

/**
 * 输入 blob: in0（对齐后的 RGB，ImageNet 均值方差）
 * 输出: out0 性别 logits，out1 是 0–100 岁的 101 维 logits。年龄取 softmax 期望。
 */
class FaceFastface
{
public:
    explicit FaceFastface(FaceFastfaceVariant variant = FaceFastfaceVariant::Large128);
    ~FaceFastface();

    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);
    int predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceFastfaceResult &result);

    FaceFastfaceVariant variant() const { return variant_; }

private:
    ncnn::Net net;
    FaceFastfaceVariant variant_ = FaceFastfaceVariant::Large128;
    bool hasGPU = false;
    int numThreads = 4;
    int inputSize = 128;
};

#endif
