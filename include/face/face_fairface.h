#ifndef FACE_FAIRFACE_H_
#define FACE_FAIRFACE_H_

/**
 * @file face_fairface.h
 * @brief FairFace ResNet34：人种 7 类、性别、年龄段
 *
 * 检测框四周外扩 0.25 后拉到 224×224 RGB，ImageNet 均值方差。
 * 输出 18 维 logits，三段各自 softmax：0–6 人种，7–8 性别，9–17 年龄段。
 */

#include <net.h>

#include <opencv2/opencv.hpp>

#include "face_detect_scrfd.h"

static const int FACE_FAIRFACE_RACE_NUM = 7;
static const int FACE_FAIRFACE_GENDER_NUM = 2;
static const int FACE_FAIRFACE_AGE_NUM = 9;
static const int FACE_FAIRFACE_OUTPUT_DIM = 18;

static const char *const FACE_FAIRFACE_RACE_EN[FACE_FAIRFACE_RACE_NUM] = {
    "White", "Black", "Latino", "EastAsian", "SEAsian", "Indian", "MidEast",
};
static const char *const FACE_FAIRFACE_RACE_ZH[FACE_FAIRFACE_RACE_NUM] = {
    "白人", "黑人", "拉丁裔", "东亚", "东南亚", "印度裔", "中东",
};
static const char *const FACE_FAIRFACE_GENDER_ZH[FACE_FAIRFACE_GENDER_NUM] = {"男", "女"};
static const char *const FACE_FAIRFACE_AGE[FACE_FAIRFACE_AGE_NUM] = {
    "0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+",
};

struct FaceFairfaceResult
{
    bool valid = false;
    int race = -1;
    int gender = -1;
    int age = -1;
    float race_prob[FACE_FAIRFACE_RACE_NUM] = {};
    float gender_prob[FACE_FAIRFACE_GENDER_NUM] = {};
    float age_prob[FACE_FAIRFACE_AGE_NUM] = {};
};

/**
 * 输入 blob: in0（224×224 RGB，ImageNet 归一化）
 * 输出 blob: out0（18 维 logits）
 */
class FaceFairface
{
public:
    FaceFairface();
    ~FaceFairface();

    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);
    int predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceFairfaceResult &result);

private:
    ncnn::Net net;
    bool hasGPU = false;
    int numThreads = 4;
    int inputSize = 224;
};

#endif
