#ifndef FACE_ATTRIB_H_
#define FACE_ATTRIB_H_

/**
 * @file face_attrib.h
 * @brief 眼镜 / 口罩 / 墨镜（Qualcomm FaceAttribNet）
 *
 * 五个独立二分类头，概率互不归一，不能 argmax。
 * 顺序：左眼睁开、右眼睁开、眼镜、口罩、墨镜。判定阈值默认 0.5。
 */

#include <net.h>

#include <opencv2/opencv.hpp>

#include "face_detect_scrfd.h"

static const int FACE_ATTRIB_NUM = 5;
static const float FACE_ATTRIB_THRESHOLD = 0.5f;

struct FaceAttribResult
{
    bool valid = false;
    float left_eye_open = 0.f;
    float right_eye_open = 0.f;
    float eyeglasses = 0.f;
    float mask = 0.f;
    float sunglasses = 0.f;

    bool hasEyeglasses() const { return eyeglasses >= FACE_ATTRIB_THRESHOLD; }
    bool hasMask() const { return mask >= FACE_ATTRIB_THRESHOLD; }
    bool hasSunglasses() const { return sunglasses >= FACE_ATTRIB_THRESHOLD; }
};

/**
 * 输入 blob: in0（128x128 RGB，像素 /255，图内已含均值方差）
 * 输出 blob: out0（5 维概率）
 */
class FaceAttrib
{
public:
    FaceAttrib();
    ~FaceAttrib();

    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);
    int predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceAttribResult &result);

private:
    ncnn::Net net;
    bool hasGPU = false;
    int numThreads = 4;
    int inputSize = 128;
};

#endif
