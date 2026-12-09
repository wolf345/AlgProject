#ifndef FACE_AGE_GENDER_RETAIL_H_
#define FACE_AGE_GENDER_RETAIL_H_

/**
 * @file face_age_gender_retail.h
 * @brief OpenVINO age-gender-recognition-retail-0013
 *
 * 检测框直接拉到 62×62 BGR，像素保持 0–255，网络内部不再做 ImageNet 归一化。
 * 性别已经是 softmax，顺序为女、男。年龄输出是岁数 / 100，覆盖大约 18–75 岁。
 */

#include <net.h>

#include <opencv2/opencv.hpp>

#include "face_detect_scrfd.h"

struct FaceAgeGenderRetailResult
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
 * 输入 blob: in0（62×62 BGR，0–255）
 * 输出: out0 性别概率 [女, 男]，out1 年龄 / 100
 */
class FaceAgeGenderRetail
{
public:
    FaceAgeGenderRetail();
    ~FaceAgeGenderRetail();

    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);
    int predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceAgeGenderRetailResult &result);

private:
    ncnn::Net net;
    bool hasGPU = false;
    int numThreads = 4;
    int inputSize = 62;
};

#endif
