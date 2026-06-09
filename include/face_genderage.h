#ifndef FACE_GENDERAGE_H_
#define FACE_GENDERAGE_H_

#include <net.h>

#include <opencv2/opencv.hpp>

#include "face_detect_scrfd.h"

static const int FACE_GENDERAGE_OUTPUT_DIM = 3;

struct FaceGenderAgeResult
{
    bool valid = false;
    /** 0=女，1=男 */
    int gender = 0;
    int age = 0;
    float female_score = 0.f;
    float male_score = 0.f;
    float age_raw = 0.f;
};

/**
 * buffalo_s / genderage ncnn 推理（pnnx 导出）
 * 输入 blob: in0（96x96 RGB 0~255，图内含 Sub/Mul 归一化）
 * 输出 blob: out0（3 维：女/男 logits + 年龄回归，年龄 = round(out[2]*100)）
 */
class FaceGenderAge
{
public:
    FaceGenderAge();
    ~FaceGenderAge();

    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);

    /**
     * 基于人脸框估计性别与年龄（松散裁剪，与 InsightFace 一致）。
     * @param box 原图像素坐标人脸框
     */
    int predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceGenderAgeResult &result);

private:
    ncnn::Net net;
    bool hasGPU = false;
    int numThreads = 4;
    int inputSize = 96;
};

#endif
