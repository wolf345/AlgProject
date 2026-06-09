#ifndef FACE_LANDMARK_2D106_H_
#define FACE_LANDMARK_2D106_H_

#include <net.h>

#include <opencv2/opencv.hpp>
#include <vector>

#include "face_detect_scrfd.h"

static const int FACE_LANDMARK_2D106_NUM = 106;

struct FaceLandmark2d106Point
{
    float x;
    float y;
};

/**
 * buffalo_s / 2d106det ncnn 推理（pnnx 导出）
 * 输入 blob: in0（192x192 RGB 0~255，图内含 Sub/Mul 归一化）
 * 输出 blob: out0（212 = 106 点 × 2，范围约 [-1, 1]）
 */
class FaceLandmark2d106
{
public:
    FaceLandmark2d106();
    ~FaceLandmark2d106();

    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);

    /**
     * 基于人脸框在原图上推理 106 点关键点。
     * @param box 原图像素坐标人脸框
     */
    int detect(const cv::Mat &srcImg, const ScrfdFaceBox &box,
               std::vector<FaceLandmark2d106Point> &landmarks);

private:
    ncnn::Net net;
    bool hasGPU = false;
    int numThreads = 4;
    int inputSize = 192;
};

#endif
