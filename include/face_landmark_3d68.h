#ifndef FACE_LANDMARK_3D68_H_
#define FACE_LANDMARK_3D68_H_

#include <net.h>

#include <opencv2/opencv.hpp>
#include <vector>

#include "face_detect_scrfd.h"

static const int FACE_LANDMARK_3D68_NUM = 68;

struct FaceLandmark3d68Point
{
    float x;
    float y;
    float z;
};

/** pitch / yaw / roll，单位：度 */
struct FaceHeadPose
{
    float pitch;
    float yaw;
    float roll;
};

/**
 * buffalo_s / 1k3d68 ncnn 推理（pnnx 导出）
 * 输入 blob: in0（192x192 RGB 0~255，图内含 BatchNorm 归一化）
 * 输出 blob: out0（3309 = 1103 点 × 3，取最后 68 点）
 */
class FaceLandmark3d68
{
public:
    FaceLandmark3d68();
    ~FaceLandmark3d68();

    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);

    /**
     * 基于人脸框推理 68 点 3D 关键点及头部姿态。
     * @param box 原图像素坐标人脸框
     */
    int detect(const cv::Mat &srcImg, const ScrfdFaceBox &box,
               std::vector<FaceLandmark3d68Point> &landmarks, FaceHeadPose *pose = nullptr);

private:
    ncnn::Net net;
    bool hasGPU = false;
    int numThreads = 4;
    int inputSize = 192;
};

#endif
