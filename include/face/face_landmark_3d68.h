#ifndef FACE_LANDMARK_3D68_H_
#define FACE_LANDMARK_3D68_H_

/**
 * @file face_landmark_3d68.h
 * @brief 人脸 68 点 3D 关键点与头部姿态（InsightFace buffalo_s / 1k3d68）
 *
 * 输出 3D 关键点及 pitch/yaw/roll 欧拉角。
 * 模型文件：1k3d68.param / 1k3d68.bin
 */

#include <net.h>

#include <opencv2/opencv.hpp>
#include <vector>

#include "face_detect_scrfd.h"

/** 3D 关键点数量 */
static const int FACE_LANDMARK_3D68_NUM = 68;

/** 单个 3D 关键点 */
struct FaceLandmark3d68Point
{
    float x; ///< 横坐标（原图像素）
    float y; ///< 纵坐标（原图像素）
    float z; ///< 深度（相对值）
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

    /** 加载 ncnn 模型，须在 detect 前调用 */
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
