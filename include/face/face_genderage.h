#ifndef FACE_GENDERAGE_H_
#define FACE_GENDERAGE_H_

/**
 * @file face_genderage.h
 * @brief 人脸性别与年龄估计（InsightFace buffalo_s / genderage）
 *
 * 依赖 FaceDetectScrfd 提供的人脸框，输入 96×96 裁剪区域。
 * 模型文件：genderage.param / genderage.bin
 */

#include <net.h>

#include <opencv2/opencv.hpp>

#include "face_detect_scrfd.h"

/** 模型原始输出维度：女/男 logits + 年龄回归 */
static const int FACE_GENDERAGE_OUTPUT_DIM = 3;

/** 单张人脸的性别年龄预测结果 */
struct FaceGenderAgeResult
{
    bool valid = false;       ///< 预测是否有效
    /** 0=女，1=男 */
    int gender = 0;
    int age = 0;              ///< 年龄（岁），由 age_raw 四舍五入
    float female_score = 0.f; ///< 女性 logit
    float male_score = 0.f;   ///< 男性 logit
    float age_raw = 0.f;      ///< 原始年龄回归值，实际年龄 ≈ round(age_raw * 100)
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

    /** 加载 ncnn 模型，须在 predict 前调用 */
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
