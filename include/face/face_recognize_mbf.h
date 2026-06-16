#ifndef FACE_RECOGNIZE_MBF_H_
#define FACE_RECOGNIZE_MBF_H_

/**
 * @file face_recognize_mbf.h
 * @brief 人脸识别特征提取（InsightFace buffalo_s / w600k_mbf）
 *
 * 基于 SCRFD 5 点做相似变换对齐，输出 512 维 L2 归一化特征向量。
 * 模型文件：w600k_mbf.param / w600k_mbf.bin
 */

#include <net.h>

#include <opencv2/opencv.hpp>
#include <vector>

#include "face_detect_scrfd.h"

/** 人脸特征向量维度 */
static const int FACE_RECOGNIZE_MBF_DIM = 512;

/**
 * buffalo_s / w600k_mbf ncnn 推理（pnnx 导出）
 * 输入 blob: in0（112x112 RGB，外部 Sub(127.5)/Mul(1/127.5)）
 * 输出 blob: out0（512 维人脸特征）
 */
class FaceRecognizeMbf
{
public:
    FaceRecognizeMbf();
    ~FaceRecognizeMbf();

    /** 加载 ncnn 模型，须在 extract 前调用 */
    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);

    /**
     * 基于检测框 5 点对齐后提取 L2 归一化特征。
     * @param box 须含有效 kps（左眼、右眼、鼻尖、左嘴角、右嘴角）
     */
    int extract(const cv::Mat &srcImg, const ScrfdFaceBox &box, std::vector<float> &embedding);

    /** 余弦相似度，输入须为 extract 返回的归一化向量 */
    static float cosineSimilarity(const std::vector<float> &feat1, const std::vector<float> &feat2);

private:
    ncnn::Net net;
    bool hasGPU = false;
    int numThreads = 4;
    int inputSize = 112;
};

#endif
