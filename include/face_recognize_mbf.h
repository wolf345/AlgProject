#ifndef FACE_RECOGNIZE_MBF_H_
#define FACE_RECOGNIZE_MBF_H_

#include <net.h>

#include <opencv2/opencv.hpp>
#include <vector>

#include "face_detect_scrfd.h"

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
