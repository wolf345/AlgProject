#ifndef FACE_RECOGNIZE_MBF_H_
#define FACE_RECOGNIZE_MBF_H_

/**
 * @file face_recognize_mbf.h
 * @brief 人脸识别特征提取（InsightFace ArcFace）
 *
 * 基于 SCRFD 5 点做相似变换对齐，输出 512 维 L2 归一化特征向量。
 * buffalo_s 的 w600k_mbf 与 buffalo_m/l 的 w600k_r50 共用同一套预处理和输出，
 * 只是骨干不同。两套特征不能互相比对。
 */

#include <net.h>

#include <opencv2/opencv.hpp>
#include <vector>

#include "face_detect_scrfd.h"

/** 人脸特征向量维度 */
static const int FACE_RECOGNIZE_MBF_DIM = 512;

/** 识别骨干。预处理、维度、比对方式相同，权重不能混用。 */
enum class FaceRecognizeVariant
{
    Mbf = 0, ///< buffalo_s / w600k_mbf，MobileFaceNet
    R50 = 1, ///< buffalo_m、buffalo_l / w600k_r50，ResNet50
};

inline const char *faceRecognizeVariantName(FaceRecognizeVariant variant)
{
    return variant == FaceRecognizeVariant::R50 ? "w600k_r50" : "w600k_mbf";
}

/** models/face/ 下的部署文件名（不含目录），如 w600k_r50-opt */
inline const char *faceRecognizeModelStem(FaceRecognizeVariant variant)
{
    return variant == FaceRecognizeVariant::R50 ? "w600k_r50-opt" : "w600k_mbf-opt";
}

/**
 * ArcFace ncnn 推理（pnnx 导出）。类名保留 Mbf，r50 走同一个 loadModel。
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
