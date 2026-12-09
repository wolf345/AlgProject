#ifndef FACE_EMOTION_H_
#define FACE_EMOTION_H_

/**
 * @file face_emotion.h
 * @brief 人脸表情（HSEmotion / EfficientNet-B0，AffectNet 8 类）
 *
 * 模型：enet_b0_8_best_afew，输入 224x224 RGB，ImageNet 均值方差在外部做。
 * 类别：生气、轻蔑、厌恶、恐惧、高兴、平静、悲伤、惊讶。
 */

#include <net.h>

#include <opencv2/opencv.hpp>

#include "face_detect_scrfd.h"

static const int FACE_EMOTION_NUM_CLASS = 8;

struct FaceEmotionResult
{
    bool valid = false;
    int label = -1;
    float score = 0.f;
    float probs[FACE_EMOTION_NUM_CLASS] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
};

/**
 * 输入 blob: in0（224x224 RGB，外部 ImageNet 归一化）
 * 输出 blob: out0（8 维 logits）
 */
class FaceEmotion
{
public:
    FaceEmotion();
    ~FaceEmotion();

    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);
    int predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceEmotionResult &result);

    static const char *labelName(int label);

private:
    ncnn::Net net;
    bool hasGPU = false;
    int numThreads = 4;
    int inputSize = 224;
};

#endif
