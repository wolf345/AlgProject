#ifndef FACE_LIVENESS_H_
#define FACE_LIVENESS_H_

/**
 * @file face_liveness.h
 * @brief 静默活体（MiniFASNet，Silent-Face-Anti-Spoofing）
 *
 * 使用官方 APK 的两路 ncnn 模型做融合：
 *   minifasnetv2   scale 2.7，80x80
 *   minifasnetv1se scale 4.0，80x80
 * 输入为检测框扩边后的 BGR 图，像素 0~255，模型内已含 Softmax。
 * 类别：0 打印攻击，1 真人，2 屏幕翻拍。两路概率相加后 argmax，1 为活体。
 */

#include <net.h>

#include <opencv2/opencv.hpp>

#include "face_detect_scrfd.h"

static const int FACE_LIVENESS_NUM_CLASS = 3;
/** 与上游 test.py 一致：argmax == 1 判真人 */
static const int FACE_LIVENESS_LABEL_REAL = 1;

/** 单张人脸的静默活体结果 */
struct FaceLivenessResult
{
    bool valid = false;
    bool is_live = false;     ///< label == 1
    int label = -1;           ///< 0 打印，1 真人，2 翻拍
    float score = 0.f;        ///< 获胜类别的平均概率
    float live_score = 0.f;   ///< 类别 1 的平均概率
    float probs[FACE_LIVENESS_NUM_CLASS] = {0.f, 0.f, 0.f};
};

/**
 * 输入 blob: data（80x80 BGR，0~255）
 * 输出 blob: softmax（3 类概率）
 */
class FaceLiveness
{
public:
    FaceLiveness();
    ~FaceLiveness();

    /**
     * 加载两路模型。某一路路径为空则跳过该路；至少成功一路才返回 0。
     * v2 对应 scale 2.7，v1se 对应 scale 4.0。
     */
    int loadModel(const char *v2Param, const char *v2Bin, const char *v1seParam, const char *v1seBin,
                  bool useGPU = false);

    /** 基于人脸框做两尺度扩边裁剪并融合。 */
    int predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceLivenessResult &result);

    static const char *labelName(int label);

private:
    struct Branch
    {
        ncnn::Net net;
        float scale = 1.f;
        bool ready = false;
    };

    int loadBranch(Branch &branch, const char *paramPath, const char *binPath, float scale, bool useGPU);
    int inferBranch(Branch &branch, const cv::Mat &srcImg, const ScrfdFaceBox &box, float probs[3]);

    Branch branch_v2_;
    Branch branch_v1se_;
    bool hasGPU = false;
    int numThreads = 4;
    int inputSize = 80;
};

#endif
