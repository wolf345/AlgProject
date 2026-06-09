#ifndef FACE_DETECT_SCRFD_H_
#define FACE_DETECT_SCRFD_H_

#include <net.h>

#include <opencv2/opencv.hpp>
#include <vector>

static const int SCRFD_NUM_KPS = 5;

/** SCRFD-500MF 单个人脸：框 + 5 点关键点（原图像素坐标） */
struct ScrfdFaceBox
{
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    /** 5 点：左眼、右眼、鼻尖、左嘴角、右嘴角 */
    float kps[SCRFD_NUM_KPS][2];
};

/**
 * buffalo_s / det_500m ncnn 推理（pnnx 导出）
 * 输入 blob: in0（BGR→RGB，外部 Sub/Mul 归一化）
 * 输出:
 *   score: out0/out1/out2
 *   bbox:  out3/out4/out5
 *   kps:   out6/out7/out8  (5点×2，distance2kps 解码)
 */
class FaceDetectScrfd
{
public:
    FaceDetectScrfd();
    ~FaceDetectScrfd();

    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);

    int detection(const cv::Mat &srcImg, std::vector<ScrfdFaceBox> &dstBoxes,
                  float score_threshold = 0.5f, float nms_threshold = 0.4f);

private:
    ncnn::Net net;
    bool hasGPU = false;
    int numThreads = 4;
};

#endif
