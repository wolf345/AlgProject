#ifndef PERSON_DETECT_NANODET_H_
#define PERSON_DETECT_NANODET_H_

#include <net.h>

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

/** 单类行人检测（与 nanodet-plus-260529 等 person-only 模型一致） */
static const int PERSON_DETECT_NANODET_NUM_CLASSES = 1;
static const char *const PERSON_DETECT_NANODET_CLASS_NAMES[PERSON_DETECT_NANODET_NUM_CLASSES] = {
    "person",
};

struct NanoDetBox
{
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    int label;
};

struct CenterPrior
{
    int x;
    int y;
    int stride;
};

class PersonDetectNanodet
{
public:
    PersonDetectNanodet();
    ~PersonDetectNanodet();

    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);

    /** 在原图坐标系下返回 person 检测框（label 恒为 0） */
    int detection(const cv::Mat &srcImg, std::vector<NanoDetBox> &dstBoxes,
                  float score_threshold = 0.4f, float nms_threshold = 0.5f);

private:
    ncnn::Net net;
    bool hasGPU = false;

    int inputWidth = 416;
    int inputHeight = 416;
    int numClass = PERSON_DETECT_NANODET_NUM_CLASSES;
    int regMax = 7;
    int numThreads = 4;
    std::vector<int> strides = {8, 16, 32, 64};

    void preprocess(cv::Mat &image, ncnn::Mat &in);
    void decodeInfer(ncnn::Mat &feats, std::vector<CenterPrior> &centerPriors, float threshold,
                     std::vector<std::vector<NanoDetBox>> &results);
    /** @param channelMajor true：out0 为 w=锚点数、h=通道（pnnx 导出常见布局） */
    NanoDetBox disPred2Bbox(const ncnn::Mat &feats, bool channelMajor, int ptIdx, int label,
                            float score, int x, int y, int stride);
    static void nms(std::vector<NanoDetBox> &inputBoxes, float nmsThreshold);
    std::vector<NanoDetBox> detectOnLetterbox(cv::Mat image, float scoreThreshold, float nmsThreshold);
};

#endif
