#ifndef PERSON_DETECT_NANODET_H_
#define PERSON_DETECT_NANODET_H_

/**
 * @file person_detect_nanodet.h
 * @brief NanoDet 单类行人检测（person-only）
 *
 * 基于 NanoDet-Plus 架构，输入 416×416 letterbox，输出原图坐标检测框。
 * 用于人流量统计、行人预标注等场景。
 */

#include <net.h>

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

/** 单类行人检测（与 nanodet-plus-260529 等 person-only 模型一致） */
static const int PERSON_DETECT_NANODET_NUM_CLASSES = 1;
static const char *const PERSON_DETECT_NANODET_CLASS_NAMES[PERSON_DETECT_NANODET_NUM_CLASSES] = {
    "person",
};

/** 单个行人检测框（原图像素坐标，左上 + 右下） */
struct NanoDetBox
{
    float x1;    ///< 左
    float y1;    ///< 上
    float x2;    ///< 右
    float y2;    ///< 下
    float score; ///< 置信度
    int label;   ///< 类别，person-only 模型恒为 0
};

/** 特征图锚点中心（内部解码用） */
struct CenterPrior
{
    int x;      ///< 特征图 x
    int y;      ///< 特征图 y
    int stride; ///< 对应 stride
};

/** NanoDet 行人检测器 */
class PersonDetectNanodet
{
public:
    PersonDetectNanodet();
    ~PersonDetectNanodet();

    /** 加载 ncnn 模型，须在 detection 前调用 */
    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);

    /**
     * 检测原图中的行人。
     * @param srcImg BGR 原图
     * @param dstBoxes 输出检测框列表（label 恒为 0）
     * @return 0 成功，-1 输入为空
     */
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
