#ifndef PERSON_DETECT_YOLOFAST_H_
#define PERSON_DETECT_YOLOFAST_H_

/**
 * @file person_detect_yolofast.h
 * @brief YoloFastest 多类目标检测（COCO 80 类）
 *
 * 轻量级 YOLO 检测器，常用于行人检测（cate=0 为 person）。
 * 输入固定尺寸，输出原图坐标检测框。
 */

#include <net.h>

#include <vector>
#include <opencv2/opencv.hpp>

/** COCO 80 类，与 PersonDetectYolofast 默认 numCategory 一致 */
static const int PERSON_DETECT_YOLOFAST_NUM_CLASSES = 80;
static const char *const PERSON_DETECT_YOLOFAST_CLASS_NAMES[PERSON_DETECT_YOLOFAST_NUM_CLASSES] = {
    "person",      "bicycle",    "car",           "motorcycle",    "airplane",     "bus",           "train",
    "truck",       "boat",       "traffic light", "fire hydrant",  "stop sign",    "parking meter", "bench",
    "bird",        "cat",        "dog",           "horse",         "sheep",        "cow",           "elephant",
    "bear",        "zebra",      "giraffe",       "backpack",      "umbrella",     "handbag",       "tie",
    "suitcase",    "frisbee",    "skis",          "snowboard",     "sports ball",  "kite",          "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",       "wine glass",    "cup",
    "fork",        "knife",      "spoon",         "bowl",          "banana",       "apple",         "sandwich",
    "orange",      "broccoli",   "carrot",        "hot dog",       "pizza",        "donut",         "cake",
    "chair",       "couch",      "potted plant",  "bed",           "dining table", "toilet",        "tv",
    "laptop",      "mouse",      "remote",        "keyboard",      "cell phone",   "microwave",     "oven",
    "toaster",     "sink",       "refrigerator",  "book",          "clock",        "vase",          "scissors",
    "teddy bear",  "hair drier", "toothbrush"};

/** 单个检测框（原图像素坐标，左上 + 右下） */
class TargetBox
{
private:
    float getWidth() { return (x2 - x1); }
    float getHeight() { return (y2 - y1); }

public:
    int x1;      ///< 左
    int y1;      ///< 上
    int x2;      ///< 右
    int y2;      ///< 下
    int cate;    ///< COCO 类别索引，0=person
    float score; ///< 置信度

    float area() { return getWidth() * getHeight(); }
};

/** YoloFastest 目标检测器 */
class PersonDetectYolofast
{
private:
    ncnn::Net net;
    std::vector<float> anchor;

    const char *inputName;
    const char *outputName1;
    const char *outputName2;

    int numAnchor;
    int numOutput;
    int numThreads;
    int numCategory;
    int inputWidth, inputHeight;

    float nmsThresh;

    int nmsHandle(std::vector<TargetBox> &tmpBoxes,
                  std::vector<TargetBox> &dstBoxes);
    int getCategory(const float *values, int index, int &category, float &score);
    int predHandle(const ncnn::Mat *out, std::vector<TargetBox> &dstBoxes,
                   const float scaleW, const float scaleH, const float thresh);

public:
    PersonDetectYolofast();
    ~PersonDetectYolofast();

    /** 加载 ncnn 模型，须在 detection 前调用 */
    int loadModel(const char *paramPath, const char *binPath);

    /**
     * 检测原图中的目标。
     * @param srcImg BGR 原图
     * @param dstBoxes 输出检测框列表
     * @param thresh 置信度阈值
     * @return 0 成功
     */
    int detection(const cv::Mat srcImg, std::vector<TargetBox> &dstBoxes,
                  const float thresh = 0.3);
};

#endif
