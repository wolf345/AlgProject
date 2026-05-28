#ifndef PERSON_DETECT_NANODET_H_
#define PERSON_DETECT_NANODET_H_

#include <net.h>

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

/** COCO 80 类，与 NanoDet-Plus 默认 num_class 一致 */
static const int PERSON_DETECT_NANODET_NUM_CLASSES = 80;
static const char *const PERSON_DETECT_NANODET_CLASS_NAMES[PERSON_DETECT_NANODET_NUM_CLASSES] = {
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

    /** 在原图坐标系下返回 COCO 检测结果 */
    int detection(const cv::Mat &srcImg, std::vector<NanoDetBox> &dstBoxes,
                  float score_threshold = 0.4f, float nms_threshold = 0.5f);

private:
    ncnn::Net net;
    bool hasGPU = false;

    int inputWidth = 416;
    int inputHeight = 416;
    int numClass = 80;
    int regMax = 7;
    int numThreads = 4;
    std::vector<int> strides = {8, 16, 32, 64};

    void preprocess(cv::Mat &image, ncnn::Mat &in);
    void decodeInfer(ncnn::Mat &feats, std::vector<CenterPrior> &centerPriors, float threshold,
                     std::vector<std::vector<NanoDetBox>> &results);
    NanoDetBox disPred2Bbox(const float *&dflDet, int label, float score, int x, int y, int stride);
    static void nms(std::vector<NanoDetBox> &inputBoxes, float nmsThreshold);
    std::vector<NanoDetBox> detectOnLetterbox(cv::Mat image, float scoreThreshold, float nmsThreshold);
};

#endif
