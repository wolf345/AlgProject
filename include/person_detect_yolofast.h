#ifndef PERSON_DETECT_YOLOFAST_H_
#define PERSON_DETECT_YOLOFAST_H_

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

class TargetBox
{
private:
    float getWidth() { return (x2 - x1); }
    float getHeight() { return (y2 - y1); }

public:
    int x1;
    int y1;
    int x2;
    int y2;

    int cate;
    float score;

    float area() { return getWidth() * getHeight(); }
};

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

    int loadModel(const char *paramPath, const char *binPath);
    int detection(const cv::Mat srcImg, std::vector<TargetBox> &dstBoxes,
                  const float thresh = 0.3);
};

#endif
