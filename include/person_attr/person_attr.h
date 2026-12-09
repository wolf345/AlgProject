#ifndef PERSON_ATTR_H_
#define PERSON_ATTR_H_

/**
 * @file person_attr.h
 * @brief 行人属性（OpenVINO person-attributes-recognition-crossroad-0230）
 *
 * 输入人体 ROI，resize 到 80×160 BGR、像素 0~255（均值 128 在网络里减）。
 * 八个属性各自 sigmoid，大于 0.5 视为存在。另外给出上衣、下衣取色点（相对 ROI 的 0~1 坐标），
 * 并在点周围用 k-means 取主色，和官方 Crossroad Camera demo 一致。
 */

#include <net.h>

#include <opencv2/opencv.hpp>

static const int PERSON_ATTR_NUM = 8;
static const float PERSON_ATTR_THRESHOLD = 0.5f;
static const int PERSON_ATTR_INPUT_W = 80;
static const int PERSON_ATTR_INPUT_H = 160;

/** 与官方输出 453 的通道顺序一致 */
static const char *const PERSON_ATTR_NAMES[PERSON_ATTR_NUM] = {
    "is_male",       "has_bag",      "has_backpack", "has_hat",
    "has_longsleeves", "has_longpants", "has_longhair", "has_coat_jacket",
};

struct PersonAttrResult
{
    bool valid = false;
    float prob[PERSON_ATTR_NUM] = {};
    /** 取色点，相对人体 ROI，范围约 0~1。x 是宽方向，y 是高方向。 */
    float top_x = 0.f;
    float top_y = 0.f;
    float bottom_x = 0.f;
    float bottom_y = 0.f;
    bool has_top_color = false;
    bool has_bottom_color = false;
    cv::Vec3b top_color = cv::Vec3b(0, 0, 0);
    cv::Vec3b bottom_color = cv::Vec3b(0, 0, 0);

    bool present(int index) const
    {
        return index >= 0 && index < PERSON_ATTR_NUM && prob[index] >= PERSON_ATTR_THRESHOLD;
    }
    bool isMale() const { return present(0); }
};

/**
 * 输入 blob: in0（80×160 BGR，0~255）
 * 输出 blob: out0 八属性，out1 上衣点，out2 下衣点
 */
class PersonAttr
{
public:
    PersonAttr();
    ~PersonAttr();

    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);
    /** personBgr 是已经裁到图内的人体 ROI */
    int predict(const cv::Mat &personBgr, PersonAttrResult &result);

private:
    ncnn::Net net;
    bool hasGPU = false;
    int numThreads = 4;
};

#endif
