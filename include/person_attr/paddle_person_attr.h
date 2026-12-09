#ifndef PADDLE_PERSON_ATTR_H_
#define PADDLE_PERSON_ATTR_H_

/**
 * @file paddle_person_attr.h
 * @brief PP-Human 行人属性（PP-LCNet_x1_0 / PP-HGNet_small）
 *
 * 两套权重输入输出相同：人体 ROI 拉到宽 192、高 256，RGB，ImageNet 均值方差。
 * 输出 26 个 sigmoid 概率，通道顺序跟模型包里的 infer_cfg.yml 一致。
 * 眼镜阈值 0.3，正面持物阈值 0.6，其余二分类阈值 0.5。年龄、朝向取组内最大。
 */

#include <net.h>

#include <opencv2/opencv.hpp>

static const int PADDLE_PERSON_ATTR_NUM = 26;
static const int PADDLE_PERSON_ATTR_INPUT_W = 192;
static const int PADDLE_PERSON_ATTR_INPUT_H = 256;
static const float PADDLE_PERSON_ATTR_THRESHOLD = 0.5f;
static const float PADDLE_PERSON_ATTR_GLASSES_THRESHOLD = 0.3f;
static const float PADDLE_PERSON_ATTR_HOLD_THRESHOLD = 0.6f;

/** 与 PPHGNet / PPLCNet infer_cfg.yml 的 label_list 一致 */
static const char *const PADDLE_PERSON_ATTR_NAMES[PADDLE_PERSON_ATTR_NUM] = {
    "Hat",           "Glasses",       "ShortSleeve", "LongSleeve",     "UpperStride", "UpperLogo",
    "UpperPlaid",    "UpperSplice",   "LowerStripe", "LowerPattern",   "LongCoat",    "Trousers",
    "Shorts",        "Skirt&Dress",   "boots",       "HandBag",        "ShoulderBag", "Backpack",
    "HoldObjectsInFront", "AgeOver60", "Age18-60",  "AgeLess18",      "Female",      "Front",
    "Side",          "Back",
};

static const char *const PADDLE_PERSON_ATTR_NAMES_ZH[PADDLE_PERSON_ATTR_NUM] = {
    "帽子",     "眼镜",     "短袖",     "长袖",     "上衣条纹", "上衣logo", "上衣格子", "上衣拼接",
    "下装条纹", "下装图案", "长外套",   "长裤",     "短裤",     "裙子",     "靴子",     "手提包",
    "单肩包",   "双肩包",   "正面持物", "60岁以上", "18-60岁",  "18岁以下", "女",       "正面",
    "侧面",     "背面",
};

struct PaddlePersonAttrResult
{
    bool valid = false;
    float prob[PADDLE_PERSON_ATTR_NUM] = {};

    bool above(int index, float threshold) const
    {
        return index >= 0 && index < PADDLE_PERSON_ATTR_NUM && prob[index] >= threshold;
    }
    int argmax(int begin, int end) const
    {
        int best = begin;
        for (int i = begin + 1; i < end; ++i)
        {
            if (prob[i] > prob[best])
                best = i;
        }
        return best;
    }

    bool isFemale() const { return above(22, PADDLE_PERSON_ATTR_THRESHOLD); }
    /** 19 为 60 岁以上，20 为 18-60，21 为 18 岁以下，三选一 */
    int ageIndex() const { return argmax(19, 22); }
    /** 23 正面、24 侧面、25 背面，三选一 */
    int directionIndex() const { return argmax(23, 26); }
    bool hasHat() const { return above(0, PADDLE_PERSON_ATTR_THRESHOLD); }
    bool hasGlasses() const { return above(1, PADDLE_PERSON_ATTR_GLASSES_THRESHOLD); }
    bool hasHoldObject() const { return above(18, PADDLE_PERSON_ATTR_HOLD_THRESHOLD); }
    bool hasBoots() const { return above(14, PADDLE_PERSON_ATTR_THRESHOLD); }
    /** 长袖得分高于短袖 */
    bool longSleeve() const { return prob[3] > prob[2]; }
    /**
     * 包三选一。得分不超过 0.5 时返回 -1。
     * 0 手提包，1 单肩包，2 双肩包。
     */
    int bagIndex() const
    {
        const int best = argmax(15, 18);
        return above(best, PADDLE_PERSON_ATTR_THRESHOLD) ? best - 15 : -1;
    }
    /** 上衣花纹。最高分不超过 0.5 时返回 -1，否则是 4~7 的通道号 */
    int upperStyleIndex() const
    {
        const int best = argmax(4, 8);
        return above(best, PADDLE_PERSON_ATTR_THRESHOLD) ? best : -1;
    }
};

/**
 * 输入 blob: in0（192×256 RGB，ImageNet 归一化）
 * 输出 blob: out0，26 维，网络末端已做 sigmoid
 */
class PaddlePersonAttr
{
public:
    PaddlePersonAttr();
    ~PaddlePersonAttr();

    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);
    /** personBgr 是已经裁到图内的人体 ROI */
    int predict(const cv::Mat &personBgr, PaddlePersonAttrResult &result);

private:
    ncnn::Net net;
    bool hasGPU = false;
    int numThreads = 4;
};

#endif
