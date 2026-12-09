#ifndef FACE_MIVOLO_H_
#define FACE_MIVOLO_H_

/**
 * @file face_mivolo.h
 * @brief MiVOLO v2（mivolo_d1_384，人脸 + 人体双流）
 *
 * 人脸框 letterbox 到 384，RGB，ImageNet 均值方差。
 * 本库人脸流程没有人体框，人体三通道按官方缺失人体的做法填归一化后的空图。
 * 输出 3 维：性别 logits（0 男，1 女），随后 1 维年龄回归。
 * 年龄 = raw * (max_age - min_age) + avg_age，max=122，min=0，avg=61。
 */

#include <net.h>

#include <opencv2/opencv.hpp>

#include "face_detect_scrfd.h"

struct FaceMivoloResult
{
    bool valid = false;
    /** 0=女，1=男。模型原始类别 0 是男，这里已换成和 genderage 相同的约定。 */
    int gender = 0;
    int age = 0;
    float age_raw = 0.f;
    float female_prob = 0.f;
    float male_prob = 0.f;
};

/**
 * 输入 blob: in0（1×6×384×384，前 3 通道人脸，后 3 通道空人体）
 * 输出 blob: out0（3 维：男 logit、女 logit、年龄回归）
 */
class FaceMivolo
{
public:
    FaceMivolo();
    ~FaceMivolo();

    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);
    int predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceMivoloResult &result);

private:
    ncnn::Net net;
    bool hasGPU = false;
    int numThreads = 4;
    int inputSize = 384;
};

#endif
