#ifndef RTMO_POSTPROCESS_H
#define RTMO_POSTPROCESS_H

#include <opencv2/core/core.hpp>
#include <vector>

static const int RTMO_NUM_PRIORS = 845;
static const int RTMO_NUM_JOINTS = 17;
static const int RTMO_POSE_DIM = 192;

struct RtmoDccWeights
{
    std::vector<float> linear8_w;   // 2176 x 192
    std::vector<float> linear8_b;   // 2176
    std::vector<float> linear0_w;   // 640 x 128
    std::vector<float> linear1_w;   // 128 x 256
    std::vector<float> linear9_w;   // 128 x 128
    std::vector<float> linear9_b;
    std::vector<float> linear10_w;  // 128 x 128
    std::vector<float> linear10_b;
    std::vector<float> mul1503;       // 128
    std::vector<float> add1505;       // 17 x 128
    std::vector<float> mul1507;       // 128
    std::vector<float> add1509;       // 17 x 128
    std::vector<float> gau_scale;     // 128
    std::vector<float> mul1531;       // 192
    std::vector<float> mul1544;       // 256
    std::vector<float> div1553;       // 64
    std::vector<float> div1553_s;     // 64
    std::vector<float> grids;         // 845 x 2
    std::vector<float> bbox_mul;      // 845
    std::vector<float> bbox_add;      // 845 x 2
    std::vector<float> bbox_mul_exp;   // 845
};

bool rtmo_dcc_load(const char *path, RtmoDccWeights &w);

struct RtmoCandidate
{
    float score;
    float box[4];
    float pose_vec[RTMO_POSE_DIM];
    float kpt_vis[RTMO_NUM_JOINTS];
    int index;
};

struct RtmoDecoded
{
    float score;
    cv::Rect_<float> rect;
    cv::Point3f keypoints[RTMO_NUM_JOINTS];
};

struct RtmoObject
{
    cv::Rect_<float> rect;
    float score;
    /** x,y 为原图像素坐标；z 为关键点可见度 vis∈[0,1]（遮挡时仍输出坐标，vis 偏低） */
    cv::Point3f keypoints[RTMO_NUM_JOINTS];
};

void rtmo_postprocess(const std::vector<RtmoCandidate> &candidates,
                      const RtmoDccWeights &weights,
                      float nms_threshold,
                      int max_per_img,
                      std::vector<RtmoDecoded> &out);

/** 在原图上绘制检测框、关键点、骨架并返回（修改 bgr 原地） */
int rtmo_draw(cv::Mat &bgr, const std::vector<RtmoObject> &objects);

#endif // RTMO_POSTPROCESS_H
