#ifndef PERSONDETECTRTM_H
#define PERSONDETECTRTM_H

/**
 * @file person_detetct_rtm.h
 * @brief RTMDet 行人检测
 *
 * 基于 RTMDet 架构的 ncnn 行人检测器，输出浮点矩形框与置信度。
 * 供 PoseDetectAPI 或独立调用使用。
 */

#include <opencv2/core/core.hpp>
#include "opencv2/opencv.hpp"
#include <algorithm>
#include <net.h>
//#include "BYTETracker.h"

#define MAX_STRIDE 32

using namespace std;

/** 单个检测目标（行人框） */
struct Object
{
    cv::Rect_<float> rect; ///< 边界框（原图像素坐标）
    int label;             ///< 类别索引
    float prob;            ///< 置信度
};

/** RTMDet 行人检测器 */
class PersonDetectRtm
{
public:
    PersonDetectRtm();
    ~PersonDetectRtm();

    /**
     * 加载 ncnn 模型。
     * @param target_size 网络输入尺寸 [w, h]
     * @param _mean_vals 均值（BGR）
     * @param _norm_vals 归一化系数（BGR）
     */
    int load(const char *parampath, const char *modelpath, const int *target_size, const float *_mean_vals, const float *_norm_vals, bool use_gpu);

    /**
     * 检测原图中的行人。
     * @param bgr BGR 原图
     * @param objects 输出检测框列表
     */
    int detect(const cv::Mat &bgr, std::vector<Object> &objects, float prob_threshold = 0.65f, float nms_threshold = 0.65f);

    /** 在图像上绘制检测框（调试用） */
    int draw(cv::Mat &bgr, std::vector<Object> &objects);

private:
    ncnn::Net personDetectRtmNet;
    int net_h;
    int net_w;
    float mean_vals[3];
    float norm_vals[3];
    ncnn::UnlockedPoolAllocator blob_pool_allocator;
    ncnn::PoolAllocator workspace_pool_allocator;
    int num_threads;
};

#endif // PERSONDETECTRTM_H
