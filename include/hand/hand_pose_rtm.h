#ifndef HAND_POSE_RTM_H_
#define HAND_POSE_RTM_H_

/**
 * @file hand_pose_rtm.h
 * @brief MMPose RTMPose 手部 21 关键点（SimCC）
 *
 * 对给定手部框做 top-down 关键点估计，拓扑与 MediaPipe/COCO-WholeBody hand 一致。
 */

#include <opencv2/core/core.hpp>
#include <vector>

#include "jitterfilter.h"
#include <net.h>
#include <cpu.h>

/** 单个手部关键点 */
struct HandKeypoint
{
    float x = 0.f;
    float y = 0.f;
    float score = 0.f;
};

/** MMPose hand 21 点数量 */
static const int HAND_NUM_JOINTS = 21;

/** RTMPose 手部姿态估计（ncnn） */
class HandPoseRtm
{
public:
    HandPoseRtm();
    ~HandPoseRtm();

    int load(const char *parampath, const char *modelpath, const int *target_size,
             const float *mean_vals, const float *norm_vals, bool use_gpu);

    std::pair<cv::Mat, cv::Mat> preprocess(const cv::Mat &input_image, const cv::Rect &box);

    void detect_pose(const cv::Mat &bgr, const cv::Rect &bbox, std::vector<HandKeypoint> &points);

    int draw(cv::Mat &bgr, const std::vector<HandKeypoint> &points) const;

    void reset_filters();

    void set_num_threads(int num_threads);
    int num_threads() const { return num_threads_; }

private:
    ncnn::Net net_;
    float mean_vals_[3]{};
    float norm_vals_[3]{};
    int net_w_ = 256;
    int net_h_ = 256;
    int num_threads_ = 4;
    OneEuroFilterJoints joint_filters_{HAND_NUM_JOINTS};

    ncnn::UnlockedPoolAllocator blob_pool_allocator_;
    ncnn::PoolAllocator workspace_pool_allocator_;
};

#endif
