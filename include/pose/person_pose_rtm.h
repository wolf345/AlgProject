#ifndef PERSONPOSERTM_H
#define PERSONPOSERTM_H

/**
 * @file person_pose_rtm.h
 * @brief RTMPose 人体 17 关键点姿态估计
 *
 * 基于 RTMPose 架构，对给定人体框估计 COCO 17 关键点。
 * 内置 OneEuroFilter 平滑，减少关键点抖动。
 */

#include <opencv2/core/core.hpp>
#include <fstream>
#include <vector>
#include <string>
#include <iostream>

#include "jitterfilter.h"
#include <net.h>
#include <cpu.h>
#include "person_detetct_rtm.h"

using namespace std;

/** 单个关键点 */
struct keypoint
{
    float x;     ///< 横坐标（原图像素）
    float y;     ///< 纵坐标（原图像素）
    float score; ///< 置信度
};

/** COCO 17 关键点数量 */
const int num_joints = 17;

/** RTMPose 姿态估计器 */
class PersonPoseRtm
{
public:
    PersonPoseRtm();
    ~PersonPoseRtm();

    /**
     * 加载 ncnn 模型。
     * @param target_size 网络输入尺寸 [w, h]
     */
    int load(const char *parampath, const char *modelpath, const int *target_size, const float *_mean_vals, const float *_norm_vals, bool use_gpu);

    /** 根据人体框裁剪并预处理输入图像 */
    std::pair<cv::Mat, cv::Mat> preprocess(const cv::Mat& input_image, const cv::Rect &box);

    /**
     * 对单个人体框估计 17 关键点。
     * @param bgr BGR 原图
     * @param bbox 人体框（会被扩展为网络输入区域）
     * @param points 输出关键点列表
     */
    void detect_pose(const cv::Mat &bgr, cv::Rect &bbox, std::vector<keypoint> &points);

    /** 在图像上绘制关键点骨架（调试用） */
    int draw(cv::Mat &bgr, std::vector<keypoint> &points);

private:
    ncnn::Net personPoseRtmNet;
    int feature_size;
    float kpt_scale;
    int target_size;
    float mean_vals[3];
    float norm_vals[3];
    int net_w;
    int net_h;
    std::vector<std::vector<float>> dist_y, dist_x;

    OneEuroFilterJoints joint_filters;

    ncnn::UnlockedPoolAllocator blob_pool_allocator;
    ncnn::PoolAllocator workspace_pool_allocator;
    int num_threads;

};

#endif // PERSONPOSERTM_H
