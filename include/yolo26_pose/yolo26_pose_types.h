#ifndef YOLO26_POSE_TYPES_H
#define YOLO26_POSE_TYPES_H

/**
 * @file yolo26_pose_types.h
 * @brief YOLO26-Pose 单阶段人体检测 + 17 关键点类型定义
 */

#include <opencv2/core/core.hpp>

static const int YOLO26_POSE_NUM_JOINTS = 17;
static const int YOLO26_POSE_OUT_CHANNELS = 56; // 4 bbox + 1 score + 17*3 kpts

/** 单个关键点（COCO 17 点） */
struct Yolo26PoseKeypoint
{
    float x;
    float y;
    float prob;
};

/** 单目标：人体框 + 17 关键点 */
struct Yolo26PoseObject
{
    cv::Rect_<float> rect;
    int label;
    float score;
    Yolo26PoseKeypoint keypoints[YOLO26_POSE_NUM_JOINTS];
};

#endif // YOLO26_POSE_TYPES_H
