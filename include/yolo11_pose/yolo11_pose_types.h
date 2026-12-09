#ifndef YOLO11_POSE_TYPES_H
#define YOLO11_POSE_TYPES_H

/**
 * @file yolo11_pose_types.h
 * @brief YOLO11-Pose 单阶段人体检测 + 17 关键点类型定义
 */

#include <opencv2/core/core.hpp>

static const int YOLO11_POSE_NUM_JOINTS = 17;

/** 单个关键点（COCO 17 点） */
struct Yolo11PoseKeypoint
{
    float x;
    float y;
    float prob;
};

/** 单目标：人体框 + 17 关键点 */
struct Yolo11PoseObject
{
    cv::Rect_<float> rect;
    int label;
    float score;
    Yolo11PoseKeypoint keypoints[YOLO11_POSE_NUM_JOINTS];
};

#endif // YOLO11_POSE_TYPES_H
