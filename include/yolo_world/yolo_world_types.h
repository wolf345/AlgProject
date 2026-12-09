#ifndef YOLO_WORLD_TYPES_H
#define YOLO_WORLD_TYPES_H

/**
 * @file yolo_world_types.h
 * @brief YOLOv8-Worldv2 开放词汇检测类型定义
 */

#include <opencv2/core/core.hpp>
#include <string>
#include <vector>

/** 单个检测目标 */
struct YoloWorldObject
{
    cv::Rect_<float> rect;
    int label;
    float score;
    std::string class_name;
};

#endif // YOLO_WORLD_TYPES_H
