#ifndef YOLO_WORLD_API_H
#define YOLO_WORLD_API_H

/**
 * @file yolo_world_api.h
 * @brief YOLOv8-Worldv2 开放词汇检测对外 API
 */

#include <memory>
#include <opencv2/core/core.hpp>
#include <string>
#include <vector>

#include "yolo_world_types.h"

class YoloWorldAPI
{
public:
    YoloWorldAPI();
    ~YoloWorldAPI();

    void set_use_gpu(bool use_gpu);
    void set_target_size(int size);

    /** 设置开放词汇类别（可多次调用，自动缓存融合后的 NCNN） */
    int set_classes(const std::vector<std::string> &classes);

    int detect(const cv::Mat &bgr, std::vector<YoloWorldObject> &objects,
               float score_threshold = 0.25f, float nms_threshold = 0.45f);

    int draw(cv::Mat &bgr, const std::vector<YoloWorldObject> &objects);

    const std::vector<std::string> &classes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // YOLO_WORLD_API_H
