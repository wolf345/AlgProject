#ifndef YOLO26_POSE_API_H
#define YOLO26_POSE_API_H

/**
 * @file yolo26_pose_api.h
 * @brief YOLO26-Pose 对外 API
 */

#include <memory>
#include <opencv2/core/core.hpp>
#include <vector>

#include "yolo26_pose_types.h"

class Yolo26PoseAPI
{
public:
    Yolo26PoseAPI();
    ~Yolo26PoseAPI();

    void set_use_gpu(bool use_gpu);
    void set_target_size(int size);

    /** @return 0 成功 */
    int load(const char *parampath = nullptr, const char *modelpath = nullptr);

    int detect(const cv::Mat &bgr, std::vector<Yolo26PoseObject> &objects,
               float score_threshold = 0.25f, float nms_threshold = 0.45f);

    int draw(cv::Mat &bgr, const std::vector<Yolo26PoseObject> &objects);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // YOLO26_POSE_API_H
