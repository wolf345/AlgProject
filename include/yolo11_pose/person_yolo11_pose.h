#ifndef PERSON_YOLO11_POSE_H
#define PERSON_YOLO11_POSE_H

/**
 * @file person_yolo11_pose.h
 * @brief YOLO11-Pose 单阶段人体检测 + 17 关键点（ncnn）
 */

#include <opencv2/core/core.hpp>
#include <net.h>
#include <string>
#include <vector>

#include "yolo11_pose_types.h"

class PersonYolo11Pose
{
public:
    PersonYolo11Pose();
    ~PersonYolo11Pose();

    void set_target_size(int size);
    void set_num_threads(int num_threads);

    int load(const char *parampath, const char *modelpath, bool use_gpu = false);

    int detect(const cv::Mat &bgr, std::vector<Yolo11PoseObject> &objects,
               float score_threshold = 0.25f, float nms_threshold = 0.45f);

    int draw(cv::Mat &bgr, const std::vector<Yolo11PoseObject> &objects);

private:
    ncnn::Net net;
    int target_size;
    int num_threads;
};

#endif // PERSON_YOLO11_POSE_H
