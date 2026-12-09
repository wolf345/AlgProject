#ifndef PERSON_YOLO26_POSE_H
#define PERSON_YOLO26_POSE_H

/**
 * @file person_yolo26_pose.h
 * @brief YOLO26-Pose 单阶段人体检测 + 17 关键点（ncnn）
 *
 * 模型输出单 blob out0：56 x num_anchors（bbox xyxy + score + 17x3 kpts，已在图中解码）
 */

#include <opencv2/core/core.hpp>
#include <net.h>
#include <vector>

#include "yolo26_pose_types.h"

class PersonYolo26Pose
{
public:
    PersonYolo26Pose();
    ~PersonYolo26Pose();

    void set_target_size(int size);
    void set_num_threads(int num_threads);

    int load(const char *parampath, const char *modelpath, bool use_gpu = false);

    int detect(const cv::Mat &bgr, std::vector<Yolo26PoseObject> &objects,
               float score_threshold = 0.25f, float nms_threshold = 0.45f);

    int draw(cv::Mat &bgr, const std::vector<Yolo26PoseObject> &objects);

private:
    ncnn::Net net;
    int target_size;
    int num_threads;
};

#endif // PERSON_YOLO26_POSE_H
