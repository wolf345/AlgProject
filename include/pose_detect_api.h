// pose_detect_api.h
#pragma once
#include "person_detetct_rtm.h"
#include "person_pose_rtm.h"
#include <vector>
#include <opencv2/core/core.hpp>

class PoseDetectAPI {
public:
    PoseDetectAPI();
    ~PoseDetectAPI();

    // 新接口：不再需要外部传递参数
    int load(bool use_gpu = false);
    bool init(const char* detectParamPath, const char* detectBinPath, const char* poseParamPath, const char* poseBinPath);
    void set_use_gpu(bool use_gpu);
    int detect(const cv::Mat& bgr, std::vector<Object>& objects, float det_thresh);
    int detect_pose(const cv::Mat& bgr, const Object& obj, std::vector<keypoint>& points);
    int detect_and_pose(const cv::Mat& bgr, std::vector<Object>& objects, std::vector<std::vector<keypoint>>& all_points, float det_thresh=0.35f); // 兼容老接口
    

  

private:
      // 模型参数常量
    int DET_TARGET_SIZE[2] = {320, 320};
    int POSE_TARGET_SIZE[2] = {192, 256};
    float DET_MEAN_VALS[3] = {103.53f, 116.28f, 123.675f};
    float POSE_MEAN_VALS[3] = {123.675f, 116.28f, 103.53f};
    float DET_NORM_VALS[3] = {1.0f / 57.375f, 1.0f / 57.12f, 1.0f / 58.395f};
    float POSE_NORM_VALS[3] = {1.0f / 58.395f, 1.0f / 57.12f, 1.0f / 57.375f};
    bool use_gpu = false;
    

    
    PersonDetectRtm det;
    PersonPoseRtm pose;
};