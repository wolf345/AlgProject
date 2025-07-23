#ifndef PERSONPOSERTM_H
#define PERSONPOSERTM_H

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
struct keypoint
{
    float x;
    float y;
    float score;
};

const int num_joints = 17;

class PersonPoseRtm
{
public:
    PersonPoseRtm();
    ~PersonPoseRtm();

    //int load(const char *modeltype, const int *target_size, const float *mean_vals, const float *norm_vals, bool use_gpu = false);
    int load(const char *parampath, const char *modelpath, const int *target_size, const float *_mean_vals, const float *_norm_vals, bool use_gpu);

    std::pair<cv::Mat, cv::Mat> preprocess(const cv::Mat& input_image, const cv::Rect &box);

    void detect_pose(const cv::Mat &bgr, cv::Rect &bbox, std::vector<keypoint> &points);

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

#endif // MOVENET_H
