#ifndef PERSONDETECTRTM_H
#define PERSONDETECTRTM_H

#include <opencv2/core/core.hpp>
#include "opencv2/opencv.hpp"
#include <algorithm>
#include <net.h>
#include "BYTETracker.h"
#define MAX_STRIDE 32

using namespace std;
// struct Object
// {
//     cv::Rect_<float> rect;
//     int label;
//     float prob;
// };

class PersonDetectRtm
{
public:
    PersonDetectRtm();
    ~PersonDetectRtm();

    //int load(const char *modeltype, const int *target_size, const float *mean_vals, const float *norm_vals, bool use_gpu = false);
    int load(const char *parampath, const char *modelpath, const int *target_size, const float *_mean_vals, const float *_norm_vals, bool use_gpu);

    int detect(const cv::Mat &bgr, std::vector<Object> &objects, float prob_threshold = 0.65f, float nms_threshold = 0.65f);

    int draw(cv::Mat &bgr, std::vector<Object> &objects);

private:
    ncnn::Net personDetectRtmNet;
    int net_h;
    int net_w;
    float mean_vals[3];
    float norm_vals[3];
    ncnn::UnlockedPoolAllocator blob_pool_allocator;
    ncnn::PoolAllocator workspace_pool_allocator;
    int num_threads;
};

#endif // NANODET_H
#pragma once
