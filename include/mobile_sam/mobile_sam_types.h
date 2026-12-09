#ifndef MOBILE_SAM_TYPES_H
#define MOBILE_SAM_TYPES_H

/**
 * @file mobile_sam_types.h
 * @brief MobileSAM 点提示分割类型定义
 */

#include <opencv2/core/core.hpp>
#include <vector>

static const int MOBILE_SAM_IMG_SIZE = 1024;
static const int MOBILE_SAM_EMBED_SIZE = 64;
static const int MOBILE_SAM_LOW_MASK_SIZE = 256;
static const int MOBILE_SAM_EMBED_DIM = 256;
static const int MOBILE_SAM_NUM_MASKS = 4;

/** 点提示 */
struct MobileSamPoint
{
    float x;
    float y;
    int label; // 1=前景点, 0=背景点
};

/** 分割结果 */
struct MobileSamResult
{
    cv::Mat mask; // CV_8UC1, 0/255
    float score;
    int mask_index;
};

#endif // MOBILE_SAM_TYPES_H
