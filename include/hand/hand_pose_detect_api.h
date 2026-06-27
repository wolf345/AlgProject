#ifndef HAND_POSE_DETECT_API_H_
#define HAND_POSE_DETECT_API_H_

/**
 * @file hand_pose_detect_api.h
 * @brief 手部检测 + MMPose RTMPose 21 关键点 API
 *
 * 两阶段：handDetect（bbox）→ HandPoseRtm（SimCC 21 点）。
 * 对应动态库 hand_pose_api.so。
 */

#include "hand_detect.h"
#include "hand_pose_rtm.h"

#include <opencv2/core/core.hpp>
#include <vector>

/** 手部姿态模型规格（检测模型共用 hand_detect_opt_0630） */
enum class HandPoseModelVariant
{
    M, /**< hand-pose-m-opt，OpenMMLab 官方 Hand5 权重 */
    S, /**< hand-pose-s-opt，RTMPose-s 结构，需训练/导出 */
};

/** 单只手的完整结果 */
struct HandPoseResult
{
    TargetBox box;
    std::vector<HandKeypoint> landmarks;
};

class HandPoseDetectAPI
{
public:
    HandPoseDetectAPI();
    ~HandPoseDetectAPI();

    /** 从 models/hand/ 默认路径加载检测 + RTMPose-m 姿态模型 */
    bool load(bool use_gpu = false);

    /** 指定 m/s 规格加载 */
    bool load(HandPoseModelVariant variant, bool use_gpu = false);

    bool init(const char *detect_param, const char *detect_bin, const char *pose_param, const char *pose_bin);

    HandPoseModelVariant variant() const { return variant_; }

    const char *variant_name() const;

    void set_use_gpu(bool use_gpu);

    /**
     * 检测所有手并估计 21 关键点。
     * @param bgr BGR 输入图
     * @param results 每只手一条结果
     * @param det_thresh 手部检测阈值
     */
    int detect_and_pose(const cv::Mat &bgr, std::vector<HandPoseResult> &results, float det_thresh = 0.3f);

    /** 对已知手部框估计关键点 */
    int estimate_pose(const cv::Mat &bgr, const TargetBox &box, std::vector<HandKeypoint> &landmarks);

    void set_num_threads(int num_threads);
    void set_power_save(int powersave);

private:
    handDetect det_;
    HandPoseRtm pose_;
    bool use_gpu_ = false;
    HandPoseModelVariant variant_ = HandPoseModelVariant::M;

    int det_target_size_[2] = {352, 352};
    int pose_target_size_[2] = {256, 256};
    float pose_mean_vals_[3] = {123.675f, 116.28f, 103.53f};
    float pose_norm_vals_[3] = {1.f / 58.395f, 1.f / 57.12f, 1.f / 57.375f};
};

#endif
