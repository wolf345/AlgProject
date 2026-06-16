// pose_detect_api.h
#pragma once

/**
 * @file pose_detect_api.h
 * @brief 人体检测 + 姿态估计统一 API
 *
 * 封装 RTMDet 行人检测与 RTMPose 17 关键点推理，提供一站式 detect / pose 接口。
 * 对应动态库 pose_detector_api.so。
 */

#include "person_detetct_rtm.h"
#include "person_pose_rtm.h"
#include <vector>
#include <opencv2/core/core.hpp>
//#include "BYTETracker.h"

/** 人体检测与姿态估计组合 API */
class PoseDetectAPI {
public:
    PoseDetectAPI();
    ~PoseDetectAPI();

    /**
     * 从默认路径加载检测与姿态模型。
     * @param use_gpu 是否启用 Vulkan GPU
     */
    int load(bool use_gpu = false);

    /**
     * 从指定路径加载模型。
     * @return 0 成功
     */
    bool init(const char* detectParamPath, const char* detectBinPath, const char* poseParamPath, const char* poseBinPath);

    /** 设置是否使用 GPU */
    void set_use_gpu(bool use_gpu);

    /**
     * 检测画面中的行人。
     * @param bgr BGR 原图
     * @param objects 输出行人框列表
     * @param det_thresh 检测置信度阈值
     */
    int detect(const cv::Mat& bgr, std::vector<Object>& objects, float det_thresh);

    /**
     * 对单个人体框估计 17 关键点。
     * @param bgr BGR 原图
     * @param obj 行人检测框
     * @param points 输出 17 个关键点
     */
    int detect_pose(const cv::Mat& bgr, const Object& obj, std::vector<keypoint>& points);

    /**
     * 检测所有行人并逐一估计姿态。
     * @param all_points 与 objects 一一对应的关键点列表
     */
    int detect_and_pose(const cv::Mat& bgr, std::vector<Object>& objects, std::vector<std::vector<keypoint>>& all_points, float det_thresh=0.35f);

    // 新增跟踪方法
    //int detect_and_track(const cv::Mat& bgr, std::vector<Object>& objects, std::vector<STrack>& tracked_objects, float det_thresh=0.35f);
    //int detect_pose_and_track(const cv::Mat& bgr, std::vector<Object>& objects, std::vector<STrack>& tracked_objects, std::vector<std::vector<keypoint>>& all_points, float det_thresh=0.35f);

    // 跟踪参数调整方法
    // void set_track_buffer(int buffer_size);
    // void set_frame_rate(int fps);
    // int get_track_buffer() const;
    // int get_frame_rate() const;

    // // 跨帧关联方法
    // void enable_cross_frame_association(bool enable = true);
    // void set_association_threshold(float threshold = 0.3f);
    // void set_max_association_frames(int frames = 5);

private:
      // 模型参数常量
    int DET_TARGET_SIZE[2] = {320, 320};
    int POSE_TARGET_SIZE[2] = {192, 256};
    float DET_MEAN_VALS[3] = {103.53f, 116.28f, 123.675f};
    float POSE_MEAN_VALS[3] = {123.675f, 116.28f, 103.53f};
    float DET_NORM_VALS[3] = {1.0f / 57.375f, 1.0f / 57.12f, 1.0f / 58.395f};
    float POSE_NORM_VALS[3] = {1.0f / 58.395f, 1.0f / 57.12f, 1.0f / 57.375f};
    bool use_gpu = false;

    // BYTETracker 相关参数
    // int frame_rate = 25;
    // int track_buffer = 25;

    // 跨帧关联相关参数
    // bool enable_cross_frame = false;
    // float association_threshold = 0.3f;
    // int max_association_frames = 5;
    // // std::vector<std::vector<STrack>> historical_tracks;  // 历史跟踪记录
    // int current_frame_id = 0;

    // // 私有辅助方法
    // float calculate_iou(const cv::Rect_<float>& rect1, const cv::Rect_<float>& rect2);
    // std::vector<STrack> cross_frame_association(const std::vector<STrack>& current_tracks,
    //                                            const std::vector<std::vector<STrack>>& historical_tracks,
    //                                            float threshold, int max_frames);

    PersonDetectRtm det;
    PersonPoseRtm pose;
    //BYTETracker* tracker = nullptr;
};
