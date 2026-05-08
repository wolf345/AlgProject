// pose_detect_api.h
#pragma once
#include "person_detetct_rtm.h"
#include "person_pose_rtm.h"
#include <vector>
#include <opencv2/core/core.hpp>
//#include "BYTETracker.h"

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