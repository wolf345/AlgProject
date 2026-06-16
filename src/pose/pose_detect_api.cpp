#include "pose_detect_api.h"
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/core.hpp>
//#include "STrack.h"
//#include <android/log.h>

// const char* PoseDetectAPI::DET_MODEL_TYPE = "rtmdet-nano";
// const char* PoseDetectAPI::POSE_MODEL_TYPE = "rtmpose-t";
// const int PoseDetectAPI::DET_TARGET_SIZE[2] = {320, 320};
// const int PoseDetectAPI::POSE_TARGET_SIZE[2] = {192, 256};
// const float PoseDetectAPI::DET_MEAN_VALS[3] = {103.53f, 116.28f, 123.675f};
// const float PoseDetectAPI::POSE_MEAN_VALS[3] = {123.675f, 116.28f, 103.53f};
// const float PoseDetectAPI::DET_NORM_VALS[3] = {1.0f / 57.375f, 1.0f / 57.12f, 1.0f / 58.395f};
// const float PoseDetectAPI::POSE_NORM_VALS[3] = {1.0f / 58.395f, 1.0f / 57.12f, 1.0f / 57.375f};

// 构造函数实现
PoseDetectAPI::PoseDetectAPI() {
    // 初始化 BYTETracker
    //tracker = new BYTETracker(frame_rate, track_buffer);
}

// 析构函数实现
PoseDetectAPI::~PoseDetectAPI() {
    // 释放 BYTETracker
    // if (tracker) {
    //     delete tracker;
    //     tracker = nullptr;
    // }
}

// int PoseDetectAPI::load(bool use_gpu) {
//     det.load(DET_MODEL_TYPE, DET_TARGET_SIZE, DET_MEAN_VALS, DET_NORM_VALS, use_gpu);
//     pose.load(POSE_MODEL_TYPE, POSE_TARGET_SIZE, POSE_MEAN_VALS, POSE_NORM_VALS, use_gpu);
//     return 0;
// }


int PoseDetectAPI::detect(const cv::Mat& bgr, std::vector<Object>& objects, float det_thresh) {
    int64 start = cv::getTickCount();
    det.detect(bgr, objects, det_thresh);
    //cv::imwrite("/data/data/com.lp.smsrecord/bgr.jpg", bgr);
    // for(auto obj:objects)
    // {
    //     cv::rectangle(bgr, obj.rect, cv::Scalar(0, 0, 255), 2);
    //     __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "obj.rect.x: %f", obj.rect.x);
    //     __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "obj.rect.y: %f", obj.rect.y);
    //     __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "obj.rect.width: %f", obj.rect.width);
    //     __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "obj.rect.height: %f", obj.rect.height);
    //     __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "obj.label: %d", obj.label);
    //     __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "obj.prob: %f", obj.prob);
    // }
    // cv::imwrite("/data/data/com.lp.smsrecord/bbgr.jpg", bgr);
   
    int64 end = cv::getTickCount();
    double det_time = (end - start) * 1000.0 / cv::getTickFrequency();
    //std::cout << "检测 objects 个数: " << objects.size() << std::endl;
    std::cout << "检测耗时: " << det_time << " ms" << std::endl;
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "检测耗时: %.2f ms", det_time);
#endif
    return 0;
}

int PoseDetectAPI::detect_pose(const cv::Mat& bgr, const Object& obj, std::vector<keypoint>& points) {
    int64 start = cv::getTickCount();
    cv::Rect rect_int = obj.rect;
    pose.detect_pose(bgr, rect_int, points);
    int64 end = cv::getTickCount();
    double pose_time = (end - start) * 1000.0 / cv::getTickFrequency();
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "pose耗时: %.2f ms", pose_time);
#endif
    return 0;
}

int PoseDetectAPI::detect_and_pose(const cv::Mat& bgr, std::vector<Object>& objects, std::vector<std::vector<keypoint>>& all_points, float det_thresh) {
    // 检测耗时
    int64 start = cv::getTickCount();
    det.detect(bgr, objects, det_thresh);
    int64 end = cv::getTickCount();
    double det_time = (end - start) * 1000.0 / cv::getTickFrequency();
    std::cout << "检测 objects 个数: " << objects.size() << std::endl;
    std::cout << "检测耗时: " << det_time << " ms" << std::endl;

#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectAPI", "检测 objects 个数: %zu", objects.size());
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectAPI", "检测耗时: %.2f ms", det_time);
#endif

    // 姿态耗时
    start = cv::getTickCount();
    all_points.clear();
    for (auto& obj : objects) {
        std::vector<keypoint> points;
        cv::Rect rect_int = obj.rect;
        pose.detect_pose(bgr, rect_int, points);
        all_points.push_back(points);
    }
    end = cv::getTickCount();
    double pose_time = (end - start) * 1000.0 / cv::getTickFrequency();
    std::cout << "pose耗时: " << pose_time << " ms" << std::endl;
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectAPI", "pose耗时: %.2f ms", pose_time);
#endif

    return 0;
}

bool PoseDetectAPI::init(const char* detectParamPath, const char* detectBinPath,
                         const char* poseParamPath, const char* poseBinPath)
{
    std::cout << "use_gpu: " << use_gpu << std::endl;

    bool det_ok = det.load(detectParamPath, detectBinPath, DET_TARGET_SIZE, DET_MEAN_VALS, DET_NORM_VALS, use_gpu);
    bool pose_ok = pose.load(poseParamPath, poseBinPath, POSE_TARGET_SIZE, POSE_MEAN_VALS, POSE_NORM_VALS, use_gpu);
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "use_gpu: %d", use_gpu);
    __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "det_ok: %d", det_ok);
    __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "pose_ok: %d", pose_ok);
#endif
    std::cout << "det_ok: " << det_ok << std::endl;
    std::cout << "pose_ok: " << pose_ok << std::endl;
    return 1;
}

void PoseDetectAPI::set_use_gpu(bool _use_gpu) {
    // det.set_use_gpu(use_gpu);
    // pose.set_use_gpu(use_gpu);
    use_gpu = _use_gpu;
}

// // 新增跟踪方法实现
// int PoseDetectAPI::detect_and_track(const cv::Mat& bgr, std::vector<Object>& objects, std::vector<STrack>& tracked_objects, float det_thresh) {
//     // 检测耗时
//     int64 start = cv::getTickCount();
//     det.detect(bgr, objects, det_thresh);
//     int64 end = cv::getTickCount();
//     double det_time = (end - start) * 1000.0 / cv::getTickFrequency();
//     std::cout << "检测 objects 个数: " << objects.size() << std::endl;
//     std::cout << "检测耗时: " << det_time << " ms" << std::endl;

// #ifdef ANDROID_PLATFORM
//     __android_log_print(ANDROID_LOG_INFO, "PoseDetectAPI", "检测 objects 个数: %zu", objects.size());
//     __android_log_print(ANDROID_LOG_INFO, "PoseDetectAPI", "检测耗时: %.2f ms", det_time);
// #endif

//     // 跟踪耗时
//     start = cv::getTickCount();
//     tracked_objects = tracker->update(objects);
//     end = cv::getTickCount();
//     double track_time = (end - start) * 1000.0 / cv::getTickFrequency();
//     std::cout << "跟踪对象个数: " << tracked_objects.size() << std::endl;
//     std::cout << "跟踪耗时: " << track_time << " ms" << std::endl;

// #ifdef ANDROID_PLATFORM
//     __android_log_print(ANDROID_LOG_INFO, "PoseDetectAPI", "跟踪对象个数: %zu", tracked_objects.size());
//     __android_log_print(ANDROID_LOG_INFO, "PoseDetectAPI", "跟踪耗时: %.2f ms", track_time);
// #endif

//     // // 跨帧关联处理
//     // if (enable_cross_frame) {
//     //     start = cv::getTickCount();
        
//     //     // 保存当前帧的跟踪结果到历史记录
//     //     historical_tracks.push_back(tracked_objects);
//     //     if (historical_tracks.size() > max_association_frames) {
//     //         historical_tracks.erase(historical_tracks.begin());
//     //     }
        
//     //     // 执行跨帧关联
//     //     if (historical_tracks.size() > 1) {
//     //         tracked_objects = this->cross_frame_association(tracked_objects, historical_tracks, 
//     //                                                association_threshold, max_association_frames);
//     //     }
        
//     //     end = cv::getTickCount();
//     //     double association_time = (end - start) * 1000.0 / cv::getTickFrequency();
//     //     std::cout << "跨帧关联耗时: " << association_time << " ms" << std::endl;
        
// // #ifdef ANDROID_PLATFORM
// //         __android_log_print(ANDROID_LOG_INFO, "PoseDetectAPI", "跨帧关联耗时: %.2f ms", association_time);
// // #endif
// //     }

//     return 0;
// }

// int PoseDetectAPI::detect_pose_and_track(const cv::Mat& bgr, std::vector<Object>& objects, std::vector<STrack>& tracked_objects, std::vector<std::vector<keypoint>>& all_points, float det_thresh) {
//     // 检测和跟踪
//     detect_and_track(bgr, objects, tracked_objects, det_thresh);
    
//     // 姿态检测耗时
//     int64 start = cv::getTickCount();
//     all_points.clear();
//     for (auto& track : tracked_objects) {
//         if (track.state == TrackState::Tracked) {
//             // 从跟踪结果中获取边界框
//             Object obj;
//             obj.rect = cv::Rect_<float>(track.tlbr[0], track.tlbr[1], 
//                                        track.tlbr[2] - track.tlbr[0], 
//                                        track.tlbr[3] - track.tlbr[1]);
//             obj.label = 0; // 假设都是人
//             obj.prob = track.score;
            
//             std::vector<keypoint> points;
//             cv::Rect rect_int = obj.rect;
//             pose.detect_pose(bgr, rect_int, points);
//             all_points.push_back(points);
//         }
//     }
//     int64 end = cv::getTickCount();
//     double pose_time = (end - start) * 1000.0 / cv::getTickFrequency();
//     std::cout << "pose耗时: " << pose_time << " ms" << std::endl;
// #ifdef ANDROID_PLATFORM
//     __android_log_print(ANDROID_LOG_INFO, "PoseDetectAPI", "pose耗时: %.2f ms", pose_time);
// #endif

//     return 0;
// }

// 跟踪参数调整方法实现
// void PoseDetectAPI::set_track_buffer(int buffer_size) {
//     // track_buffer = buffer_size;
//     // // 重新初始化跟踪器
//     // if (tracker) {
//     //     delete tracker;
//     // }
//     // tracker = new BYTETracker(frame_rate, track_buffer);
// }

// void PoseDetectAPI::set_frame_rate(int fps) {
//     // frame_rate = fps;
//     // // 重新初始化跟踪器
//     // if (tracker) {
//     //     delete tracker;
//     // }
//     // tracker = new BYTETracker(frame_rate, track_buffer);
// }

// int PoseDetectAPI::get_track_buffer() const {
//     return track_buffer;
// }

// int PoseDetectAPI::get_frame_rate() const {
//     return frame_rate;
// }

// // 跨帧关联方法实现
// void PoseDetectAPI::enable_cross_frame_association(bool enable) {
//     enable_cross_frame = enable;
//     if (enable) {
//         historical_tracks.clear();
//         current_frame_id = 0;
//     }
// }

// void PoseDetectAPI::set_association_threshold(float threshold) {
//     association_threshold = threshold;
// }

// void PoseDetectAPI::set_max_association_frames(int frames) {
//     max_association_frames = frames;
// }

// // 计算两个边界框的IoU
// float PoseDetectAPI::calculate_iou(const cv::Rect_<float>& rect1, const cv::Rect_<float>& rect2) {
//     float x1 = std::max(rect1.x, rect2.x);
//     float y1 = std::max(rect1.y, rect2.y);
//     float x2 = std::min(rect1.x + rect1.width, rect2.x + rect2.width);
//     float y2 = std::min(rect1.y + rect1.height, rect2.y + rect2.height);
    
//     if (x2 < x1 || y2 < y1) return 0.0f;
    
//     float intersection = (x2 - x1) * (y2 - y1);
//     float area1 = rect1.width * rect1.height;
//     float area2 = rect2.width * rect2.height;
//     float union_area = area1 + area2 - intersection;
    
//     return intersection / union_area;
// }

// // 跨帧关联算法
// std::vector<STrack> PoseDetectAPI::cross_frame_association(const std::vector<STrack>& current_tracks, 
//                                           const std::vector<std::vector<STrack>>& historical_tracks,
//                                           float threshold, int max_frames) {
//     std::vector<STrack> enhanced_tracks = current_tracks;
    
//     // 对每个当前跟踪目标，在历史帧中寻找匹配
//     for (auto& current_track : enhanced_tracks) {
//         // if (current_track.state == TrackState::Tracked) {
//         //     std::cout << "Tracked: " << current_track.track_id << std::endl;
//         //     continue; // 已经跟踪的目标不需要关联
//         // }
        
//         float best_iou = 0.0f;
//         int best_match_id = -1;
//         int best_frame_offset = -1;
        
//         std::cout << "max_frames: " << max_frames << std::endl;
//         // 在历史帧中搜索匹配
//         for (int frame_offset = 1; frame_offset <= max_frames && frame_offset <= historical_tracks.size(); ++frame_offset) {
//             const auto& historical_frame = historical_tracks[historical_tracks.size() - frame_offset];
            
//             for (const auto& historical_track : historical_frame) {
//                 if (historical_track.state == TrackState::Tracked) {
//                     // 计算IoU
//                     cv::Rect_<float> current_rect(current_track.tlbr[0], current_track.tlbr[1],
//                                                 current_track.tlbr[2] - current_track.tlbr[0],
//                                                 current_track.tlbr[3] - current_track.tlbr[1]);
//                     cv::Rect_<float> historical_rect(historical_track.tlbr[0], historical_track.tlbr[1],
//                                                    historical_track.tlbr[2] - historical_track.tlbr[0],
//                                                    historical_track.tlbr[3] - historical_track.tlbr[1]);
                    
//                     float iou = this->calculate_iou(current_rect, historical_rect);
                    
//                     if (iou > best_iou && iou > threshold) {
//                         best_iou = iou;
//                         best_match_id = historical_track.track_id;
//                         best_frame_offset = frame_offset;
//                     }
//                 }
//             }
//         }
        
//         // 如果找到匹配，恢复跟踪ID
//         if (best_match_id != -1) {
//             current_track.track_id = best_match_id;
//             current_track.state = TrackState::Tracked;
//             std::cout << "Cross-frame association: Track " << best_match_id 
//                       << " recovered after " << best_frame_offset << " frames (IoU: " << best_iou << ")" << std::endl;
//         }
//     }
    
//     return enhanced_tracks;
// }

