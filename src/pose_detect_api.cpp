#include "pose_detect_api.h"
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/core.hpp>

// const char* PoseDetectAPI::DET_MODEL_TYPE = "rtmdet-nano";
// const char* PoseDetectAPI::POSE_MODEL_TYPE = "rtmpose-t";
// const int PoseDetectAPI::DET_TARGET_SIZE[2] = {320, 320};
// const int PoseDetectAPI::POSE_TARGET_SIZE[2] = {192, 256};
// const float PoseDetectAPI::DET_MEAN_VALS[3] = {103.53f, 116.28f, 123.675f};
// const float PoseDetectAPI::POSE_MEAN_VALS[3] = {123.675f, 116.28f, 103.53f};
// const float PoseDetectAPI::DET_NORM_VALS[3] = {1.0f / 57.375f, 1.0f / 57.12f, 1.0f / 58.395f};
// const float PoseDetectAPI::POSE_NORM_VALS[3] = {1.0f / 58.395f, 1.0f / 57.12f, 1.0f / 57.375f};

// 构造函数实现
PoseDetectAPI::PoseDetectAPI() = default;

// 析构函数实现
PoseDetectAPI::~PoseDetectAPI() = default;

// int PoseDetectAPI::load(bool use_gpu) {
//     det.load(DET_MODEL_TYPE, DET_TARGET_SIZE, DET_MEAN_VALS, DET_NORM_VALS, use_gpu);
//     pose.load(POSE_MODEL_TYPE, POSE_TARGET_SIZE, POSE_MEAN_VALS, POSE_NORM_VALS, use_gpu);
//     return 0;
// }


int PoseDetectAPI::detect(const cv::Mat& bgr, std::vector<Object>& objects, float det_thresh) {
    int64 start = cv::getTickCount();
    det.detect(bgr, objects, det_thresh);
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

