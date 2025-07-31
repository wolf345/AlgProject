#include <jni.h>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include "pose_detect_api.h"
#include <android/log.h>
#include <android/bitmap.h>

// 全局变量
static int max_lost_frames = 10; // 默认最大丢失帧数
static int max_angle_nan_frames = 10; // 默认最大角度NaN帧数

// 全局面积阈值，默认0.8
static float max_person_area_ratio = 0.8f;

// 全局重心跳变阈值，默认50像素
static float gravity_jump_threshold = 50.0f;
static int max_consecutive_jumps_fixed = 10; // 最大连续跳变次数（可通过Java接口设置）

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeCreate(JNIEnv *, jobject) {
    return reinterpret_cast<jlong>(new PoseDetectAPI());
}

JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeDestroy(JNIEnv *, jobject, jlong ptr) {
    delete reinterpret_cast<PoseDetectAPI*>(ptr);
}

JNIEXPORT jboolean JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeInit(JNIEnv *env, jobject, jlong ptr,
                                                    jstring detParam, jstring detBin,
                                                    jstring poseParam, jstring poseBin) {
    auto* api = reinterpret_cast<PoseDetectAPI*>(ptr);
    const char* det_param = env->GetStringUTFChars(detParam, nullptr);
    const char* det_bin = env->GetStringUTFChars(detBin, nullptr);
    const char* pose_param = env->GetStringUTFChars(poseParam, nullptr);
    const char* pose_bin = env->GetStringUTFChars(poseBin, nullptr);

    bool ret = api->init(det_param, det_bin, pose_param, pose_bin);

    env->ReleaseStringUTFChars(detParam, det_param);
    env->ReleaseStringUTFChars(detBin, det_bin);
    env->ReleaseStringUTFChars(poseParam, pose_param);
    env->ReleaseStringUTFChars(poseBin, pose_bin);
    return ret;
}

JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetUseGPU(JNIEnv *, jobject, jlong ptr, jboolean use_gpu) {
    auto* api = reinterpret_cast<PoseDetectAPI*>(ptr);
    api->set_use_gpu(use_gpu);
}

// 设置最大检测丢失帧数
JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetMaxLostFrames(JNIEnv*, jobject, jint value) {
    max_lost_frames = value;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置最大检测丢失帧数: %d", max_lost_frames);
}

// 设置最大角度丢失帧数
JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetMaxAngleNanFrames(JNIEnv*, jobject, jint value) {
    max_angle_nan_frames = value;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置最大角度丢失帧数: %d", max_angle_nan_frames);
}

// 设置最大面积占比
JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetMaxPersonAreaRatio(JNIEnv*, jobject, jfloat value) {
    if (value > 0.0f && value < 1.0f) {
        max_person_area_ratio = value;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置最大面积占比: %.2f", max_person_area_ratio);
    } else {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "非法面积占比参数: %.2f，未生效", value);
    }
}

// 设置重心跳变阈值
JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetGravityJumpThreshold(JNIEnv*, jobject, jfloat value) {
    if (value > 0.0f) {
        gravity_jump_threshold = value;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置重心跳变阈值: %.2f", gravity_jump_threshold);
    } else {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "非法重心跳变阈值参数: %.2f，未生效", value);
    }
}

// 设置最大连续跳变次数
JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetMaxConsecutiveJumps(JNIEnv*, jobject, jint value) {
    if (value > 0) {
        max_consecutive_jumps_fixed = value;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置最大连续跳变次数: %d", max_consecutive_jumps_fixed);
    } else {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "非法最大连续跳变次数参数: %d，未生效", value);
    }
}

// 新增接口：只返回最中心且最大的目标，使用标志点作为角度计算固定点
JNIEXPORT jobjectArray JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeDetectAndPoseNV21MainTargetWithFixedPoint(JNIEnv* env, jobject, jlong ptr,
                                                                      jbyteArray nv21, jint width, jint height, jfloat detThresh, jfloat keypointScoreThresh,
                                                                      jfloat fixedPointX, jfloat fixedPointY) {
    auto* api = reinterpret_cast<PoseDetectAPI*>(ptr);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint");
    /*
        1. 检测目标 → 2. 选择主目标 → 3. 姿态估计 → 4. 重心计算 → 
        5. 跳变检测 → 6. 数据替换(如需要) → 7. 角度计算 → 8. 角度补偿 → 
        9. 构造JNI对象 → 10. 返回结果
    */
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 1111");
    // 参数有效性检查
    if (!api || !nv21 || width <= 0 || height <= 0 || detThresh < 0 || keypointScoreThresh < 0) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "参数无效: api=%p, nv21=%p, width=%d, height=%d, detThresh=%f, keypointScoreThresh=%f", 
                           api, nv21, width, height, detThresh, keypointScoreThresh);
        return nullptr;
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 2222");

    // 1. 获取像素数据
    // 转换为nv21格式
    jbyte* nv21_ptr = env->GetByteArrayElements(nv21, 0);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 222200");
    cv::Mat nv21_mat(height + height / 2, width, CV_8UC1, (unsigned char*)nv21_ptr);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 222211");
    //cv::imwrite("/data/data/com.lp.smsrecord/nv21_mat.jpg", nv21_mat);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 222222");
    cv::Mat img3;
    cv::cvtColor(nv21_mat, img3, cv::COLOR_YUV2BGR_NV21);
    //cv::imwrite("/data/data/com.lp.smsrecord/img3_bgr.jpg", img3);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 3333");
    // 顺时针旋转90°
    cv::Mat bgr_rotated;
    cv::rotate(img3, bgr_rotated, cv::ROTATE_90_CLOCKWISE);
    //cv::imwrite("/data/data/com.lp.smsrecord/bgr_rotated.jpg", bgr_rotated);

    env->ReleaseByteArrayElements(nv21, nv21_ptr, 0);
    
    // 2. 检测
    std::vector<Object> objects;
    api->detect(bgr_rotated, objects, detThresh);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 4444");
    // 3. 检测补偿机制
    static std::vector<Object> last_objects_main_fixed;
    static int lost_count_main_fixed = 0;
    static int last_object_count_main_fixed = 0;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 5555");
    // 检测后补偿 - 基于objects数量变化
    if (objects.size() != last_object_count_main_fixed && lost_count_main_fixed < max_lost_frames) {
        // 补偿
        objects = last_objects_main_fixed;
        lost_count_main_fixed++;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "检测补偿(MainTargetFixed): 使用上一帧结果, 丢失计数: %d/%d", lost_count_main_fixed, max_lost_frames);
    } else {
        // 用新结果
        last_objects_main_fixed = objects;
        last_object_count_main_fixed = objects.size();
        lost_count_main_fixed = 0;
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 6666");
    // 4. 选择最中心且最大的目标
    /*
        // 选择最中心最大目标的原理：
        // 1. 首先过滤掉面积占比超过阈值（如0.8）的检测框，避免误报。
        // 2. 对每个检测到的人体框，计算其中心点与图像中心的欧氏距离的平方（dist2center）。
        // 3. 计算每个人体框的面积（area）。
        // 4. 综合得分score = dist2center - area * 0.01f，距离中心越近、面积越大，score越小。
        // 5. 选择score最小的目标作为主目标；若score相同则优先面积更大的目标。
    */
    int new_width = bgr_rotated.cols;
    int new_height = bgr_rotated.rows;
    float cx = new_width / 2.0f;
    float cy = new_height / 2.0f;
    int best_idx = -1;
    float best_score = 1e9;
    float best_area = 0;
    for (size_t i = 0; i < objects.size(); ++i) {
        // 误报检测：如果检测框占图片面积超过80%，则认为是误报
        float image_area = new_width * new_height;
        float object_area = objects[i].rect.width * objects[i].rect.height;
        float area_ratio = object_area / image_area;
        if (area_ratio > max_person_area_ratio) {
            continue; // 跳过这个检测结果
        }
        const Object& obj = objects[i];
        float obj_cx = obj.rect.x + obj.rect.width / 2.0f;
        float obj_cy = obj.rect.y + obj.rect.height / 2.0f;
        float dist2center = (obj_cx - cx) * (obj_cx - cx) + (obj_cy - cy) * (obj_cy - cy);
        float area = obj.rect.width * obj.rect.height;
        float score = dist2center - area * 0.01f;
        if (score < best_score || (fabs(score - best_score) < 1e-3 && area > best_area)) {
            best_score = score;
            best_area = area;
            best_idx = i;
        }
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 7777");
    // 5. 对主目标做姿态估计
    if (best_idx < 0) return nullptr;
    const Object* obj_ptr = &objects[best_idx];
    std::vector<keypoint> points;
    api->detect_pose(bgr_rotated, *obj_ptr, points);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 8888");
    // 检查关键点数组是否有效
    if (points.empty()) {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "关键点数组无效，返回null");
        return nullptr;
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 9999");    
    // 6. 构造Java返回对象
    jclass poseResultCls = env->FindClass("com/example/posedetect/PoseResult");
    if (poseResultCls == nullptr) return nullptr;
    // 注意：构造方法签名要加上两个float
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 101010");
    jmethodID ctor = env->GetMethodID(poseResultCls, "<init>", "(FFFFF[IFFFFFFFF)V");
    if (ctor == nullptr) return nullptr;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 111111");  
    // 角度补偿机制 - 基于角度是否为NaN
    /*
     // 角度补偿原理：
     // 姿态估计过程中，部分帧可能因关键点置信度低或检测失败导致角度计算结果为NaN（无效值）。
     // 为保证输出角度的连续性与稳定性，采用角度补偿机制：
     // 1. 若当前帧角度为NaN，且存在上一帧有效角度，且NaN连续帧数未超过阈值，则用上一帧角度补偿当前帧。
     // 2. 若当前帧角度有效，则更新保存为“上一帧角度”，并重置NaN计数器。
     // 3. 若NaN连续帧数超过阈值，则不再补偿，输出NaN，直到下次获得有效角度。
     // 这样可有效减少因偶发检测失败导致的角度突变或丢失，提高姿态输出的鲁棒性。
     */
    static int trunk_angle_nan_count_fixed = 0;
    static int head_angle_nan_count_fixed = 0;
    static float last_angleTrunkX_fixed = NAN, last_angleTrunkY_fixed = NAN, last_angleHeadX_fixed = NAN, last_angleHeadY_fixed = NAN;
    // 是否存在上一帧角度，如果不加此判断，则角度补偿机制会一直补偿
    static bool has_last_angles_fixed = false;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 121212");
    // 先计算当前帧的角度
    std::vector<int> head_indices = {0, 1, 2, 3, 4};
    std::vector<int> trunk_indices = {5, 6, 11, 12};
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 131313");
    // 头部重心
    float sum_x = 0, sum_y = 0, sum_score = 0;
    int valid_head = 0;
    for (int idx : head_indices) {
        if (idx < points.size() && points[idx].score > keypointScoreThresh) {
            sum_x += points[idx].x * points[idx].score;
            sum_y += points[idx].y * points[idx].score;
            sum_score += points[idx].score;
            valid_head++;
        }
    }
    cv::Point2f head_gravity(0,0);
    // head_valid: 头部重心有效
    bool head_valid = false;
    if (valid_head >= 2 && sum_score > 0) {
        head_gravity.x = sum_x / sum_score;
        head_gravity.y = sum_y / sum_score;
        head_valid = true;
    } else {
        head_gravity.x = head_gravity.y = NAN;
        head_valid = false;
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 141414");
    // 躯干重心
    sum_x = sum_y = sum_score = 0;
    int valid_trunk = 0;
    for (int idx : trunk_indices) {
        if (idx < points.size() && points[idx].score > keypointScoreThresh) {
            sum_x += points[idx].x * points[idx].score;
            sum_y += points[idx].y * points[idx].score;
            sum_score += points[idx].score;
            valid_trunk++;
        }
    }
    cv::Point2f trunk_gravity(0,0);
    //truck_valid: 躯干重心有效
    bool trunk_valid = (valid_trunk >= 2 && sum_score > 0 && std::isfinite(head_gravity.x));
    if (trunk_valid) {
        trunk_gravity.x = sum_x / sum_score;
        trunk_gravity.y = sum_y / sum_score;
    } else {
        trunk_gravity.x = trunk_gravity.y = NAN;
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 151515");
    // 脚踝中点
    // ankle_valid: 脚踝中点有效
    bool ankle_valid = (points.size() > 16 &&
        points[15].score > keypointScoreThresh &&
        points[16].score > keypointScoreThresh && std::isfinite(head_gravity.x));
    cv::Point2f ankle_center(0,0);
    if (ankle_valid) {
        ankle_center.x = (points[15].x + points[16].x) / 2.0f;
        ankle_center.y = (points[15].y + points[16].y) / 2.0f;
    } else {
        ankle_center.x = ankle_center.y = NAN;
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 161616");
    // 重心跳变检测（在角度计算之前）
    static cv::Point2f last_trunk_gravity_fixed(0, 0);
    static cv::Point2f last_head_gravity_fixed(0, 0);
    static bool has_last_gravity_fixed = false;
    static int frame_count_fixed = 0;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 171717");
    frame_count_fixed++;
    bool gravity_jump_detected = false;
    std::string jump_info = "";
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 181818");
    float trunk_distance = 0.0f, head_distance = 0.0f;
    if (has_last_gravity_fixed) {
        // 检查躯干重心跳变
        if (std::isfinite(trunk_gravity.x) && std::isfinite(trunk_gravity.y) && 
            std::isfinite(last_trunk_gravity_fixed.x) && std::isfinite(last_trunk_gravity_fixed.y)) {
            trunk_distance = std::sqrt(
                std::pow(trunk_gravity.x - last_trunk_gravity_fixed.x, 2) + 
                std::pow(trunk_gravity.y - last_trunk_gravity_fixed.y, 2)
            );
            if (trunk_distance > gravity_jump_threshold) {
                gravity_jump_detected = true;
                jump_info += "trunk jump: " + std::to_string(trunk_distance) + "px ";
            }
        }
        
        // 检查头部重心跳变
        if (std::isfinite(head_gravity.x) && std::isfinite(head_gravity.y) && 
            std::isfinite(last_head_gravity_fixed.x) && std::isfinite(last_head_gravity_fixed.y)) {
            head_distance = std::sqrt(
                std::pow(head_gravity.x - last_head_gravity_fixed.x, 2) + 
                std::pow(head_gravity.y - last_head_gravity_fixed.y, 2)
            );
            if (head_distance > gravity_jump_threshold) {
                gravity_jump_detected = true;
                jump_info += "head jump: " + std::to_string(head_distance) + "px ";
            }
        }
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 191919");
    // 重心跳变处理：简化逻辑，obj跳变根据重心跳变更新
    static cv::Point2f last_valid_trunk_gravity_fixed(0, 0), last_valid_head_gravity_fixed(0, 0);
    static std::vector<keypoint> last_valid_points_fixed;
    static Object last_valid_obj_fixed;
    static bool has_last_valid_results_fixed = false;
    static bool use_previous_frame_fixed = false;
    static int consecutive_jump_count_fixed = 0; // 连续跳变计数
    // 使用全局变量 max_consecutive_jumps_fixed，可通过Java接口设置
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 202020");
    // 检测到跳变时的处理
    if (gravity_jump_detected) {
        consecutive_jump_count_fixed++;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "*** 重心跳变检测到！帧号: %d - %s ***", frame_count_fixed, jump_info.c_str());
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "连续跳变次数: %d/%d", consecutive_jump_count_fixed, max_consecutive_jumps_fixed);
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "gravity_jump_detected: %d", gravity_jump_detected);
        // 如果连续跳变次数过多，重置计数并接受当前结果
        if (consecutive_jump_count_fixed >= max_consecutive_jumps_fixed) {
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "连续跳变次数过多，接受当前结果");
            consecutive_jump_count_fixed = 0;
            use_previous_frame_fixed = false;
        } else if (has_last_valid_results_fixed) {
            // 使用上一帧结果
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "使用上一帧的关键点、object和重心");
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "last_valid_points_fixed: %d", last_valid_points_fixed.size());
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "last_valid_obj_fixed: %d", last_valid_obj_fixed.rect.x);
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "last_valid_trunk_gravity_fixed: %d", last_valid_trunk_gravity_fixed.x);
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "last_valid_head_gravity_fixed: %d", last_valid_head_gravity_fixed.x);
            // 记录纠正前的坐标
            cv::Point2f original_trunk = trunk_gravity;
            cv::Point2f original_head = head_gravity;
            
            points = last_valid_points_fixed;
            // obj跳变根据重心跳变更新
            obj_ptr = &last_valid_obj_fixed;
            
            // 跳变纠正：直接使用上一帧的重心，不管当前是否有效
            trunk_gravity = last_valid_trunk_gravity_fixed;
            head_gravity = last_valid_head_gravity_fixed;
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "纠正躯干重心: (%.1f, %.1f) -> (%.1f, %.1f)", original_trunk.x, original_trunk.y, trunk_gravity.x, trunk_gravity.y);
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "纠正头部重心: (%.1f, %.1f) -> (%.1f, %.1f)", original_head.x, original_head.y, head_gravity.x, head_gravity.y);
            use_previous_frame_fixed = true;
        } else {
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "*** 重心跳变检测到但无上一帧有效结果！帧号: %d - %s ***", frame_count_fixed, jump_info.c_str());
            use_previous_frame_fixed = false;
        }
    } else {
        // 没有检测到跳变，重置连续跳变计数
        consecutive_jump_count_fixed = 0;
        use_previous_frame_fixed = false;
    }
    
    // 保存当前有效结果（在跳变处理后）
    if (trunk_valid || valid_head >= 2) {
        // 保存当前帧的原始结果，用于下一帧的跳变检测
        last_valid_points_fixed = points;
        last_valid_obj_fixed = *obj_ptr;
        if (trunk_valid) {
            last_valid_trunk_gravity_fixed = trunk_gravity;
        }
        if (valid_head >= 2) {
            last_valid_head_gravity_fixed = head_gravity;
        }
        has_last_valid_results_fixed = true;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "保存有效结果 - 躯干有效: %s 头部有效: %s", trunk_valid ? "true" : "false", (valid_head >= 2) ? "true" : "false");
        if (trunk_valid) {
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "  躯干: (%.1f, %.1f)", trunk_gravity.x, trunk_gravity.y);
        }
        if (valid_head >= 2) {
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "  头部: (%.1f, %.1f)", head_gravity.x, head_gravity.y);
        }
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 212121");
    // 保存当前重心用于下次检测
    last_trunk_gravity_fixed = trunk_gravity;
    last_head_gravity_fixed = head_gravity;
    has_last_gravity_fixed = true;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 222222");
    // 计算当前帧的角度 - 以固定标志点作为参考点
    /*
     * 角度计算公式（以固定标志点作为参考点）：
     * 躯干角度：atan2(dy_trunk, dx_trunk) * 180.0f / CV_PI;
     * 头部角度：atan2(dy_head, dx_head) * 180.0f / CV_PI;
     * 其中：
     * dx_trunk = trunk_gravity.x - fixedPointX;  // 躯干重心到标志点的X方向距离
     * dy_trunk = trunk_gravity.y - fixedPointY;  // 躯干重心到标志点的Y方向距离
     * dx_head = head_gravity.x - fixedPointX;    // 头部重心到标志点的X方向距离
     * dy_head = head_gravity.y - fixedPointY;    // 头部重心到标志点的Y方向距离
     * 
     * 角度补偿机制：
     * 如果当前帧的角度为NaN，则使用上一帧的角度
     * 如果当前帧的角度为有效，则重置计数器
     * 如果当前帧的角度为无效，则不进行补偿
     * 
     * angleTrunkX：标志点-躯干角度X（以标志点为原点，躯干重心的角度）
     * angleTrunkY：标志点-躯干角度Y（以标志点为原点，躯干重心的角度）
     * angleHeadX：标志点-头部角度X（以标志点为原点，头部重心的角度）
     * angleHeadY：标志点-头部角度Y（以标志点为原点，头部重心的角度）
    */
    float angleTrunkX = NAN, angleTrunkY = NAN, angleHeadX = NAN, angleHeadY = NAN;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 232323");
    // 躯干角度-标志点
    if (trunk_valid) {
        float dx_trunk = trunk_gravity.x - fixedPointX;
        float dy_trunk = trunk_gravity.y - fixedPointY;
        angleTrunkX = atan2(dy_trunk, dx_trunk) * 180.0f / CV_PI;
        angleTrunkY = atan2(dx_trunk, dy_trunk) * 180.0f / CV_PI;
    }
    // 头部角度-标志点
    if (valid_head >= 2 && std::isfinite(head_gravity.x)) {
        float dx_head = head_gravity.x - fixedPointX;
        float dy_head = head_gravity.y - fixedPointY;
        angleHeadX = atan2(dy_head, dx_head) * 180.0f / CV_PI;
        angleHeadY = atan2(dx_head, dy_head) * 180.0f / CV_PI;
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 242424");
    // 分别检查躯干角度和头部角度是否为NaN
    bool trunk_angle_is_nan = !std::isfinite(angleTrunkX) || !std::isfinite(angleTrunkY);
    bool head_angle_is_nan = !std::isfinite(angleHeadX) || !std::isfinite(angleHeadY);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 252525");
    // 标志点-躯干角度补偿
    if (trunk_angle_is_nan && has_last_angles_fixed && trunk_angle_nan_count_fixed < max_angle_nan_frames) {
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "躯干角度补偿(FixedPoint): 检测到NaN角度，使用上一帧躯干角度, NaN计数: %d/%d", trunk_angle_nan_count_fixed, max_angle_nan_frames);
        angleTrunkX = last_angleTrunkX_fixed;
        angleTrunkY = last_angleTrunkY_fixed;
        trunk_angle_nan_count_fixed++;
    } else {
        // 保存当前帧的躯干角度用于下次补偿
        last_angleTrunkX_fixed = angleTrunkX;
        last_angleTrunkY_fixed = angleTrunkY;
        has_last_angles_fixed = true; // 确保有上一帧角度
        
        if (!trunk_angle_is_nan) {
            // 躯干角度有效，重置计数器
            trunk_angle_nan_count_fixed = 0;
        }
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 262626");
    // 标志点-头部角度补偿
    if (head_angle_is_nan && has_last_angles_fixed && head_angle_nan_count_fixed < max_angle_nan_frames) {
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "头部角度补偿(FixedPoint): 检测到NaN角度，使用上一帧头部角度, NaN计数: %d/%d", head_angle_nan_count_fixed, max_angle_nan_frames);
        angleHeadX = last_angleHeadX_fixed;
        angleHeadY = last_angleHeadY_fixed;
        head_angle_nan_count_fixed++;
    } else {
        // 保存当前帧的头部角度用于下次补偿
        last_angleHeadX_fixed = angleHeadX;
        last_angleHeadY_fixed = angleHeadY;
        
        if (!head_angle_is_nan) {
            // 头部角度有效，重置计数器
            head_angle_nan_count_fixed = 0;
        }
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 272727");
    // 使用正确的关键点数据（可能是上一帧的）
    const std::vector<keypoint>& display_points = use_previous_frame_fixed ? last_valid_points_fixed : points;
    jintArray kpArr = env->NewIntArray(display_points.size() * 2);
    std::vector<jint> kpVec;
    for (const auto& kp : display_points) {
        kpVec.push_back(static_cast<jint>(kp.x));
        kpVec.push_back(static_cast<jint>(kp.y));
    }
    env->SetIntArrayRegion(kpArr, 0, kpVec.size(), kpVec.data());
    
    // 直接将这些角度返回给Java端，Java端用Float.isNaN判断有效性
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 282828");
    // JNI对象构造
    const Object& display_obj = use_previous_frame_fixed ? last_valid_obj_fixed : *obj_ptr;
    //返回值分别是：x, y, w, h, prob, keypoints, angleTrunkX, angleTrunkY, angleHeadX, angleHeadY, trunkCenterX, trunkCenterY, headCenterX, headCenterY
    // x, y, w, h, prob: 检测框的左上角坐标、宽、高、置信度
    // keypoints: 关键点数组
    // angleTrunkX, angleTrunkY: 躯干角度X, Y
    // angleHeadX, angleHeadY: 头部角度X, Y
    // trunkCenterX, trunkCenterY: 躯干重心X, Y
    // headCenterX, headCenterY: 头部重心X, Y
    jobject poseObj = env->NewObject(poseResultCls, ctor,
        display_obj.rect.x, display_obj.rect.y, display_obj.rect.width, display_obj.rect.height, display_obj.prob, kpArr,
        angleTrunkX, angleTrunkY, angleHeadX, angleHeadY,
        trunk_gravity.x, trunk_gravity.y, head_gravity.x, head_gravity.y);
    env->DeleteLocalRef(kpArr);

    // 创建长度为1的数组
    jobjectArray jArr = env->NewObjectArray(1, poseResultCls, nullptr);
    env->SetObjectArrayElement(jArr, 0, poseObj);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MainTargetWithFixedPoint 292929");
    return jArr;
}

// 新增：直接接收Bitmap的检测接口（简化版，无补偿）
JNIEXPORT jobjectArray JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeDetectAndPoseBitmapWithFixedPoint(JNIEnv* env, jobject, jlong ptr,
                                                                                   jobject bitmap, jfloat detThresh, jfloat keypointScoreThresh,
                                                                                   jfloat fixedPointX, jfloat fixedPointY) {
    auto* api = reinterpret_cast<PoseDetectAPI*>(ptr);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseBitmapWithFixedPoint");
    
    // 参数有效性检查
    if (!api || !bitmap || detThresh < 0 || keypointScoreThresh < 0) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "参数无效: api=%p, bitmap=%p, detThresh=%f, keypointScoreThresh=%f", 
                           api, bitmap, detThresh, keypointScoreThresh);
        return nullptr;
    }
    
    // 将Android Bitmap转换为OpenCV Mat
    AndroidBitmapInfo info;
    void* pixels;
    int ret = AndroidBitmap_getInfo(env, bitmap, &info);
    if (ret != ANDROID_BITMAP_RESULT_SUCCESS) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "AndroidBitmap_getInfo failed: %d", ret);
        return nullptr;
    }
    
    ret = AndroidBitmap_lockPixels(env, bitmap, &pixels);
    if (ret != ANDROID_BITMAP_RESULT_SUCCESS) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "AndroidBitmap_lockPixels failed: %d", ret);
        return nullptr;
    }
    
    // 创建OpenCV Mat
    cv::Mat img(info.height, info.width, CV_8UC4, pixels);
    cv::Mat bgr;
    cv::cvtColor(img, bgr, cv::COLOR_RGBA2BGR);
    
    // 顺时针旋转90°
    cv::Mat bgr_rotated = bgr.clone();
    //cv::rotate(bgr, bgr_rotated, cv::ROTATE_90_CLOCKWISE);
    
    AndroidBitmap_unlockPixels(env, bitmap);
    
    // 2. 检测
    std::vector<Object> objects;
    api->detect(bgr_rotated, objects, detThresh);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "检测到 %zu 个目标", objects.size());
    
    // 3. 选择最中心且最大的目标
    int new_width = bgr_rotated.cols;
    int new_height = bgr_rotated.rows;
    float cx = new_width / 2.0f;
    float cy = new_height / 2.0f;
    int best_idx = -1;
    float best_score = 1e9;
    float best_area = 0;
    for (size_t i = 0; i < objects.size(); ++i) {
        // 误报检测：如果检测框占图片面积超过80%，则认为是误报
        float image_area = new_width * new_height;
        float object_area = objects[i].rect.width * objects[i].rect.height;
        float area_ratio = object_area / image_area;
        if (area_ratio > max_person_area_ratio) {
            continue; // 跳过这个检测结果
        }
        const Object& obj = objects[i];
        float obj_cx = obj.rect.x + obj.rect.width / 2.0f;
        float obj_cy = obj.rect.y + obj.rect.height / 2.0f;
        float dist2center = (obj_cx - cx) * (obj_cx - cx) + (obj_cy - cy) * (obj_cy - cy);
        float area = obj.rect.width * obj.rect.height;
        float score = dist2center - area * 0.01f;
        if (score < best_score || (fabs(score - best_score) < 1e-3 && area > best_area)) {
            best_score = score;
            best_area = area;
            best_idx = i;
        }
    }
    
    // 4. 对主目标做姿态估计
    if (best_idx < 0) return nullptr;
    const Object* obj_ptr = &objects[best_idx];
    std::vector<keypoint> points;
    api->detect_pose(bgr_rotated, *obj_ptr, points);
    
    // 检查关键点数组是否有效
    if (points.empty()) {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "关键点数组无效，返回null");
        return nullptr;
    }
    
    // 5. 构造Java返回对象
    jclass poseResultCls = env->FindClass("com/example/posedetect/PoseResult");
    if (poseResultCls == nullptr) return nullptr;
    
    jmethodID ctor = env->GetMethodID(poseResultCls, "<init>", "(FFFFF[IFFFFFFFF)V");
    if (ctor == nullptr) return nullptr;
    
    // 6. 计算重心
    std::vector<int> head_indices = {0, 1, 2, 3, 4};
    std::vector<int> trunk_indices = {5, 6, 11, 12};
    
    // 头部重心
    float sum_x = 0, sum_y = 0, sum_score = 0;
    int valid_head = 0;
    for (int idx : head_indices) {
        if (idx < points.size() && points[idx].score > keypointScoreThresh) {
            sum_x += points[idx].x * points[idx].score;
            sum_y += points[idx].y * points[idx].score;
            sum_score += points[idx].score;
            valid_head++;
        }
    }
    cv::Point2f head_gravity(0,0);
    if (valid_head >= 2 && sum_score > 0) {
        head_gravity.x = sum_x / sum_score;
        head_gravity.y = sum_y / sum_score;
    } else {
        head_gravity.x = head_gravity.y = NAN;
    }
    
    // 躯干重心
    sum_x = sum_y = sum_score = 0;
    int valid_trunk = 0;
    for (int idx : trunk_indices) {
        if (idx < points.size() && points[idx].score > keypointScoreThresh) {
            sum_x += points[idx].x * points[idx].score;
            sum_y += points[idx].y * points[idx].score;
            sum_score += points[idx].score;
            valid_trunk++;
        }
    }
    cv::Point2f trunk_gravity(0,0);
    if (valid_trunk >= 2 && sum_score > 0) {
        trunk_gravity.x = sum_x / sum_score;
        trunk_gravity.y = sum_y / sum_score;
    } else {
        trunk_gravity.x = trunk_gravity.y = NAN;
    }
    
    // 7. 计算角度
    float angleTrunkX = NAN, angleTrunkY = NAN, angleHeadX = NAN, angleHeadY = NAN;
    
    // 躯干角度-标志点
    if (std::isfinite(trunk_gravity.x) && std::isfinite(trunk_gravity.y)) {
        float dx_trunk = trunk_gravity.x - fixedPointX;
        float dy_trunk = trunk_gravity.y - fixedPointY;
        angleTrunkX = atan2(dy_trunk, dx_trunk) * 180.0f / CV_PI;
        angleTrunkY = atan2(dx_trunk, dy_trunk) * 180.0f / CV_PI;
    }
    
    // 头部角度-标志点
    if (std::isfinite(head_gravity.x) && std::isfinite(head_gravity.y)) {
        float dx_head = head_gravity.x - fixedPointX;
        float dy_head = head_gravity.y - fixedPointY;
        angleHeadX = atan2(dy_head, dx_head) * 180.0f / CV_PI;
        angleHeadY = atan2(dx_head, dy_head) * 180.0f / CV_PI;
    }
    
    // 8. 构造返回数据
    jintArray kpArr = env->NewIntArray(points.size() * 2);
    std::vector<jint> kpVec;
    for (const auto& kp : points) {
        kpVec.push_back(static_cast<jint>(kp.x));
        kpVec.push_back(static_cast<jint>(kp.y));
    }
    env->SetIntArrayRegion(kpArr, 0, kpVec.size(), kpVec.data());
    
    // JNI对象构造
    jobject poseObj = env->NewObject(poseResultCls, ctor,
        obj_ptr->rect.x, obj_ptr->rect.y, obj_ptr->rect.width, obj_ptr->rect.height, obj_ptr->prob, kpArr,
        angleTrunkX, angleTrunkY, angleHeadX, angleHeadY,
        trunk_gravity.x, trunk_gravity.y, head_gravity.x, head_gravity.y);
    env->DeleteLocalRef(kpArr);

    // 创建长度为1的数组
    jobjectArray jArr = env->NewObjectArray(1, poseResultCls, nullptr);
    env->SetObjectArrayElement(jArr, 0, poseObj);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseBitmapWithFixedPoint completed");
    return jArr;
}

}