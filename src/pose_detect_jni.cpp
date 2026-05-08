#include <jni.h>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
//#include <opencv2/imgcodecs.hpp>
#include <opencv2/opencv.hpp>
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

// 多目标检测相关全局变量
static int multi_target_top_n = -1; // 默认选择所有目标
static int multi_target_selected_target = -1; // 默认对所有目标进行姿态检测
static bool multi_target_use_area_sort = false; // 默认使用综合评分排序
static float multi_target_fixed_point_x = 0.0f; // 默认固定点X坐标
static float multi_target_fixed_point_y = 0.0f; // 默认固定点Y坐标
static float multi_target_det_thresh = 0.3f; // 默认检测阈值
static float multi_target_keypoint_score_thresh = 0.3f; // 默认关键点分数阈值
static int multi_target_rotation = 1; // 默认旋转90° (0=0°, 1=90°, 2=180°, 3=270°)
static bool is_first_frame_multi = true; // 标记多目标检测是否是第一帧
static bool is_first_frame_main_fixed = true; // 标记主目标检测是否是第一帧

// 运动检测相关全局变量
static std::vector<cv::Point2f> last_centers_multi; // 保存上一帧目标中心点

// 边缘检测相关全局变量
static float edge_threshold = 0.05f;       // 边缘阈值，距离边缘5%以内
static int edge_target_count = 0;          // 记录接近边缘的目标数量
static int last_edge_target_count = 0;     // 记录上一帧接近边缘的目标数量

// 图像裁剪相关全局变量
static float image_crop_width_ratio = 1.0f;   // 图像宽度裁剪比例，默认1.0（不裁剪）
static float image_crop_height_ratio = 1.0f;  // 图像高度裁剪比例，默认1.0（不裁剪）

// 16:9处理方式全局变量
static bool use_crop_for_16_9 = false;         // true=裁切为9:9，false=补padding为9:9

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

// 设置多目标检测参数
JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetMultiTargetTopN(JNIEnv*, jobject, jint value) {
    multi_target_top_n = value;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置多目标检测TopN: %d", multi_target_top_n);
}

JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetMultiTargetSelectedTarget(JNIEnv*, jobject, jint value) {
    multi_target_selected_target = value;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置多目标检测选中目标: %d", multi_target_selected_target);
}

JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetMultiTargetUseAreaSort(JNIEnv*, jobject, jboolean value) {
    multi_target_use_area_sort = value;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置多目标检测排序方法: %s", multi_target_use_area_sort ? "面积排序" : "综合评分排序");
}

JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetMultiTargetFixedPoint(JNIEnv*, jobject, jfloat x, jfloat y) {
    multi_target_fixed_point_x = x;
    multi_target_fixed_point_y = y;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置多目标检测固定点: (%.2f, %.2f)", multi_target_fixed_point_x, multi_target_fixed_point_y);
}

// 设置多目标检测阈值
JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetMultiTargetDetThresh(JNIEnv*, jobject, jfloat value) {
    if (value >= 0.0f && value <= 1.0f) {
        multi_target_det_thresh = value;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置多目标检测阈值: %.2f", multi_target_det_thresh);
    } else {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "非法检测阈值参数: %.2f，未生效", value);
    }
}

// 设置多目标关键点分数阈值
JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetMultiTargetKeypointScoreThresh(JNIEnv*, jobject, jfloat value) {
    if (value >= 0.0f && value <= 1.0f) {
        multi_target_keypoint_score_thresh = value;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置多目标关键点分数阈值: %.2f", multi_target_keypoint_score_thresh);
    } else {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "非法关键点分数阈值参数: %.2f，未生效", value);
    }
}

// 设置多目标图像旋转
JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetMultiTargetRotation(JNIEnv*, jobject, jint value) {
    if (value >= 0 && value <= 3) {
        multi_target_rotation = value;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置多目标图像旋转: %d (0=0°, 1=90°, 2=180°, 3=270°)", multi_target_rotation);
    } else {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "非法旋转参数: %d，未生效 (有效范围: 0-3)", value);
    }
}

// 设置边缘检测阈值
JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetEdgeThreshold(JNIEnv*, jobject, jfloat value) {
    if (value > 0.0f && value < 1.0f) {
        edge_threshold = value;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置边缘检测阈值: %.2f (距离边缘%.1f%%以内)", edge_threshold, edge_threshold * 100);
    } else {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "非法边缘检测阈值: %.2f，有效范围: 0.0-1.0，未生效", value);
    }
}

// 设置图像宽度裁剪比例
JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetImageCropWidthRatio(JNIEnv*, jobject, jfloat value) {
    if (value > 0.0f && value <= 1.0f) {
        image_crop_width_ratio = value;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置图像宽度裁剪比例: %.2f (%.1f%%)", image_crop_width_ratio, image_crop_width_ratio * 100);
    } else {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "非法图像宽度裁剪比例: %.2f，有效范围: 0.0-1.0，未生效", value);
    }
}

// 设置图像高度裁剪比例
JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetImageCropHeightRatio(JNIEnv*, jobject, jfloat value) {
    if (value > 0.0f && value <= 1.0f) {
        image_crop_height_ratio = value;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置图像高度裁剪比例: %.2f (%.1f%%)", image_crop_height_ratio, image_crop_height_ratio * 100);
    } else {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "非法图像高度裁剪比例: %.2f，有效范围: 0.0-1.0，未生效", value);
    }
}

// 设置16:9图像处理方式
JNIEXPORT void JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeSetUseCropFor16_9(JNIEnv*, jobject, jboolean useCrop) {
    use_crop_for_16_9 = useCrop;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "设置16:9图像处理方式: %s", use_crop_for_16_9 ? "裁切为9:9" : "补padding为9:9");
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
    // 检测后补偿 - 基于objects数量变化，第一帧不进行补偿
    if (!is_first_frame_main_fixed && objects.size() != last_object_count_main_fixed && lost_count_main_fixed < max_lost_frames) {
        // 补偿
        objects = last_objects_main_fixed;
        lost_count_main_fixed++;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "检测补偿(MainTargetFixed): 使用上一帧结果, 丢失计数: %d/%d", lost_count_main_fixed, max_lost_frames);
    } else {
        // 用新结果
        last_objects_main_fixed = objects;
        last_object_count_main_fixed = objects.size();
        lost_count_main_fixed = 0;
        if (is_first_frame_main_fixed) {
            is_first_frame_main_fixed = false;
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "主目标检测第一帧完成，后续将启用补偿机制");
        }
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
     // 2. 若当前帧角度有效，则更新保存为"上一帧角度"，并重置NaN计数器。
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
    // bool ankle_valid = (points.size() > 16 &&
    //     points[15].score > keypointScoreThresh &&
    //     points[16].score > keypointScoreThresh && std::isfinite(head_gravity.x));
    // cv::Point2f ankle_center(0,0);
    // if (ankle_valid) {
    //     ankle_center.x = (points[15].x + points[16].x) / 2.0f;
    //     ankle_center.y = (points[15].y + points[16].y) / 2.0f;
    // } else {
    //     ankle_center.x = ankle_center.y = NAN;
    // }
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
                         __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "last_valid_points_fixed: %zu", last_valid_points_fixed.size());
             __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "last_valid_obj_fixed: %.1f", last_valid_obj_fixed.rect.x);
             __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "last_valid_trunk_gravity_fixed: %.1f", last_valid_trunk_gravity_fixed.x);
             __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "last_valid_head_gravity_fixed: %.1f", last_valid_head_gravity_fixed.x);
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
    // angleTrunkX, angleTrunkY: 躯干-标志点角度, X, Y
    // angleHeadX, angleHeadY: 头部-标志点角度, X, Y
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


static bool write_image = false;
// 新增：多目标检测接口（基于multi_target_demo逻辑，NV21格式）
JNIEXPORT jobjectArray JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeDetectAndPoseNV21MultiTarget(JNIEnv* env, jobject, jlong ptr,
                                                                              jbyteArray nv21, jint width, jint height) {
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "nativeDetectAndPoseNV21MultiTarget begin!");  
    
    auto* api = reinterpret_cast<PoseDetectAPI*>(ptr);

    __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] ptr=%p, width=%d, height=%d", api, width, height);
    
    // 参数有效性检查
    if (!api || !nv21 || width <= 0 || height <= 0) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] 参数无效: api=%p, nv21=%p, width=%d, height=%d", 
                           api, nv21, width, height);
        return nullptr;
    }
    // __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "multi_target_det_thresh: %f", multi_target_det_thresh);
    // __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "multi_target_keypoint_score_thresh: %f", multi_target_keypoint_score_thresh);
    // __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "multi_target_top_n: %d", multi_target_top_n);
    // __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "multi_target_selected_target: %d", multi_target_selected_target);
    // __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "multi_target_use_area_sort: %d", multi_target_use_area_sort);
    // __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "multi_target_fixed_point_x: %f", multi_target_fixed_point_x);
    // __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "multi_target_fixed_point_y: %f", multi_target_fixed_point_y);
    // 1. 获取 NV21 数据指针并检查尺寸要求
    jsize nv21_length = env->GetArrayLength(nv21);
    jsize expected_length = width * height * 3 / 2; // NV21格式: Y + UV
    
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] nv21数组长度检查: length=%d, expected=%d, width=%d, height=%d, 宽高比=%.2f", 
        nv21_length, expected_length, width, height, (float)width/(float)height);
    
    // 自动调整为偶数尺寸（NV21格式要求）
    int adjusted_width = width;
    int adjusted_height = height;
    
    if (width % 2 != 0) {
        adjusted_width = width - 1;  // 向下调整为偶数
        __android_log_print(ANDROID_LOG_WARN, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] 宽度调整: %d -> %d", width, adjusted_width);
    }
    if (height % 2 != 0) {
        adjusted_height = height - 1;  // 向下调整为偶数
        __android_log_print(ANDROID_LOG_WARN, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] 高度调整: %d -> %d", height, adjusted_height);
    }
    
    // 更新期望长度
    jsize adjusted_expected_length = adjusted_width * adjusted_height * 3 / 2;
    
    if (nv21_length < adjusted_expected_length) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] NV21数组长度不足: 实际=%d, 期望=%d (调整后)", nv21_length, adjusted_expected_length);
        return nullptr;
    }
    
    jbyte* nv21_ptr = env->GetByteArrayElements(nv21, nullptr);
    if (nv21_ptr == nullptr) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] 无法获取NV21数组元素");
        return nullptr;
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] nv21_ptr=%p, nv21 length=%d", nv21_ptr, nv21_length);

    // 使用调整后的尺寸
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] 使用调整后尺寸: %dx%d", adjusted_width, adjusted_height);

    // 对于宽大于高的情况，使用更安全的Mat构造方式
    cv::Mat nv21_mat;
    if (adjusted_width > adjusted_height) {
        __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] 宽>高模式，使用安全构造");
        // 先复制数据到连续内存，确保step正确
        int nv21_rows = adjusted_height + adjusted_height / 2;
        size_t total_bytes = adjusted_width * nv21_rows;
        nv21_mat = cv::Mat(nv21_rows, adjusted_width, CV_8UC1);
        
        // 按行复制，处理尺寸调整
        for (int row = 0; row < nv21_rows; row++) {
            memcpy(nv21_mat.ptr(row), (unsigned char*)nv21_ptr + row * width, adjusted_width);
        }
    } else {
        __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] 高>=宽模式，使用直接构造");
        // 如果尺寸有调整，需要使用复制方式
        if (adjusted_width != width || adjusted_height != height) {
            int nv21_rows = adjusted_height + adjusted_height / 2;
            nv21_mat = cv::Mat(nv21_rows, adjusted_width, CV_8UC1);
            for (int row = 0; row < nv21_rows; row++) {
                memcpy(nv21_mat.ptr(row), (unsigned char*)nv21_ptr + row * width, adjusted_width);
            }
        } else {
            // 完全按照手部检测的方式：直接用指针构造Mat
            nv21_mat = cv::Mat(adjusted_height + adjusted_height / 2, adjusted_width, CV_8UC1, (unsigned char*)nv21_ptr);
        }
    }
    
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] nv21_mat构造完成: %dx%d, step=%d, continuous=%d", 
        nv21_mat.cols, nv21_mat.rows, (int)nv21_mat.step, (int)nv21_mat.isContinuous());
    
    // 检查Mat的有效性
    if (nv21_mat.empty() || nv21_mat.data == nullptr) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] nv21_mat无效!");
        env->ReleaseByteArrayElements(nv21, nv21_ptr, JNI_ABORT);
        return nullptr;
    }

    // 保存一次用于调试
    // if(!write_image)  
    // {
    //     cv::imwrite("/sdcard/nv21_mat.jpg", nv21_mat);
    //     write_image = true;
    //     __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] 保存调试图片完成");
    // }
    
    // 完全按照手部检测的方式进行转换
    cv::Mat bgr;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] 开始cvtColor转换...");
    cv::cvtColor(nv21_mat, bgr, cv::COLOR_YUV2BGR_NV21);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] cvtColor转换完成: %dx%d", bgr.cols, bgr.rows);
    // unsigned char* nv21_data = nv21_mat.data;
    // unsigned char* bgr_data = bgr.data;
    
    // // NV21格式：前width*height字节是Y，后面是交替的VU
    // for (int y = 0; y < height; y++) {
    //     for (int x = 0; x < width; x++) {
    //         int y_idx = y * width + x;
    //         int uv_idx = width * height + (y / 2) * width + (x & ~1);
            
    //         unsigned char Y = nv21_data[y_idx];
    //         unsigned char V = nv21_data[uv_idx];
    //         unsigned char U = nv21_data[uv_idx + 1];
            
    //         // YUV到BGR转换公式
    //         int r = Y + 1.402f * (V - 128);
    //         int g = Y - 0.344f * (U - 128) - 0.714f * (V - 128);
    //         int b = Y + 1.772f * (U - 128);
            
    //         // 限制范围到0-255
    //         r = r < 0 ? 0 : (r > 255 ? 255 : r);
    //         g = g < 0 ? 0 : (g > 255 ? 255 : g);
    //         b = b < 0 ? 0 : (b > 255 ? 255 : b);
            
    //         int bgr_idx = (y * width + x) * 3;
    //         bgr_data[bgr_idx] = b;     // B
    //         bgr_data[bgr_idx + 1] = g; // G
    //         bgr_data[bgr_idx + 2] = r; // R
    //     }
    // }
    
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] 手动转换完成: %dx%d", bgr.cols, bgr.rows);

    // 根据旋转参数进行旋转
    cv::Mat bgr_rotated;
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] 旋转参数: %d", multi_target_rotation);
    switch (multi_target_rotation) {
        case 0: // 0° - 不旋转
            bgr_rotated = bgr.clone();
            break;
        case 1: // 90° - 顺时针旋转90°
            cv::rotate(bgr, bgr_rotated, cv::ROTATE_90_CLOCKWISE);
            break;
        case 2: // 180° - 顺时针旋转180°
            cv::rotate(bgr, bgr_rotated, cv::ROTATE_180);
            break;
        case 3: // 270° - 顺时针旋转270° (逆时针90°)
            cv::rotate(bgr, bgr_rotated, cv::ROTATE_90_COUNTERCLOCKWISE);
            break;
        default:
            // 默认90°旋转
            cv::rotate(bgr, bgr_rotated, cv::ROTATE_90_CLOCKWISE);
            break;
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] 旋转后图像尺寸: %d x %d", bgr_rotated.cols, bgr_rotated.rows);
    //cv::imwrite("/sdcard/bgr_rotated.jpg", bgr_rotated);
    //cv::imshow("bgr_rotated",bgr_rotated);
    //cv::waitKey(0);
    // if(!write_image)  
    // {
        
    //     write_image = true;
    // }
    
    __android_log_print(ANDROID_LOG_INFO, "PoseDetectJNI", "[nativeDetectAndPoseNV21MultiTarget] 图像旋转: %d (0=0°, 1=90°, 2=180°, 3=270°)", multi_target_rotation);
    

    //bgr_rotated = cv::imread("/data/data/com.lp.smsrecord/person3.jpg");
    // 1. 智能图像裁剪
    int crop_x = 0, crop_y = 0;
    int crop_width = 0, crop_height = 0;
    int original_width = bgr_rotated.cols;
    int original_height = bgr_rotated.rows;
    bool did_crop = false;
    bool is_auto_crop_16_9 = false; // 标记是否进行了16:9自动裁剪
    cv::Mat crop_image = bgr_rotated.clone(); // 默认全图

    // 检查是否为精确的16:9宽高比，如果是则根据设置进行处理
    bool is_exact_16_9 = (original_width * 9 == original_height * 16);
    
    if (is_exact_16_9) { // 精确的16:9比例判断
        if (use_crop_for_16_9) {
            // 裁剪为9:9（正方形）
            int square_size = std::min(original_width, original_height);
            crop_width = square_size;
            crop_height = square_size;
            crop_x = (original_width - crop_width) / 2;
            crop_y = (original_height - crop_height) / 2;
            cv::Rect crop_rect(crop_x, crop_y, crop_width, crop_height);
            crop_image = bgr_rotated(crop_rect).clone();
            did_crop = true;
            is_auto_crop_16_9 = true;
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "检测到精确16:9图像，裁剪为9:9: %dx%d -> %dx%d, 偏移(%d,%d)", 
                               original_width, original_height, crop_width, crop_height, crop_x, crop_y);
        } else {
            // 补padding为9:9（正方形）
            int square_size = std::max(original_width, original_height);
            crop_width = square_size;
            crop_height = square_size;
            int padding_x = (square_size - original_width) / 2;
            int padding_y = (square_size - original_height) / 2;
            
            // 创建正方形画布并居中放置原图
            crop_image = cv::Mat::zeros(square_size, square_size, bgr_rotated.type());
            cv::Rect roi(padding_x, padding_y, original_width, original_height);
            bgr_rotated.copyTo(crop_image(roi));
            
            // padding模式下，crop_x和crop_y表示需要减去的偏移（负值）
            crop_x = -padding_x;  // 负值表示需要减去
            crop_y = -padding_y;
            did_crop = true; // 需要坐标转换
            is_auto_crop_16_9 = true;
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "检测到精确16:9图像，补padding为9:9: %dx%d -> %dx%d, padding偏移(%d,%d)", 
                               original_width, original_height, crop_width, crop_height, padding_x, padding_y);
        }
    } else if (image_crop_width_ratio < 1.0f || image_crop_height_ratio < 1.0f) {
        // 手动设置的裁剪比例
        crop_width = static_cast<int>(original_width * image_crop_width_ratio);
        crop_height = static_cast<int>(original_height * image_crop_height_ratio);
        crop_x = (original_width - crop_width) / 2;
        crop_y = (original_height - crop_height) / 2;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "手动裁剪: 原始尺寸 %dx%d -> 裁剪后 %dx%d, 偏移(%d,%d)", 
                           original_width, original_height, crop_width, crop_height, crop_x, crop_y);
        cv::Rect crop_rect(crop_x, crop_y, crop_width, crop_height);
        crop_image = bgr_rotated(crop_rect).clone();
        did_crop = true;
    }
    //cv::imwrite("/data/data/com.lp.smsrecord/crop_image.jpg", crop_image);

    // 2. 智能检测（带备用检测机制）
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "开始检测，图像尺寸: %dx%d, 检测阈值: %f", crop_image.cols, crop_image.rows, multi_target_det_thresh);
    
    // 检查图像是否为空或尺寸过小
    if (crop_image.empty()) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "错误：裁剪后的图像为空！");
        return nullptr;
    }
    
    if (crop_image.cols < 64 || crop_image.rows < 64) {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "警告：裁剪后的图像尺寸过小: %dx%d", crop_image.cols, crop_image.rows);
    }
    
    std::vector<Object> objects;
    bool used_fallback = false; // 标记是否使用了备用检测
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "开始检测2，图像尺寸: %dx%d, 检测阈值: %f", crop_image.cols, crop_image.rows, multi_target_det_thresh);
    try {
        // 第一次检测：使用裁剪后的图像
        api->detect(crop_image, objects, multi_target_det_thresh);
        // for(auto obj:objects)
        // {
        //     cv::rectangle(crop_image, obj.rect, cv::Scalar(0, 0, 255), 2);
        //     __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "obj.rect.x: %f", obj.rect.x);
        //     __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "obj.rect.y: %f", obj.rect.y);
        //     __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "obj.rect.width: %f", obj.rect.width);
        //     __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "obj.rect.height: %f", obj.rect.height);
        //     __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "obj.label: %d", obj.label);
        //     __android_log_print(ANDROID_LOG_DEBUG, "PoseDetectAPI", "obj.prob: %f", obj.prob);
        // }
        
        // cv::imwrite("/data/data/com.lp.smsrecord/bbgr.jpg", crop_image);

        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "首次检测完成，检测到 %zu 个目标", objects.size());
        
        // 如果是16:9自动裁剪（非padding）且未检测到目标，则使用原图进行备用检测
        if (is_auto_crop_16_9 && use_crop_for_16_9 && objects.empty()) {
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "16:9裁剪图像未检测到目标，使用原图进行备用检测");
            
            // 重置裁剪参数
            crop_x = crop_y = 0;
            crop_width = original_width;
            crop_height = original_height;
            crop_image = bgr_rotated.clone();
            did_crop = false;
            used_fallback = true;
            
            // 使用原图进行检测
            api->detect(crop_image, objects, multi_target_det_thresh);
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "备用检测完成，检测到 %zu 个目标", objects.size());
        }
        
        // 输出最终检测到的目标信息
        if (used_fallback) {
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "最终使用备用检测结果，目标数量: %zu", objects.size());
        }
        
        for (size_t i = 0; i < objects.size(); ++i) {
            const auto& obj = objects[i];
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "检测目标 %zu: 位置(%.1f,%.1f) 尺寸(%.1fx%.1f) 置信度=%.4f", 
                               i, obj.rect.x, obj.rect.y, obj.rect.width, obj.rect.height, obj.prob);
                               
            // 检查数值异常
            if (obj.rect.width > 10000 || obj.rect.height > 10000 || obj.rect.width <= 0 || obj.rect.height <= 0) {
                                 __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "❌ 检测目标 %zu 尺寸异常！宽度=%.1f 高度=%.1f", 
                                    i, obj.rect.width, obj.rect.height);
            }
            if (obj.rect.x < -1000 || obj.rect.y < -1000 || obj.rect.x > 10000 || obj.rect.y > 10000) {
                                 __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "❌ 检测目标 %zu 位置异常！x=%.1f y=%.1f", 
                                    i, obj.rect.x, obj.rect.y);
            }
        }
    } catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "检测过程中发生异常: %s", e.what());
        return nullptr;
    }
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "检测完成，图像尺寸: %dx%d, 检测阈值: %f", crop_image.cols, crop_image.rows, multi_target_det_thresh);
    
    // 3. 运动检测和智能补偿机制
    static std::vector<Object> last_objects_multi;
    static int lost_count_multi = 0;
    static int last_object_count_multi = 0;
    
    // 计算当前帧目标中心点（裁剪坐标）
    std::vector<cv::Point2f> current_centers;
    for (const auto& obj : objects) {
        cv::Point2f center(obj.rect.x + obj.rect.width / 2.0f, 
                          obj.rect.y + obj.rect.height / 2.0f);
        current_centers.push_back(center);
    }
    
    // 边缘检测
    int edge_targets = 0;
    for (size_t i = 0; i < objects.size(); ++i) {
        const cv::Rect& rect = objects[i].rect;
        
        // 计算框边缘到图像边缘的距离
        float left_distance = (float)rect.x / crop_image.cols;                    // 左边缘到左边界
        float right_distance = (float)(crop_image.cols - rect.x - rect.width) / crop_image.cols;  // 右边缘到右边界
        float top_distance = (float)rect.y / crop_image.rows;                     // 上边缘到上边界
        float bottom_distance = (float)(crop_image.rows - rect.y - rect.height) / crop_image.rows; // 下边缘到下边界
        
        // 只检查左右边缘，不包括上下边缘
        bool near_left = left_distance < edge_threshold;
        bool near_right = right_distance < edge_threshold;
        
        bool near_edge = near_left || near_right;
        
        if (near_edge) {
            edge_targets++;
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "目标 %zu 接近左右边缘 (左:%.2f 右:%.2f)", 
                               i, left_distance, right_distance);
        }
    }
    
    // 记录接近边缘的目标数量
    edge_target_count = edge_targets;
    
    // 智能补偿决策
    bool should_compensate = true;
    if (!is_first_frame_multi && objects.size() != last_object_count_multi && lost_count_multi < max_lost_frames) {
        // 计算消失的目标数量
        int disappeared_count = last_object_count_multi - objects.size();
        
        // 优化逻辑：当消失的目标数量 ≤ 边缘目标数量时，停止补偿
        if (objects.size() < last_object_count_multi && last_edge_target_count > 0 && 
            disappeared_count <= last_edge_target_count) {
            // 消失的目标数量不超过边缘目标数量，说明消失的很可能是边缘目标
            should_compensate = false;
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "目标个数减少(%zu < %d)，消失数量(%d) <= 边缘目标数量(%d)，跳过补偿", 
                               objects.size(), last_object_count_multi, disappeared_count, last_edge_target_count);
        } else {
            // 正常补偿
            should_compensate = true;
            objects = last_objects_multi;
            lost_count_multi++;
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "检测补偿(MultiTarget): 使用上一帧结果, 丢失计数: %d/%d", lost_count_multi, max_lost_frames);
        }
    } else {
        // 用新结果
        last_objects_multi = objects;
        last_centers_multi = current_centers;  // 保存当前帧目标中心点
        last_object_count_multi = objects.size();
        last_edge_target_count = edge_target_count;  // 更新上一帧边缘目标数量
        lost_count_multi = 0;
        if (is_first_frame_multi) {
            is_first_frame_multi = false;
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "第一帧检测完成，后续将启用补偿机制");
        }
    }
    
    // 关键修复：如果should_compensate为false，则不使用补偿结果
    if (!should_compensate) {
        // 边缘目标消失，不使用补偿，直接使用当前检测结果
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "边缘目标消失，不使用补偿，直接显示当前检测结果");
        // 重置补偿状态
        lost_count_multi = 0;
        // 更新last_objects_multi为当前结果，避免后续帧继续补偿
        last_objects_multi = objects;
        last_centers_multi = current_centers;  // 更新中心点
        last_object_count_multi = objects.size();
        last_edge_target_count = edge_target_count;  // 更新边缘目标数量
    }
    
    // 4. 面积过滤和排序（支持两种排序方法）
    int new_width = crop_image.cols;
    int new_height = crop_image.rows;
    float cx = multi_target_fixed_point_x;
    float cy = multi_target_fixed_point_y;
    std::vector<std::pair<int, float>> valid_objects; // <索引, 评分/面积>
    
    // 检查图像面积是否为0
    float image_area = new_width * new_height;
    if (image_area <= 0) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "图像面积无效: width=%d, height=%d", new_width, new_height);
        return nullptr;
    }
    
    for (size_t i = 0; i < objects.size(); ++i) {
        float object_area = objects[i].rect.width * objects[i].rect.height;
        float area_ratio = object_area / image_area;
        
        if (area_ratio > max_person_area_ratio) continue;
        
        if (multi_target_use_area_sort) {
            // 面积排序：按面积降序
            valid_objects.push_back({static_cast<int>(i), object_area});
        } else {
            // 综合评分排序：距离中心近且面积大的优先
            float obj_cx = objects[i].rect.x + objects[i].rect.width / 2.0f;
            float obj_cy = objects[i].rect.y + objects[i].rect.height / 2.0f;
            float dist2center = (obj_cx - cx) * (obj_cx - cx) + (obj_cy - cy) * (obj_cy - cy);
            float score = dist2center - object_area * 0.01f;
            valid_objects.push_back({static_cast<int>(i), score});
        }
    }
    
    // 根据排序方法选择排序规则
    if (multi_target_use_area_sort) {
        // 按面积降序排序（面积大的优先）
        std::sort(valid_objects.begin(), valid_objects.end(), 
                  [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
                      return a.second > b.second;
                  });
    } else {
        // 按综合评分升序排序（评分越低越好）
        std::sort(valid_objects.begin(), valid_objects.end(), 
                  [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
                      return a.second < b.second;
                  });
    }
    
    // 选择目标数量：如果topN为-1，则选择所有有效目标
    int selected_count;
    if (multi_target_top_n == -1) {
        selected_count = static_cast<int>(valid_objects.size());
    } else {
        selected_count = std::min(multi_target_top_n, static_cast<int>(valid_objects.size()));
    }
    
    std::vector<int> selected_indices;
    for (int i = 0; i < selected_count && i < static_cast<int>(valid_objects.size()); ++i) {
        selected_indices.push_back(valid_objects[i].first);
    }
    
    // 检查selectedTarget是否超出范围
    if (multi_target_selected_target >= 0 && multi_target_selected_target >= selected_count) {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "警告: selectedTarget (%d) 超出目标数量范围 (0-%d)，将不进行姿态检测", multi_target_selected_target, selected_count-1);
    }
    
    // 5. 对选中的目标进行姿态估计（根据selectedTarget参数决定）
    std::vector<std::vector<keypoint>> all_points;
    std::vector<Object> selected_objects;
    std::vector<bool> pose_detected; // 标记哪些目标进行了姿态检测
    
    for (size_t i = 0; i < selected_indices.size(); ++i) {
        int idx = selected_indices[i];
        
        // 检查索引是否有效
        if (idx < 0 || idx >= static_cast<int>(objects.size())) {
            __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "无效的目标索引: %d, 总目标数: %zu", idx, objects.size());
            continue;
        }
        
        const Object& obj = objects[idx];
        
        // 验证目标对象的数据完整性
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "选中目标 %zu (原索引 %d): 位置(%.1f,%.1f) 尺寸(%.1fx%.1f) 置信度=%.4f", 
                           i, idx, obj.rect.x, obj.rect.y, obj.rect.width, obj.rect.height, obj.prob);
        
        if (obj.rect.width > 100000 || obj.rect.height > 100000 || obj.rect.width <= 0 || obj.rect.height <= 0) {
            __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "❌ 选中目标 %zu 数据损坏！跳过此目标", i);
            continue; // 跳过损坏的目标
        }
        
        selected_objects.push_back(obj);
        
        // 判断是否需要对当前目标进行姿态检测
        bool should_detect_pose = (multi_target_selected_target == -1) || (static_cast<int>(i) == multi_target_selected_target);
        
        std::vector<keypoint> points;
        if (should_detect_pose) {
            try {
                __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "对目标 %zu (索引 %d) 进行姿态检测", i + 1, idx);
                api->detect_pose(crop_image, obj, points);
                __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "姿态检测完成");
                __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "points.size(): %zu", points.size());
                for (auto& point : points) {
                    if (point.score < multi_target_keypoint_score_thresh) {
                        point.x = -1;
                        point.y = -1;
                    }
                }
                __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "对目标 %zu (索引 %d) 进行姿态检测", i + 1, idx);
            } catch (const std::exception& e) {
                __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "姿态检测失败: %s", e.what());
                points.clear(); // 确保points为空
            }
        } else {
            if (multi_target_selected_target >= 0 && multi_target_selected_target >= selected_count) {
                __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "跳过目标 %zu (索引 %d) 的姿态检测 (selectedTarget超出范围)", i + 1, idx);
            } else {
                __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "跳过目标 %zu (索引 %d) 的姿态检测", i + 1, idx);
            }

        }
        all_points.push_back(points);
        pose_detected.push_back(should_detect_pose);
    }
    
    // 检查是否有有效的目标
    if (selected_objects.empty()) {
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "没有有效的目标被处理");
        return nullptr;
    }
    
    // 6. 构造Java返回对象
    jclass poseResultCls = env->FindClass("com/example/posedetect/PoseResult");
    if (poseResultCls == nullptr) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "无法找到PoseResult类");
        return nullptr;
    }
    
    jmethodID ctor = env->GetMethodID(poseResultCls, "<init>", "(FFFFF[IFFFFFFFF)V");
    if (ctor == nullptr) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "无法找到PoseResult构造函数");
        return nullptr;
    }
    
    // 创建返回数组
    jobjectArray jArr = env->NewObjectArray(selected_objects.size(), poseResultCls, nullptr);
    if (jArr == nullptr) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "无法创建返回数组");
        return nullptr;
    }
    
    for (size_t target_idx = 0; target_idx < selected_objects.size(); ++target_idx) {
        const Object& obj = selected_objects[target_idx];
        const std::vector<keypoint>& points = all_points[target_idx];
        bool pose_detected_for_this_target = pose_detected[target_idx];
        
        // 最终验证：检查Object数据是否仍然有效
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "构造返回对象 %zu: 原始位置(%.1f,%.1f) 尺寸(%.1fx%.1f)", 
                           target_idx, obj.rect.x, obj.rect.y, obj.rect.width, obj.rect.height);
        
        if (obj.rect.width > 100000 || obj.rect.height > 100000 || obj.rect.width <= 0 || obj.rect.height <= 0) {
                         __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "❌ 目标 %zu 数据在构造时仍然损坏！宽度=%.1f 高度=%.1f", 
                                target_idx, obj.rect.width, obj.rect.height);
            continue; // 跳过损坏的目标
        }
        
        // 重心直接赋值为NaN
        cv::Point2f trunk_gravity(NAN, NAN), head_gravity(NAN, NAN);
        float angleTrunkX = NAN, angleTrunkY = NAN, angleHeadX = NAN, angleHeadY = NAN;
        
        // 构造关键点数组
        jintArray kpArr = env->NewIntArray(points.size() * 2);
        if (kpArr == nullptr) {
            __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "无法创建关键点数组");
            continue;
        }
        
        std::vector<jint> kpVec;
        for (const auto& kp : points) {
            // 关键点坐标映射：从裁剪后坐标映射到原始坐标
            int mapped_kp_x = static_cast<int>(kp.x) + crop_x;
            int mapped_kp_y = static_cast<int>(kp.y) + crop_y;
            kpVec.push_back(mapped_kp_x);
            kpVec.push_back(mapped_kp_y);
        }
        
        if (!kpVec.empty()) {
            env->SetIntArrayRegion(kpArr, 0, kpVec.size(), kpVec.data());
        }
        
        // 坐标映射：从裁剪后坐标映射到原始坐标
        int mapped_x = obj.rect.x + crop_x;
        int mapped_y = obj.rect.y + crop_y;
        
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "目标 %zu 坐标映射: 裁剪后(%.1f,%.1f) -> 原始(%d,%d), 偏移(%d,%d) %s", 
                           target_idx, obj.rect.x, obj.rect.y, mapped_x, mapped_y, crop_x, crop_y,
                           used_fallback ? "[备用检测]" : (did_crop ? "[裁剪检测]" : "[原图检测]"));
        
        // 输出关键点映射信息
        if (!points.empty()) {
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "目标 %zu 关键点数量: %zu", target_idx, points.size());
        }
        
        // 打印所有返回值
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "========== 目标 %zu 返回值详情 ==========", target_idx);
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "检测框: x=%d, y=%d, width=%.1f, height=%.1f", mapped_x, mapped_y, obj.rect.width, obj.rect.height);
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "置信度: prob=%.4f", obj.prob);
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "关键点数量: %zu", points.size());
        
        // 打印关键点坐标（映射后）
        for (size_t kp_idx = 0; kp_idx < points.size(); ++kp_idx) {
            int mapped_kp_x = static_cast<int>(points[kp_idx].x) + crop_x;
            int mapped_kp_y = static_cast<int>(points[kp_idx].y) + crop_y;
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "关键点[%zu]: 原始(%.1f,%.1f) -> 映射(%d,%d), score=%.3f", 
                               kp_idx, points[kp_idx].x, points[kp_idx].y, mapped_kp_x, mapped_kp_y, points[kp_idx].score);
        }
        
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "躯干角度: X=%.2f°, Y=%.2f°", angleTrunkX, angleTrunkY);
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "头部角度: X=%.2f°, Y=%.2f°", angleHeadX, angleHeadY);
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "躯干重心: (%.2f, %.2f)", trunk_gravity.x, trunk_gravity.y);
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "头部重心: (%.2f, %.2f)", head_gravity.x, head_gravity.y);
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "是否进行姿态检测: %s", pose_detected_for_this_target ? "是" : "否");
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "坐标映射偏移: crop_x=%d, crop_y=%d", crop_x, crop_y);
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "======================================");
        
        // 构造PoseResult对象
        jobject poseObj = env->NewObject(poseResultCls, ctor,
            static_cast<float>(mapped_x), static_cast<float>(mapped_y), obj.rect.width, obj.rect.height, obj.prob, kpArr,
            angleTrunkX, angleTrunkY, angleHeadX, angleHeadY,
            trunk_gravity.x, trunk_gravity.y, head_gravity.x, head_gravity.y);
        
        if (poseObj == nullptr) {
            __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "无法创建PoseResult对象");
            env->DeleteLocalRef(kpArr);
            continue;
        }
        
        env->SetObjectArrayElement(jArr, target_idx, poseObj);
        env->DeleteLocalRef(kpArr);
        env->DeleteLocalRef(poseObj);
    }
    
    // 打印最终返回的整体信息
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "========== 最终返回结果汇总 ==========");
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "总返回目标数量: %zu", selected_objects.size());
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "图像处理方式: %s", 
                       used_fallback ? "16:9裁剪+备用检测" : 
                       (did_crop ? (is_auto_crop_16_9 ? (use_crop_for_16_9 ? "16:9自动裁剪" : "16:9自动补padding") : "手动裁剪") : "原图检测"));
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "原始图像尺寸: %dx%d", original_width, original_height);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "处理后图像尺寸: %dx%d", crop_image.cols, crop_image.rows);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "坐标偏移: crop_x=%d, crop_y=%d", crop_x, crop_y);
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "排序方法: %s", multi_target_use_area_sort ? "按面积排序" : "按综合评分排序");
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "选择目标数: %s", multi_target_top_n == -1 ? "全部" : std::to_string(multi_target_top_n).c_str());
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "姿态检测目标: %s", 
                       multi_target_selected_target == -1 ? "全部" : ("第" + std::to_string(multi_target_selected_target) + "个").c_str());
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "=====================================");
    __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "nativeDetectAndPoseNV21MultiTarget completed, 返回 %zu 个目标", selected_objects.size());
    env->ReleaseByteArrayElements(nv21, nv21_ptr, 0);
    return jArr;
}

}
