#include <jni.h>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include "pose_detect_api.h"
#include <android/log.h>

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

JNIEXPORT jobjectArray JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeDetectAndPose(JNIEnv* env, jobject, jlong ptr,
                                                             jintArray pixelArray, jint width, jint height, jfloat detThresh) {
    auto* api = reinterpret_cast<PoseDetectAPI*>(ptr);

    // 1. 获取像素数据
    jint* pixels = env->GetIntArrayElements(pixelArray, 0);
    cv::Mat img4(height, width, CV_8UC4, pixels);
    cv::Mat img3;
    cv::cvtColor(img4, img3, cv::COLOR_BGRA2BGR);
    env->ReleaseIntArrayElements(pixelArray, pixels, 0);

    // 2. 推理
    std::vector<Object> objects;
    std::vector<std::vector<keypoint>> all_points;
    api->detect_and_pose(img3, objects, all_points, detThresh);

    // 3. 构造Java返回对象
    // 你需要在Java侧定义PoseResult类，并在此处构造
    jclass poseResultCls = env->FindClass("com/example/posedetect/PoseResult");
    if (poseResultCls == nullptr) return nullptr;
    jmethodID ctor = env->GetMethodID(poseResultCls, "<init>", "(FFFFF[IFFF)V"); // 假设构造参数
    if (ctor == nullptr) return nullptr;

    jobjectArray jArr = env->NewObjectArray(objects.size(), poseResultCls, nullptr);
    for (size_t i = 0; i < objects.size(); ++i) {
        const Object& obj = objects[i];
        // 假设keypoint转int数组
        jintArray kpArr = env->NewIntArray(all_points[i].size() * 2);
        std::vector<jint> kpVec;
        for (const auto& kp : all_points[i]) {
            kpVec.push_back(static_cast<jint>(kp.x));
            kpVec.push_back(static_cast<jint>(kp.y));
        }
        env->SetIntArrayRegion(kpArr, 0, kpVec.size(), kpVec.data());

        // ====== 角度计算 ======
        std::vector<int> head_indices = {0, 1, 2, 3, 4};
        std::vector<int> trunk_indices = {5, 6, 11, 12};
        float angleTrunk = 0, angleAnkleX = 0, angleAnkleY = 0;
        cv::Point2f head_gravity(0,0), trunk_gravity(0,0), ankle_center(0,0);
        // 头部重心
        float sum_x = 0, sum_y = 0, sum_score = 0;
        for (int idx : head_indices) {
            if (idx < all_points[i].size()) {
                sum_x += all_points[i][idx].x * all_points[i][idx].score;
                sum_y += all_points[i][idx].y * all_points[i][idx].score;
                sum_score += all_points[i][idx].score;
            }
        }
        if (sum_score > 0) {
            head_gravity.x = sum_x / sum_score;
            head_gravity.y = sum_y / sum_score;
        }
        // 躯干重心
        sum_x = sum_y = sum_score = 0;
        for (int idx : trunk_indices) {
            if (idx < all_points[i].size()) {
                sum_x += all_points[i][idx].x * all_points[i][idx].score;
                sum_y += all_points[i][idx].y * all_points[i][idx].score;
                sum_score += all_points[i][idx].score;
            }
        }
        if (sum_score > 0) {
            trunk_gravity.x = sum_x / sum_score;
            trunk_gravity.y = sum_y / sum_score;
        }
        // 脚踝中点
        if (all_points[i].size() > 16 && all_points[i][15].score > 0.1 && all_points[i][16].score > 0.1) {
            ankle_center.x = (all_points[i][15].x + all_points[i][16].x) / 2.0f;
            ankle_center.y = (all_points[i][15].y + all_points[i][16].y) / 2.0f;
        }
        // 角度计算
        float dx = trunk_gravity.x - head_gravity.x;
        float dy = trunk_gravity.y - head_gravity.y;
        angleTrunk = -atan2(dx, dy) * 180.0f / CV_PI;
        float dx2 = head_gravity.x - ankle_center.x;
        float dy2 = head_gravity.y - ankle_center.y;
        angleAnkleX = atan2(dy2, dx2) * 180.0f / CV_PI;
        angleAnkleY = -atan2(dx2, dy2) * 180.0f / CV_PI;

        jobject poseObj = env->NewObject(poseResultCls, ctor,
            obj.rect.x, obj.rect.y, obj.rect.width, obj.rect.height, obj.prob, kpArr,
            angleTrunk, angleAnkleX, angleAnkleY);
        env->SetObjectArrayElement(jArr, i, poseObj);
        env->DeleteLocalRef(kpArr);
    }
    return jArr;
}

//nv21 api
JNIEXPORT jobjectArray JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeDetectAndPoseNV21(JNIEnv* env, jobject, jlong ptr,
                                                                 jbyteArray nv21, jint width, jint height, jfloat detThresh, jfloat keypointScoreThresh) {
    auto* api = reinterpret_cast<PoseDetectAPI*>(ptr);

    // 1. 获取 NV21 数据
    jbyte* nv21_ptr = env->GetByteArrayElements(nv21, nullptr);
    cv::Mat nv21_mat(height + height / 2, width, CV_8UC1, (unsigned char*)nv21_ptr);
    cv::Mat img3;
    cv::cvtColor(nv21_mat, img3, cv::COLOR_YUV2BGR_NV21);

    // 顺时针旋转90°
    cv::Mat bgr_rotated;
    cv::rotate(img3, bgr_rotated, cv::ROTATE_90_CLOCKWISE);
    
    // 释放 NV21 数据
    env->ReleaseByteArrayElements(nv21, nv21_ptr, 0);

    // 4. 推理
    std::vector<Object> objects;
    std::vector<std::vector<keypoint>> all_points;
    api->detect_and_pose(bgr_rotated, objects, all_points, detThresh);

    // 5. 构造Java返回对象
    jclass poseResultCls = env->FindClass("com/example/posedetect/PoseResult");
    if (poseResultCls == nullptr) {
        env->ReleaseByteArrayElements(nv21, nv21_ptr, 0);
        return nullptr;
    }
    jmethodID ctor = env->GetMethodID(poseResultCls, "<init>", "(FFFFF[IFFF)V");
    if (ctor == nullptr) {
        env->ReleaseByteArrayElements(nv21, nv21_ptr, 0);
        return nullptr;
    }

    jobjectArray jArr = env->NewObjectArray(objects.size(), poseResultCls, nullptr);
    for (size_t i = 0; i < objects.size(); ++i) {
        const Object& obj = objects[i];
        jintArray kpArr = env->NewIntArray(all_points[i].size() * 2);
        std::vector<jint> kpVec;
        for (const auto& kp : all_points[i]) {
            kpVec.push_back(static_cast<jint>(kp.x));
            kpVec.push_back(static_cast<jint>(kp.y));
        }
        env->SetIntArrayRegion(kpArr, 0, kpVec.size(), kpVec.data());

        // ====== 角度计算 ======
        std::vector<int> head_indices = {0, 1, 2, 3, 4};
        std::vector<int> trunk_indices = {5, 6, 11, 12};
        float angleTrunk = 0, angleAnkleX = 0, angleAnkleY = 0;
        cv::Point2f head_gravity(0,0), trunk_gravity(0,0), ankle_center(0,0);
        // 头部重心
        float sum_x = 0, sum_y = 0, sum_score = 0;
        for (int idx : head_indices) {
            if (idx < all_points[i].size()) {
                sum_x += all_points[i][idx].x * all_points[i][idx].score;
                sum_y += all_points[i][idx].y * all_points[i][idx].score;
                sum_score += all_points[i][idx].score;
            }
        }
        if (sum_score > 0) {
            head_gravity.x = sum_x / sum_score;
            head_gravity.y = sum_y / sum_score;
        }
        // 躯干重心
        sum_x = sum_y = sum_score = 0;
        for (int idx : trunk_indices) {
            if (idx < all_points[i].size()) {
                sum_x += all_points[i][idx].x * all_points[i][idx].score;
                sum_y += all_points[i][idx].y * all_points[i][idx].score;
                sum_score += all_points[i][idx].score;
            }
        }
        if (sum_score > 0) {
            trunk_gravity.x = sum_x / sum_score;
            trunk_gravity.y = sum_y / sum_score;
        }
        // 脚踝中点
        if (all_points[i].size() > 16 && all_points[i][15].score > keypointScoreThresh && all_points[i][16].score > keypointScoreThresh) {
            ankle_center.x = (all_points[i][15].x + all_points[i][16].x) / 2.0f;
            ankle_center.y = (all_points[i][15].y + all_points[i][16].y) / 2.0f;
        }
        // 角度计算
        float dx = trunk_gravity.x - head_gravity.x;
        float dy = trunk_gravity.y - head_gravity.y;
        angleTrunk = atan2(dx, dy) * 180.0f / CV_PI;
        float dx2 = head_gravity.x - ankle_center.x;
        float dy2 = head_gravity.y - ankle_center.y;
        angleAnkleX = atan2(dy2, dx2) * 180.0f / CV_PI;
        angleAnkleY = atan2(dx2, dy2) * 180.0f / CV_PI;

        jobject poseObj = env->NewObject(poseResultCls, ctor,
                                         obj.rect.x, obj.rect.y, obj.rect.width, obj.rect.height, obj.prob, kpArr,
                                         angleTrunk, angleAnkleX, angleAnkleY);
        env->SetObjectArrayElement(jArr, i, poseObj);
        env->DeleteLocalRef(kpArr);
    }

    // 6. 释放
    env->ReleaseByteArrayElements(nv21, nv21_ptr, 0);

    return jArr;
}


// 新增接口：只返回最中心且最大的目标
JNIEXPORT jobjectArray JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeDetectAndPoseNV21MainTarget(JNIEnv* env, jobject, jlong ptr,
                                                                      jintArray pixelArray, jint width, jint height, jfloat detThresh, jfloat keypointScoreThresh) {
    auto* api = reinterpret_cast<PoseDetectAPI*>(ptr);
    
    // 参数有效性检查
    if (!api || !pixelArray || width <= 0 || height <= 0 || detThresh < 0 || keypointScoreThresh < 0) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "参数无效: api=%p, pixelArray=%p, width=%d, height=%d, detThresh=%f, keypointScoreThresh=%f", 
                           api, pixelArray, width, height, detThresh, keypointScoreThresh);
        return nullptr;
    }
    
    // 1. 获取像素数据
    jint* pixels = env->GetIntArrayElements(pixelArray, 0);
    cv::Mat img4(height, width, CV_8UC4, pixels);
    cv::Mat img3;
    cv::cvtColor(img4, img3, cv::COLOR_BGRA2BGR);
    env->ReleaseIntArrayElements(pixelArray, pixels, 0);
    // 2. 检测
    std::vector<Object> objects;
    api->detect(img3, objects, detThresh);
    
    
    // 3. 检测补偿机制
    static std::vector<Object> last_objects_main;
    static int lost_count_main = 0;
    static int last_object_count_main = 0;

    // 检测后补偿 - 基于objects数量变化
    if (objects.size() != last_object_count_main && lost_count_main < max_lost_frames) {
        // 补偿
        objects = last_objects_main;
        lost_count_main++;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "检测补偿(MainTarget): 使用上一帧结果, 丢失计数: %d/%d", lost_count_main, max_lost_frames);
    } else {
        // 用新结果
        last_objects_main = objects;
        last_object_count_main = objects.size();
        lost_count_main = 0;
    }
    
    // 4. 选择最中心且最大的目标
    /*
        1. 误报过滤：如果检测框占图片面积超过80%，则认为是误报
        2. 综合得分计算：
            1. 距离中心点得分：dist2center = (obj_cx - cx) * (obj_cx - cx) + (obj_cy - cy) * (obj_cy - cy)
            2. 面积得分：area = obj.rect.width * obj.rect.height
            3. 综合得分：score = dist2center - area * 0.01f
            4. 选择综合得分最小的目标
     */
    float cx = width / 2.0f;
    float cy = height / 2.0f;
    int best_idx = -1;
    float best_score = 1e9;
    float best_area = 0;
    for (size_t i = 0; i < objects.size(); ++i) {
        // 误报检测：如果检测框占图片面积超过80%，则认为是误报
        float image_area = width * height;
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
    const Object& obj = objects[best_idx];
    std::vector<keypoint> points;
    api->detect_pose(img3, obj, points);
    
    // 检查关键点数组是否有效
    if (points.empty()) {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "关键点数组无效，返回null");
        return nullptr;
    }
    
    // 5. 构造Java返回对象
    jclass poseResultCls = env->FindClass("com/example/posedetect/PoseResult");
    if (poseResultCls == nullptr) return nullptr;
    // 注意：构造方法签名要加上两个float
    jmethodID ctor = env->GetMethodID(poseResultCls, "<init>", "(FFFFF[IFFFFFFFF)V");
    if (ctor == nullptr) return nullptr;
    
    // 角度补偿机制 - 基于角度是否为NaN
    static int trunk_angle_nan_count = 0;
    static int ankle_angle_nan_count = 0;
    static float last_angleTrunkX = NAN, last_angleTrunkY = NAN, last_angleAnkleX = NAN, last_angleAnkleY = NAN;
    // 是否存在上一帧角度，如果不加此判断，则角度补偿机制会一直补偿
    static bool has_last_angles = false;
    
    // 先计算当前帧的角度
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
    bool trunk_valid = (valid_trunk >= 2 && sum_score > 0 && std::isfinite(head_gravity.x));
    if (trunk_valid) {
        trunk_gravity.x = sum_x / sum_score;
        trunk_gravity.y = sum_y / sum_score;
    } else {
        trunk_gravity.x = trunk_gravity.y = NAN;
    }

    // 脚踝中点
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

    // 计算当前帧的角度
    /*
     * 角度计算公式：
     * 躯干角度：atan2(dy_trunk, dx_trunk) * 180.0f / CV_PI;
     * 脚踝角度：atan2(dy2, dx2) * 180.0f / CV_PI;
     * 其中：
     * dx_trunk = trunk_gravity.x - head_gravity.x;
     * dy_trunk = trunk_gravity.y - head_gravity.y;
     * dx2 = ankle_center.x - head_gravity.x;
     * dy2 = ankle_center.y - head_gravity.y;
     * 
     * 角度补偿机制：
     * 如果当前帧的角度为NaN，则使用上一帧的角度
     * 如果当前帧的角度为有效，则重置计数器
     * 如果当前帧的角度为无效，则不进行补偿
     * 
     * angleTrunkX：头部重心-躯干角度X
     * angleTrunkY：头部重心-躯干角度Y
     * angleAnkleX：头部重心-脚踝角度X
     * angleAnkleY：头部重心-脚踝角度Y
    
    */
    float angleTrunkX = NAN, angleTrunkY = NAN, angleAnkleX = NAN, angleAnkleY = NAN;
    
    if (trunk_valid) {
        float dx_trunk = trunk_gravity.x - head_gravity.x;
        float dy_trunk = trunk_gravity.y - head_gravity.y;
        angleTrunkX = atan2(dy_trunk, dx_trunk) * 180.0f / CV_PI;
        angleTrunkY = atan2(dx_trunk, dy_trunk) * 180.0f / CV_PI;
    }
    if (ankle_valid) {
        float dx2 = ankle_center.x - head_gravity.x;
        float dy2 = ankle_center.y - head_gravity.y;
        angleAnkleX = atan2(dy2, dx2) * 180.0f / CV_PI;
        angleAnkleY = atan2(dx2, dy2) * 180.0f / CV_PI;
    }

    // 分别检查躯干角度和脚踝角度是否为NaN
    bool trunk_angle_is_nan = !std::isfinite(angleTrunkX) || !std::isfinite(angleTrunkY);
    bool ankle_angle_is_nan = !std::isfinite(angleAnkleX) || !std::isfinite(angleAnkleY);
    
    // 头部重心-躯干角度补偿
    if (trunk_angle_is_nan && has_last_angles && trunk_angle_nan_count < max_angle_nan_frames) {
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "躯干角度补偿: 检测到NaN角度，使用上一帧躯干角度, NaN计数: %d/%d", trunk_angle_nan_count, max_angle_nan_frames);
        angleTrunkX = last_angleTrunkX;
        angleTrunkY = last_angleTrunkY;
        trunk_angle_nan_count++;
    } else {
        // 保存当前帧的躯干角度用于下次补偿
        last_angleTrunkX = angleTrunkX;
        last_angleTrunkY = angleTrunkY;
        has_last_angles = true; // 确保有上一帧角度
        
        if (!trunk_angle_is_nan) {
            // 躯干角度有效，重置计数器
            trunk_angle_nan_count = 0;
        }
    }
    
    // 头部重心-脚踝角度补偿
    if (ankle_angle_is_nan && has_last_angles && ankle_angle_nan_count < max_angle_nan_frames) {
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "脚踝角度补偿: 检测到NaN角度，使用上一帧脚踝角度, NaN计数: %d/%d", ankle_angle_nan_count, max_angle_nan_frames);
        angleAnkleX = last_angleAnkleX;
        angleAnkleY = last_angleAnkleY;
        ankle_angle_nan_count++;
    } else {
        // 保存当前帧的脚踝角度用于下次补偿
        last_angleAnkleX = angleAnkleX;
        last_angleAnkleY = angleAnkleY;
        
        if (!ankle_angle_is_nan) {
            // 脚踝角度有效，重置计数器
            ankle_angle_nan_count = 0;
        }
    }
    
    jintArray kpArr = env->NewIntArray(points.size() * 2);
    std::vector<jint> kpVec;
    for (const auto& kp : points) {
        kpVec.push_back(static_cast<jint>(kp.x));
        kpVec.push_back(static_cast<jint>(kp.y));
    }
    env->SetIntArrayRegion(kpArr, 0, kpVec.size(), kpVec.data());
    
    // 直接将这些角度返回给Java端，Java端用Float.isNaN判断有效性

    // JNI对象构造
    jobject poseObj = env->NewObject(poseResultCls, ctor,
        obj.rect.x, obj.rect.y, obj.rect.width, obj.rect.height, obj.prob, kpArr,
        angleTrunkX, angleTrunkY, angleAnkleX, angleAnkleY,
        trunk_gravity.x, trunk_gravity.y, ankle_center.x, ankle_center.y);
    env->DeleteLocalRef(kpArr);

    // 创建长度为1的数组
    jobjectArray jArr = env->NewObjectArray(1, poseResultCls, nullptr);
    env->SetObjectArrayElement(jArr, 0, poseObj);

    return jArr;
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

    /*
        1. 检测目标 → 2. 选择主目标 → 3. 姿态估计 → 4. 重心计算 → 
        5. 跳变检测 → 6. 数据替换(如需要) → 7. 角度计算 → 8. 角度补偿 → 
        9. 构造JNI对象 → 10. 返回结果
    */
    
    // 参数有效性检查
    if (!api || !nv21 || width <= 0 || height <= 0 || detThresh < 0 || keypointScoreThresh < 0) {
        __android_log_print(ANDROID_LOG_ERROR, "PoseDetect", "参数无效: api=%p, nv21=%p, width=%d, height=%d, detThresh=%f, keypointScoreThresh=%f", 
                           api, nv21, width, height, detThresh, keypointScoreThresh);
        return nullptr;
    }
    
    // 1. 获取像素数据
    jint* nv21_ptr = env->GetIntArrayElements(nv21, 0);
    cv::Mat nv21_mat(height + height / 2, width, CV_8UC1, (unsigned char*)nv21_ptr);
    cv::Mat img3;
    cv::cvtColor(nv21_mat, img3, cv::COLOR_YUV2BGR_NV21);

    // 顺时针旋转90°
    cv::Mat bgr_rotated;
    cv::rotate(img3, bgr_rotated, cv::ROTATE_90_CLOCKWISE);

    env->ReleaseIntArrayElements(nv21, nv21_ptr, 0);
    
    // 2. 检测
    std::vector<Object> objects;
    api->detect(bgr_rotated, objects, detThresh);
    
    // 3. 检测补偿机制
    static std::vector<Object> last_objects_main_fixed;
    static int lost_count_main_fixed = 0;
    static int last_object_count_main_fixed = 0;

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
    
    // 5. 对主目标做姿态估计
    if (best_idx < 0) return nullptr;
    const Object* obj_ptr = &objects[best_idx];
    std::vector<keypoint> points;
    api->detect_pose(bgr_rotated, *obj_ptr, points);
    
    // 检查关键点数组是否有效
    if (points.empty()) {
        __android_log_print(ANDROID_LOG_WARN, "PoseDetect", "关键点数组无效，返回null");
        return nullptr;
    }
    
    // 6. 构造Java返回对象
    jclass poseResultCls = env->FindClass("com/example/posedetect/PoseResult");
    if (poseResultCls == nullptr) return nullptr;
    // 注意：构造方法签名要加上两个float
    jmethodID ctor = env->GetMethodID(poseResultCls, "<init>", "(FFFFF[IFFFFFFFF)V");
    if (ctor == nullptr) return nullptr;
    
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
    
    // 先计算当前帧的角度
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

    // 重心跳变检测（在角度计算之前）
    static cv::Point2f last_trunk_gravity_fixed(0, 0);
    static cv::Point2f last_head_gravity_fixed(0, 0);
    static bool has_last_gravity_fixed = false;
    static int frame_count_fixed = 0;
    
    frame_count_fixed++;
    bool gravity_jump_detected = false;
    std::string jump_info = "";
    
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
    
    // 重心跳变处理：简化逻辑，obj跳变根据重心跳变更新
    static cv::Point2f last_valid_trunk_gravity_fixed(0, 0), last_valid_head_gravity_fixed(0, 0);
    static std::vector<keypoint> last_valid_points_fixed;
    static Object last_valid_obj_fixed;
    static bool has_last_valid_results_fixed = false;
    static bool use_previous_frame_fixed = false;
    static int consecutive_jump_count_fixed = 0; // 连续跳变计数
    // 使用全局变量 max_consecutive_jumps_fixed，可通过Java接口设置
    
    // 检测到跳变时的处理
    if (gravity_jump_detected) {
        consecutive_jump_count_fixed++;
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "*** 重心跳变检测到！帧号: %d - %s ***", frame_count_fixed, jump_info.c_str());
        __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "连续跳变次数: %d/%d", consecutive_jump_count_fixed, max_consecutive_jumps_fixed);
        
        // 如果连续跳变次数过多，重置计数并接受当前结果
        if (consecutive_jump_count_fixed >= max_consecutive_jumps_fixed) {
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "连续跳变次数过多，接受当前结果");
            consecutive_jump_count_fixed = 0;
            use_previous_frame_fixed = false;
        } else if (has_last_valid_results_fixed) {
            // 使用上一帧结果
            __android_log_print(ANDROID_LOG_INFO, "PoseDetect", "使用上一帧的关键点、object和重心");
            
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
    
    // 保存当前重心用于下次检测
    last_trunk_gravity_fixed = trunk_gravity;
    last_head_gravity_fixed = head_gravity;
    has_last_gravity_fixed = true;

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

    // 分别检查躯干角度和头部角度是否为NaN
    bool trunk_angle_is_nan = !std::isfinite(angleTrunkX) || !std::isfinite(angleTrunkY);
    bool head_angle_is_nan = !std::isfinite(angleHeadX) || !std::isfinite(angleHeadY);
    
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

    return jArr;
}

}