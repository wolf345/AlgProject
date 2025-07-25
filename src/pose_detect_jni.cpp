#include <jni.h>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include "pose_detect_api.h"
#include <android/log.h>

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

    // 1. 获取 NV21 数据指针
    jbyte* nv21_ptr = env->GetByteArrayElements(nv21, nullptr);

    // 2. 构造 NV21 Mat
    cv::Mat nv21_mat(height + height / 2, width, CV_8UC1, (unsigned char*)nv21_ptr);

    // 3. 转为 BGR
    cv::Mat bgr;
    cv::cvtColor(nv21_mat, bgr, cv::COLOR_YUV2BGR_NV21);

    // 4. 推理
    std::vector<Object> objects;
    std::vector<std::vector<keypoint>> all_points;
    api->detect_and_pose(bgr, objects, all_points, detThresh);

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
    // 3. 选择最中心且最大的目标
    float cx = width / 2.0f;
    float cy = height / 2.0f;
    int best_idx = -1;
    float best_score = 1e9;
    float best_area = 0;
    for (size_t i = 0; i < objects.size(); ++i) {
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
    // 4. 构造Java返回对象
    jclass poseResultCls = env->FindClass("com/example/posedetect/PoseResult");
    if (poseResultCls == nullptr) return nullptr;
    // 注意：构造方法签名要加上两个float
    jmethodID ctor = env->GetMethodID(poseResultCls, "<init>", "(FFFFF[IFFFFFFFF)V");
    if (ctor == nullptr) return nullptr;
    if (best_idx < 0) return nullptr;
    const Object& obj = objects[best_idx];
    jintArray kpArr = env->NewIntArray(all_points[best_idx].size() * 2);
    std::vector<jint> kpVec;
    for (const auto& kp : all_points[best_idx]) {
        kpVec.push_back(static_cast<jint>(kp.x));
        kpVec.push_back(static_cast<jint>(kp.y));
    }
    env->SetIntArrayRegion(kpArr, 0, kpVec.size(), kpVec.data());
    // ====== 角度计算（与JNI一致，含风险排查） ======
    // 置信度阈值由接口参数传入
    // float keypointScoreThresh

    // 头部重心
    std::vector<int> head_indices = {0, 1, 2, 3, 4};
    float sum_x = 0, sum_y = 0, sum_score = 0;
    int valid_head = 0;
    for (int idx : head_indices) {
        if (idx < all_points[best_idx].size() && all_points[best_idx][idx].score > keypointScoreThresh) {
            sum_x += all_points[best_idx][idx].x * all_points[best_idx][idx].score;
            sum_y += all_points[best_idx][idx].y * all_points[best_idx][idx].score;
            sum_score += all_points[best_idx][idx].score;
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
    std::vector<int> trunk_indices = {5, 6, 11, 12};
    sum_x = sum_y = sum_score = 0;
    int valid_trunk = 0;
    for (int idx : trunk_indices) {
        if (idx < all_points[best_idx].size() && all_points[best_idx][idx].score > keypointScoreThresh) {
            sum_x += all_points[best_idx][idx].x * all_points[best_idx][idx].score;
            sum_y += all_points[best_idx][idx].y * all_points[best_idx][idx].score;
            sum_score += all_points[best_idx][idx].score;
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
    bool ankle_valid = (all_points[best_idx].size() > 16 &&
        all_points[best_idx][15].score > keypointScoreThresh &&
        all_points[best_idx][16].score > keypointScoreThresh && std::isfinite(head_gravity.x));
    cv::Point2f ankle_center(0,0);
    if (ankle_valid) {
        ankle_center.x = (all_points[best_idx][15].x + all_points[best_idx][16].x) / 2.0f;
        ankle_center.y = (all_points[best_idx][15].y + all_points[best_idx][16].y) / 2.0f;
    } else {
        ankle_center.x = ankle_center.y = NAN;
    }

    // 角度变量提前赋NAN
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

}