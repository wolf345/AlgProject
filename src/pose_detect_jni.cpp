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
    jmethodID ctor = env->GetMethodID(poseResultCls, "<init>", "(FFFFF[I)V"); // 假设构造参数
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
        jobject poseObj = env->NewObject(poseResultCls, ctor,
                                         obj.rect.x, obj.rect.y, obj.rect.width, obj.rect.height, obj.prob, kpArr);
        env->SetObjectArrayElement(jArr, i, poseObj);
        env->DeleteLocalRef(kpArr);
    }
    return jArr;
}

//nv21 api
JNIEXPORT jobjectArray JNICALL
Java_com_example_posedetect_PoseDetectAPI_nativeDetectAndPoseNV21(JNIEnv* env, jobject, jlong ptr,
                                                                 jbyteArray nv21, jint width, jint height, jfloat detThresh) {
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
    jmethodID ctor = env->GetMethodID(poseResultCls, "<init>", "(FFFFF[I)V");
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
        jobject poseObj = env->NewObject(poseResultCls, ctor,
                                         obj.rect.x, obj.rect.y, obj.rect.width, obj.rect.height, obj.prob, kpArr);
        env->SetObjectArrayElement(jArr, i, poseObj);
        env->DeleteLocalRef(kpArr);
    }

    // 6. 释放
    env->ReleaseByteArrayElements(nv21, nv21_ptr, 0);

    return jArr;
}

}