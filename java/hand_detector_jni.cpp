#include <jni.h>
#include <vector>
#include <android/bitmap.h>
#include "hand_detector_api.h"

// 辅助函数：Bitmap转cv::Mat
cv::Mat bitmapToMat(JNIEnv* env, jobject bitmap) {
    AndroidBitmapInfo info;
    void* pixels = nullptr;
    cv::Mat mat;

    if (AndroidBitmap_getInfo(env, bitmap, &info) < 0) return mat;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) < 0) return mat;

    if (info.format == ANDROID_BITMAP_FORMAT_RGBA_8888) {
        mat = cv::Mat(info.height, info.width, CV_8UC4, pixels);
    } else if (info.format == ANDROID_BITMAP_FORMAT_RGB_565) {
        mat = cv::Mat(info.height, info.width, CV_8UC2, pixels);
    }
    mat = mat.clone(); // 拷贝数据
    AndroidBitmap_unlockPixels(env, bitmap);
    return mat;
}

extern "C" {

// 创建实例
JNIEXPORT jlong JNICALL
Java_com_example_handdetect_HandDetectorAPI_nativeCreate(JNIEnv *, jobject) {
    return reinterpret_cast<jlong>(new HandDetectorAPI());
}

// 释放实例
JNIEXPORT void JNICALL
Java_com_example_handdetect_HandDetectorAPI_nativeDestroy(JNIEnv *, jobject, jlong ptr) {
    delete reinterpret_cast<HandDetectorAPI*>(ptr);
}

// 初始化
JNIEXPORT jboolean JNICALL
Java_com_example_handdetect_HandDetectorAPI_nativeInit(JNIEnv *env, jobject, jlong ptr, jstring paramPath, jstring binPath) {
    auto* detector = reinterpret_cast<HandDetectorAPI*>(ptr);
    const char* param = env->GetStringUTFChars(paramPath, nullptr);
    const char* bin = env->GetStringUTFChars(binPath, nullptr);
    bool ret = detector->Init(param, bin);
    env->ReleaseStringUTFChars(paramPath, param);
    env->ReleaseStringUTFChars(binPath, bin);
    return ret;
}

// 设置线程数
JNIEXPORT void JNICALL
Java_com_example_handdetect_HandDetectorAPI_nativeSetNumThreads(JNIEnv *, jobject, jlong ptr, jint num_threads) {
    auto* detector = reinterpret_cast<HandDetectorAPI*>(ptr);
    detector->SetNumThreads(num_threads);
}

// 设置能耗模式,1:小核,2：大核
JNIEXPORT void JNICALL
Java_com_example_handdetect_HandDetectorAPI_nativeSetPowerSave(JNIEnv *, jobject, jlong ptr, jint powersave) {
    auto* detector = reinterpret_cast<HandDetectorAPI*>(ptr);
    detector->SetPowerSave(powersave);
}

// 设置是否使用GPU
JNIEXPORT void JNICALL
Java_com_example_handdetect_HandDetectorAPI_nativeSetUseGPU(JNIEnv *, jobject, jlong ptr, jboolean use_gpu) {
    auto* detector = reinterpret_cast<HandDetectorAPI*>(ptr);
    detector->SetUseGPU(use_gpu);
}

// 检测接口
JNIEXPORT jobjectArray JNICALL
Java_com_example_handdetect_HandDetectorAPI_nativeDetect(JNIEnv* env, jobject, jlong ptr, jobject bitmap, jfloat thresh) {
    auto* detector = reinterpret_cast<HandDetectorAPI*>(ptr);
    cv::Mat img = bitmapToMat(env, bitmap);
    std::vector<TargetBox> results;
    detector->Detect(img, results, thresh);

    // Java端的TargetBox类
    jclass boxCls = env->FindClass("com/example/handdetect/TargetBox");
    jobjectArray jArr = env->NewObjectArray(results.size(), boxCls, nullptr);

    jmethodID ctor = env->GetMethodID(boxCls, "<init>", "(FFFFF)V");
    for (size_t i = 0; i < results.size(); ++i) {
        jobject boxObj = env->NewObject(boxCls, ctor,
            results[i].x1, results[i].y1, results[i].x2, results[i].y2, results[i].score);
        env->SetObjectArrayElement(jArr, i, boxObj);
    }
    return jArr;
}

JNIEXPORT jobjectArray JNICALL
Java_com_example_handdetect_HandDetectorAPI_nativeDetectNV12(JNIEnv* env, jobject, jlong ptr, jbyteArray nv12, jint width, jint height, jfloat thresh) {
    auto* detector = reinterpret_cast<HandDetectorAPI*>(ptr);

    __android_log_print(ANDROID_LOG_INFO, "HandDetectJNI", "[nativeDetectNV12] ptr=%p, width=%d, height=%d, thresh=%f", detector, width, height, thresh);

    // 1. 获取 NV21  数据指针
    jbyte* nv12_ptr = env->GetByteArrayElements(nv12, nullptr);
    __android_log_print(ANDROID_LOG_INFO, "HandDetectJNI", "[nativeDetectNV12] nv12_ptr=%p, nv12 length=%d", nv12_ptr, env->GetArrayLength(nv12));

    // 2. 构造 NV21 Mat
    cv::Mat nv21_mat(height + height / 2, width, CV_8UC1, (unsigned char*)nv12_ptr);
    __android_log_print(ANDROID_LOG_INFO, "HandDetectJNI", "[nativeDetectNV12] nv12_mat size: %d x %d", nv12_mat.cols, nv12_mat.rows);

    // 3. 转为 BGR
    cv::Mat bgr;
    cv::cvtColor(nv21_mat, bgr, cv::COLOR_YUV2BGR_NV21);

    // 顺时针旋转90°
    cv::Mat bgr_rotated;
    cv::rotate(bgr, bgr_rotated, cv::ROTATE_90_CLOCKWISE);
    int count = 0;
    if(count < 1)
    {
        cv::imwrite("/data/user/0/com.leomaster.biubiu/files/test.jpg", bgr);
    }
    __android_log_print(ANDROID_LOG_INFO, "HandDetectJNI", "[nativeDetectNV12] bgr size: %d x %d, channels=%d", bgr.cols, bgr.rows, bgr.channels());

    // 4. 推理
    std::vector<TargetBox> results;
    auto time_start = std::chrono::steady_clock::now();
    detector->Detect(bgr_rotated, results, thresh);
    auto time_end = std::chrono::steady_clock::now();
    double infer_ms = std::chrono::duration<double, std::milli>(time_end - time_start).count();
    __android_log_print(ANDROID_LOG_INFO, "HandDetectJNI", "[nativeDetectNV12] infer time: %.2f ms", infer_ms);
    __android_log_print(ANDROID_LOG_INFO, "HandDetectJNI", "[nativeDetectNV12] detect results size: %zu", results.size());
    // for (size_t i = 0; i < results.size(); ++i) {
    //     __android_log_print(ANDROID_LOG_INFO, "HandDetectJNI", "[nativeDetectNV12] box[%zu]: x1=%.1f y1=%.1f x2=%.1f y2=%.1f score=%.3f", i, results[i].x1, results[i].y1, results[i].x2, results[i].y2, results[i].score);
    // }

    // 5. 构造 Java TargetBox[]
    jclass boxCls = env->FindClass("com/example/handdetect/TargetBox");

    jobjectArray jArr = env->NewObjectArray(results.size(), boxCls, nullptr);
    jmethodID ctor = env->GetMethodID(boxCls, "<init>", "(FFFFF)V");
    for (size_t i = 0; i < results.size(); ++i) {
        jobject boxObj = env->NewObject(boxCls, ctor,
            results[i].x1, results[i].y1, results[i].x2, results[i].y2, results[i].score);
        env->SetObjectArrayElement(jArr, i, boxObj);
    }

    // 6. 释放
    env->ReleaseByteArrayElements(nv12, nv12_ptr, 0);
    __android_log_print(ANDROID_LOG_INFO, "HandDetectJNI", "[nativeDetectNV12] done");

    return jArr;
}

}