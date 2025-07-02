#include <jni.h>
#include <vector>
#include <android/bitmap.h>
#include "hand_detector_api.h"

// 辅助函数：Bitmap转cv::Mat
// cv::Mat bitmapToMat(JNIEnv* env, jobject bitmap) {
//     AndroidBitmapInfo info;
//     void* pixels = nullptr;
//     cv::Mat mat;

//     if (AndroidBitmap_getInfo(env, bitmap, &info) < 0) return mat;
//     if (AndroidBitmap_lockPixels(env, bitmap, &pixels) < 0) return mat;

//     if (info.format == ANDROID_BITMAP_FORMAT_RGBA_8888) {
//         mat = cv::Mat(info.height, info.width, CV_8UC4, pixels);
//     } else if (info.format == ANDROID_BITMAP_FORMAT_RGB_565) {
//         mat = cv::Mat(info.height, info.width, CV_8UC2, pixels);
//     }
//     mat = mat.clone(); // 拷贝数据
//     AndroidBitmap_unlockPixels(env, bitmap);
//     return mat;
// }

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
Java_com_example_handdetect_HandDetectorAPI_nativeDetect(JNIEnv* env, jobject, jlong ptr, jintArray pixelArray, jint width, jint height, jfloat thresh) {
    auto* detector = reinterpret_cast<HandDetectorAPI*>(ptr);

    // 拿到像素数据
    jint* pixels = env->GetIntArrayElements(pixelArray, 0);

    // 构造 OpenCV Mat
    cv::Mat img(height, width, CV_8UC4, pixels);

    std::vector<TargetBox> results;
    detector->Detect(img, results, thresh);

    env->ReleaseIntArrayElements(pixelArray, pixels, 0);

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

}