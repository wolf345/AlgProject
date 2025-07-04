#include <jni.h>
#include <vector>
#include <android/bitmap.h>
#include "hand_detector_api.h"
#include <android/log.h>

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
        __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "nativeInit param=%s, bin=%s", param, bin);
        bool ret = detector->Init(param, bin);
        __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "nativeInit result=%d", ret);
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
    Java_com_example_handdetect_HandDetectorAPI_nativeDetect(JNIEnv* env, jobject, jlong ptr, jintArray pixelArray, jint width, jint height, jfloat thresh)
    {
        auto* detector = reinterpret_cast<HandDetectorAPI*>(ptr);

        __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "nativeDetect called: ptr=%p, width=%d, height=%d, thresh=%f", detector, width, height, thresh);

        // 拿到像素数据
        jint* pixels = env->GetIntArrayElements(pixelArray, 0);
        __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "pixels ptr=%p", pixels);

        // 构造 OpenCV Mat
        cv::Mat img4(height, width, CV_8UC4, pixels);
        __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "img4: rows=%d, cols=%d, channels=%d, type=%d", img4.rows, img4.cols, img4.channels(), img4.type());
        cv::Mat img3;
        cv::cvtColor(img4, img3, cv::COLOR_BGRA2BGR); // 转成3通道BGR
        __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "img3: rows=%d, cols=%d, channels=%d, type=%d", img3.rows, img3.cols, img3.channels(), img3.type());

        cv::Mat src = img3.clone();
        //cv::imwrite("/data/user/0/com.lp.smsrecord/files/src.jpg", img3);
        //cv::Mat src = cv::imread("/data/data/com.lp.smsrecord/files/IMG_00008934.jpg");
        // cv::Mat resized;
        // cv::resize(src, resized, cv::Size(352, 352));
        if (src.empty()) {
            __android_log_print(ANDROID_LOG_ERROR, "HandJNI", "imread failed: /data/data/com.lp.smsrecord/files/IMG_00008934.jpg");
            jclass boxCls = env->FindClass("com/example/handdetect/TargetBox");
            jobjectArray jArr = env->NewObjectArray(0, boxCls, nullptr);
            return jArr;
        } else {
            __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "imread success: src.rows=%d, src.cols=%d, channels=%d", src.rows, src.cols, src.channels());
        }
        std::vector<TargetBox> results;
        __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "[JNI] Detect 调用前: src.rows=%d, src.cols=%d, thresh=%f", src.rows, src.cols, thresh);
        detector->Detect(src, results, thresh);
        __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "[JNI] Detect 调用后: results.size=%zu", results.size());
        for (size_t i = 0; i < results.size(); ++i) {
            const TargetBox& box = results[i];
            __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "[JNI] results[%zu]: x1=%f, y1=%f, x2=%f, y2=%f, score=%f, cate=%d", i, box.x1, box.y1, box.x2, box.y2, box.score, box.cate);
        }

        // 检测后画框并保存
        // cv::Mat visImg = src.clone();
        // for (size_t i = 0; i < results.size(); ++i) {
        //     const TargetBox& box = results[i];
        //     cv::rectangle(visImg,
        //                   cv::Point(int(box.x1+0.5f), int(box.y1+0.5f)),
        //                   cv::Point(int(box.x2+0.5f), int(box.y2+0.5f)),
        //                   cv::Scalar(0,255,0), 2);
        //     char label[64];
        //     snprintf(label, sizeof(label), "score:%.2f", box.score);
        //     cv::putText(visImg, label, cv::Point(int(box.x1), int(box.y1)-5),
        //                 cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,255,0), 1);
        // }
        // cv::imwrite("/data/data/com.lp.smsrecord/files/hand_detect_result.jpg", visImg);
        // __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "JNI结果图片已保存: /data/data/com.lp.smsrecord/files/jni_result.jpg");

        env->ReleaseIntArrayElements(pixelArray, pixels, 0);

        __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "打印1");

        // Java端的TargetBox类
        jclass boxCls = env->FindClass("com/example/handdetect/TargetBox");
        if (boxCls == nullptr) {
            __android_log_print(ANDROID_LOG_ERROR, "HandJNI", "找不到TargetBox类");
            return nullptr;
        }
        jmethodID ctor = env->GetMethodID(boxCls, "<init>", "(FFFFFI)V");
        if (ctor == nullptr) {
            __android_log_print(ANDROID_LOG_ERROR, "HandJNI", "找不到TargetBox构造方法");
            return nullptr;
        }
        jobjectArray jArr = env->NewObjectArray(results.size(), boxCls, nullptr);
        __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "打印2");

        for (size_t i = 0; i < results.size(); ++i) {
            __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "打印4");
            __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "Box[%zu]: x1=%f, y1=%f, x2=%f, y2=%f, score=%f", i, results[i].x1, results[i].y1, results[i].x2, results[i].y2, results[i].score);
            __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "打印5");
            jobject boxObj = env->NewObject(boxCls, ctor,
                        (jfloat)results[i].x1,
                        (jfloat)results[i].y1,
                        (jfloat)results[i].x2,
                        (jfloat)results[i].y2,
                        (jfloat)results[i].score,
                        (jint)results[i].cate  
                    );
            __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "打印6");
            env->SetObjectArrayElement(jArr, i, boxObj);
            __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "打印7");
        }
        __android_log_print(ANDROID_LOG_DEBUG, "HandJNI", "nativeDetect finished");
        return jArr;
    }

}