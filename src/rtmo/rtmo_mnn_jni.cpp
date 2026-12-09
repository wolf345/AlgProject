/**
 * @file rtmo_mnn_jni.cpp
 * @brief Android JNI：com.example.rtmo.RtmoMnnAPI
 *
 * 返回 float[]：
 *   [0] = 人数 N
 *   每人 56 个 float：xmin, ymin, xmax, ymax, score, 17*(x,y,score)
 */

#include <jni.h>

#include <android/log.h>

#include <opencv2/imgproc.hpp>

#include "rtmo_mnn_api.h"

#define ALOG_TAG "RtmoMnnJNI"

namespace {

constexpr int kFloatsPerPerson = 5 + RTMO_NUM_JOINTS * 3;

jfloatArray packResults(JNIEnv *env, const std::vector<RtmoObject> &objects)
{
    const jsize n = static_cast<jsize>(objects.size());
    const jsize out_len = 1 + n * kFloatsPerPerson;
    jfloatArray jarr = env->NewFloatArray(out_len);
    if (!jarr)
        return nullptr;

    std::vector<float> buf(static_cast<size_t>(out_len));
    buf[0] = static_cast<float>(n);
    for (jsize i = 0; i < n; ++i)
    {
        const RtmoObject &o = objects[static_cast<size_t>(i)];
        const jsize base = 1 + i * kFloatsPerPerson;
        buf[base + 0] = o.rect.x;
        buf[base + 1] = o.rect.y;
        buf[base + 2] = o.rect.x + o.rect.width;
        buf[base + 3] = o.rect.y + o.rect.height;
        buf[base + 4] = o.score;
        for (int j = 0; j < RTMO_NUM_JOINTS; ++j)
        {
            buf[base + 5 + j * 3 + 0] = o.keypoints[j].x;
            buf[base + 5 + j * 3 + 1] = o.keypoints[j].y;
            buf[base + 5 + j * 3 + 2] = o.keypoints[j].z;
        }
    }
    env->SetFloatArrayRegion(jarr, 0, out_len, buf.data());
    return jarr;
}

cv::Mat nv21ToBgr(JNIEnv *env, jbyteArray nv21, jint width, jint height)
{
    jbyte *nv21_ptr = env->GetByteArrayElements(nv21, nullptr);
    cv::Mat nv21_mat(height + height / 2, width, CV_8UC1, reinterpret_cast<unsigned char *>(nv21_ptr));
    cv::Mat bgr;
    cv::cvtColor(nv21_mat, bgr, cv::COLOR_YUV2BGR_NV21);
    env->ReleaseByteArrayElements(nv21, nv21_ptr, JNI_ABORT);
    return bgr;
}

cv::Mat rgbaToBgr(JNIEnv *env, jbyteArray rgba, jint width, jint height)
{
    jbyte *ptr = env->GetByteArrayElements(rgba, nullptr);
    cv::Mat rgba_mat(height, width, CV_8UC4, reinterpret_cast<unsigned char *>(ptr));
    cv::Mat bgr;
    cv::cvtColor(rgba_mat, bgr, cv::COLOR_RGBA2BGR);
    env->ReleaseByteArrayElements(rgba, ptr, JNI_ABORT);
    return bgr;
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_example_rtmo_RtmoMnnAPI_nativeCreate(JNIEnv *, jobject)
{
    return reinterpret_cast<jlong>(new RtmoMnnAPI());
}

JNIEXPORT void JNICALL
Java_com_example_rtmo_RtmoMnnAPI_nativeDestroy(JNIEnv *, jobject, jlong ptr)
{
    delete reinterpret_cast<RtmoMnnAPI *>(ptr);
}

JNIEXPORT void JNICALL
Java_com_example_rtmo_RtmoMnnAPI_nativeSetUseGPU(JNIEnv *, jobject, jlong ptr, jboolean use_gpu)
{
    reinterpret_cast<RtmoMnnAPI *>(ptr)->set_use_gpu(use_gpu);
}

JNIEXPORT void JNICALL
Java_com_example_rtmo_RtmoMnnAPI_nativeSetNumThreads(JNIEnv *, jobject, jlong ptr, jint num_threads)
{
    reinterpret_cast<RtmoMnnAPI *>(ptr)->set_num_threads(num_threads);
}

JNIEXPORT jint JNICALL
Java_com_example_rtmo_RtmoMnnAPI_nativeLoad(JNIEnv *env, jobject, jlong ptr, jstring mnn_path,
                                            jstring weights_path)
{
    auto *api = reinterpret_cast<RtmoMnnAPI *>(ptr);
    const char *mnn = env->GetStringUTFChars(mnn_path, nullptr);
    const char *weights = weights_path ? env->GetStringUTFChars(weights_path, nullptr) : nullptr;
    const int ret = api->load(mnn, weights);
    env->ReleaseStringUTFChars(mnn_path, mnn);
    if (weights)
        env->ReleaseStringUTFChars(weights_path, weights);
    if (ret != 0)
        __android_log_print(ANDROID_LOG_ERROR, ALOG_TAG, "load failed: %d", ret);
    return ret;
}

JNIEXPORT jfloatArray JNICALL
Java_com_example_rtmo_RtmoMnnAPI_nativeDetectNV21(JNIEnv *env, jobject, jlong ptr, jbyteArray nv21,
                                                  jint width, jint height, jfloat score_thr,
                                                  jfloat nms_thr)
{
    auto *api = reinterpret_cast<RtmoMnnAPI *>(ptr);
    if (!api || !nv21 || width <= 0 || height <= 0)
        return nullptr;

    cv::Mat bgr = nv21ToBgr(env, nv21, width, height);
    std::vector<RtmoObject> objects;
    if (api->detect(bgr, objects, score_thr, nms_thr) != 0)
        return nullptr;
    return packResults(env, objects);
}

JNIEXPORT jfloatArray JNICALL
Java_com_example_rtmo_RtmoMnnAPI_nativeDetectRGBA(JNIEnv *env, jobject, jlong ptr, jbyteArray rgba,
                                                  jint width, jint height, jfloat score_thr,
                                                  jfloat nms_thr)
{
    auto *api = reinterpret_cast<RtmoMnnAPI *>(ptr);
    if (!api || !rgba || width <= 0 || height <= 0)
        return nullptr;

    cv::Mat bgr = rgbaToBgr(env, rgba, width, height);
    std::vector<RtmoObject> objects;
    if (api->detect(bgr, objects, score_thr, nms_thr) != 0)
        return nullptr;
    return packResults(env, objects);
}

} // extern "C"
