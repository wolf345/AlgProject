#include <jni.h>

#include <android/bitmap.h>
#include <android/log.h>

#include <opencv2/imgproc.hpp>

#include "people_counting.h"

#define ALOG_TAG "PeopleCountingJNI"

namespace {

cv::Mat bitmapToBgr(JNIEnv *env, jobject bitmap)
{
    AndroidBitmapInfo info;
    void *pixels = nullptr;
    if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS)
        return {};
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS)
        return {};

    cv::Mat img((int)info.height, (int)info.width, CV_8UC4, pixels);
    cv::Mat bgr;
    cv::cvtColor(img, bgr, cv::COLOR_RGBA2BGR);
    AndroidBitmap_unlockPixels(env, bitmap);
    return bgr;
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_footfall_sdk_footfallEng_nativeCreate(JNIEnv *env, jobject)
{
    (void)env;
    return reinterpret_cast<jlong>(new PeopleCounting());
}

JNIEXPORT void JNICALL
Java_com_footfall_sdk_footfallEng_nativeDestroy(JNIEnv *env, jobject, jlong ptr)
{
    (void)env;
    delete reinterpret_cast<PeopleCounting *>(ptr);
}

JNIEXPORT jboolean JNICALL
Java_com_footfall_sdk_footfallEng_nativeInit(JNIEnv *env, jobject, jlong ptr, jstring param_path,
                                             jstring bin_path, jint backend)
{
    auto *pc = reinterpret_cast<PeopleCounting *>(ptr);
    if (!pc || !param_path || !bin_path)
        return JNI_FALSE;

    const char *p = env->GetStringUTFChars(param_path, nullptr);
    const char *b = env->GetStringUTFChars(bin_path, nullptr);
    PeopleCountingBackend be =
        (backend == static_cast<jint>(PeopleCountingBackend::YoloFast)) ? PeopleCountingBackend::YoloFast
                                                                        : PeopleCountingBackend::NanoDet;
    bool ok = pc->init(p, b, be);
    env->ReleaseStringUTFChars(param_path, p);
    env->ReleaseStringUTFChars(bin_path, b);
    return ok ? JNI_TRUE : JNI_FALSE;
}

/**
 * 返回 float[]，布局：buf[0]=人数 N，其后每个目标 5 个数：
 * xmin, ymin, xmax, ymax, score（与 PeopleCountingResult 一致）
 */
JNIEXPORT jfloatArray JNICALL
Java_com_footfall_sdk_footfallEng_nativeAnalyzeBitmap(JNIEnv *env, jobject, jlong ptr, jobject bitmap)
{
    auto *pc = reinterpret_cast<PeopleCounting *>(ptr);
    if (!pc || !bitmap)
        return nullptr;

    cv::Mat bgr = bitmapToBgr(env, bitmap);
    if (bgr.empty())
    {
        __android_log_print(ANDROID_LOG_ERROR, ALOG_TAG, "bitmapToBgr failed");
        return nullptr;
    }

    std::vector<PeopleCountingResult> results = pc->analyze(bgr);
    const jsize n = static_cast<jsize>(results.size());
    const jsize out_len = 1 + n * 5;
    jfloatArray jarr = env->NewFloatArray(out_len);
    if (!jarr)
        return nullptr;

    std::vector<float> buf(static_cast<size_t>(out_len));
    buf[0] = static_cast<float>(n);
    for (jsize i = 0; i < n; ++i)
    {
        const PeopleCountingResult &r = results[static_cast<size_t>(i)];
        buf[1 + i * 5 + 0] = static_cast<float>(r.xmin);
        buf[1 + i * 5 + 1] = static_cast<float>(r.ymin);
        buf[1 + i * 5 + 2] = static_cast<float>(r.xmax);
        buf[1 + i * 5 + 3] = static_cast<float>(r.ymax);
        buf[1 + i * 5 + 4] = r.score;
    }

    env->SetFloatArrayRegion(jarr, 0, out_len, buf.data());
    return jarr;
}

/**
 * 连续 BGR（height×width×3），返回 float[] 布局与上相同。
 */
JNIEXPORT jfloatArray JNICALL
Java_com_footfall_sdk_footfallEng_nativeAnalyzeBgr(JNIEnv *env, jobject, jlong ptr, jint width, jint height,
                                                   jbyteArray bgrBuffer)
{
    auto *pc = reinterpret_cast<PeopleCounting *>(ptr);
    if (!pc || !bgrBuffer || width <= 0 || height <= 0)
        return nullptr;

    const jsize need = static_cast<jsize>(width) * static_cast<jsize>(height) * 3;
    if (env->GetArrayLength(bgrBuffer) < need)
    {
        __android_log_print(ANDROID_LOG_ERROR, ALOG_TAG, "bgr buffer too small");
        return nullptr;
    }

    jbyte *bytes = env->GetByteArrayElements(bgrBuffer, nullptr);
    if (!bytes)
        return nullptr;

    cv::Mat bgr(height, width, CV_8UC3, reinterpret_cast<uint8_t *>(bytes));
    std::vector<PeopleCountingResult> results = pc->analyze(bgr);
    env->ReleaseByteArrayElements(bgrBuffer, bytes, JNI_ABORT);

    const jsize n = static_cast<jsize>(results.size());
    const jsize out_len = 1 + n * 5;
    jfloatArray jarr = env->NewFloatArray(out_len);
    if (!jarr)
        return nullptr;

    std::vector<float> buf(static_cast<size_t>(out_len));
    buf[0] = static_cast<float>(n);
    for (jsize i = 0; i < n; ++i)
    {
        const PeopleCountingResult &r = results[static_cast<size_t>(i)];
        buf[1 + i * 5 + 0] = static_cast<float>(r.xmin);
        buf[1 + i * 5 + 1] = static_cast<float>(r.ymin);
        buf[1 + i * 5 + 2] = static_cast<float>(r.xmax);
        buf[1 + i * 5 + 3] = static_cast<float>(r.ymax);
        buf[1 + i * 5 + 4] = r.score;
    }

    env->SetFloatArrayRegion(jarr, 0, out_len, buf.data());
    return jarr;
}

} // extern "C"
