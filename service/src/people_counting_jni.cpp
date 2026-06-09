/**
 * @file people_counting_jni.cpp
 * @brief Android JNI 桥接：com.footfall.sdk.footfallEng
 *
 * 库名：libpeople_counting_api.so
 *
 * 返回数组约定：
 *   analyze (BGR):
 *     [0]           = 人数 N
 *     [1..N*5]      = 每个目标 xmin, ymin, xmax, ymax, score
 *
 *   similarity (BGR):
 *     jfloat — 融合相似度 [0, 1]；-1=参数无效，首帧无上一帧=0
 *
 */

#include <jni.h>

#include <android/log.h>

#include <opencv2/core.hpp>

#include "people_counting.h"

#define ALOG_TAG "PeopleCountingJNI"

namespace {

// /** 打包 compareScene 结果 */
// jfloatArray packSceneResult(JNIEnv *env, bool is_similar, float similarity)
// {
//     jfloatArray jarr = env->NewFloatArray(2);
//     if (!jarr)
//         return nullptr;
//
//     const float buf[2] = {is_similar ? 1.f : 0.f, similarity};
//     env->SetFloatArrayRegion(jarr, 0, 2, buf);
//     return jarr;
// }

/** 打包 analyze 结果 */
jfloatArray packDetectionResults(JNIEnv *env, const std::vector<PeopleCountingResult> &results)
{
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

/** jbyteArray BGR -> cv::Mat（不拷贝，调用方须在 Mat 使用期间保持数组 pin） */
bool bgrBufferToMat(JNIEnv *env, jint width, jint height, jbyteArray buffer, cv::Mat &out,
                    jbyte **pinned)
{
    *pinned = nullptr;
    if (!buffer || width <= 0 || height <= 0)
        return false;

    const jsize need = static_cast<jsize>(width) * static_cast<jsize>(height) * 3;
    if (env->GetArrayLength(buffer) < need)
        return false;

    *pinned = env->GetByteArrayElements(buffer, nullptr);
    if (!*pinned)
        return false;

    out = cv::Mat(height, width, CV_8UC3, reinterpret_cast<uint8_t *>(*pinned));
    return !out.empty();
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
    const bool ok = pc->init(p, b, be);
    env->ReleaseStringUTFChars(param_path, p);
    env->ReleaseStringUTFChars(bin_path, b);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jfloatArray JNICALL
Java_com_footfall_sdk_footfallEng_nativeAnalyzeBgr(JNIEnv *env, jobject, jlong ptr, jint width,
                                                   jint height, jbyteArray bgrBuffer)
{
    auto *pc = reinterpret_cast<PeopleCounting *>(ptr);
    if (!pc)
        return nullptr;

    jbyte *bytes = nullptr;
    cv::Mat bgr;
    if (!bgrBufferToMat(env, width, height, bgrBuffer, bgr, &bytes))
    {
        __android_log_print(ANDROID_LOG_ERROR, ALOG_TAG, "analyze bgr invalid");
        return nullptr;
    }

    std::vector<PeopleCountingResult> results = pc->analyze(bgr);
    env->ReleaseByteArrayElements(bgrBuffer, bytes, JNI_ABORT);
    return packDetectionResults(env, results);
}

JNIEXPORT jfloat JNICALL
Java_com_footfall_sdk_footfallEng_nativeSimilarityBgr(JNIEnv *env, jobject, jlong ptr,
                                                      jint currWidth, jint currHeight,
                                                      jbyteArray currentBgr, jint prevWidth,
                                                      jint prevHeight, jbyteArray previousBgr)
{
    auto *pc = reinterpret_cast<PeopleCounting *>(ptr);
    if (!pc || !currentBgr || currWidth <= 0 || currHeight <= 0)
        return -1.f;

    jbyte *curr_bytes = nullptr;
    cv::Mat curr;
    if (!bgrBufferToMat(env, currWidth, currHeight, currentBgr, curr, &curr_bytes))
    {
        __android_log_print(ANDROID_LOG_ERROR, ALOG_TAG, "similarity current bgr invalid");
        return -1.f;
    }

    const bool has_prev = previousBgr != nullptr && prevWidth > 0 && prevHeight > 0;
    if (!has_prev)
    {
        env->ReleaseByteArrayElements(currentBgr, curr_bytes, JNI_ABORT);
        return 0.f;
    }

    jbyte *prev_bytes = nullptr;
    cv::Mat prev;
    if (!bgrBufferToMat(env, prevWidth, prevHeight, previousBgr, prev, &prev_bytes))
    {
        env->ReleaseByteArrayElements(currentBgr, curr_bytes, JNI_ABORT);
        __android_log_print(ANDROID_LOG_ERROR, ALOG_TAG, "similarity previous bgr invalid");
        return -1.f;
    }

    const float sim = pc->similarity(curr, prev);
    env->ReleaseByteArrayElements(previousBgr, prev_bytes, JNI_ABORT);
    env->ReleaseByteArrayElements(currentBgr, curr_bytes, JNI_ABORT);
    return sim;
}

// JNIEXPORT jfloatArray JNICALL
// Java_com_footfall_sdk_footfallEng_nativeCompareSceneBgr(JNIEnv *env, jobject, jlong ptr,
//                                                         jint currWidth, jint currHeight,
//                                                         jbyteArray currentBgr, jint prevWidth,
//                                                         jint prevHeight, jbyteArray previousBgr,
//                                                         jfloat threshold)
// {
//     auto *pc = reinterpret_cast<PeopleCounting *>(ptr);
//     if (!pc || !currentBgr || currWidth <= 0 || currHeight <= 0)
//         return nullptr;
//
//     jbyte *curr_bytes = nullptr;
//     cv::Mat curr;
//     if (!bgrBufferToMat(env, currWidth, currHeight, currentBgr, curr, &curr_bytes))
//     {
//         __android_log_print(ANDROID_LOG_ERROR, ALOG_TAG, "compareScene current bgr invalid");
//         return nullptr;
//     }
//
//     const bool has_prev = previousBgr != nullptr && prevWidth > 0 && prevHeight > 0;
//     if (!has_prev)
//     {
//         env->ReleaseByteArrayElements(currentBgr, curr_bytes, JNI_ABORT);
//         return packSceneResult(env, false, 0.f);
//     }
//
//     jbyte *prev_bytes = nullptr;
//     cv::Mat prev;
//     if (!bgrBufferToMat(env, prevWidth, prevHeight, previousBgr, prev, &prev_bytes))
//     {
//         env->ReleaseByteArrayElements(currentBgr, curr_bytes, JNI_ABORT);
//         __android_log_print(ANDROID_LOG_ERROR, ALOG_TAG, "compareScene previous bgr invalid");
//         return nullptr;
//     }
//
//     float gate = threshold;
//     const bool is_similar = pc->compareScene(curr, prev, gate);
//     env->ReleaseByteArrayElements(previousBgr, prev_bytes, JNI_ABORT);
//     env->ReleaseByteArrayElements(currentBgr, curr_bytes, JNI_ABORT);
//     return packSceneResult(env, is_similar, gate);
// }

} // extern "C"
