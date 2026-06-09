#ifndef PEOPLE_COUNTING_H_
#define PEOPLE_COUNTING_H_

#include <memory>
#include <opencv2/core.hpp>
#include <vector>

/**
 * @file people_counting.h
 * @brief 人流量统计 / 人体检测服务（Android JNI 底层）
 *
 * ============================================================================
 * 模块职责
 * ============================================================================
 *
 * 1. 人体检测（analyze）
 *    基于 ncnn 的 YoloFast / NanoDet，输出 person 类检测框。
 *
 * 2. 场景帧差（similarity）
 *    返回两帧融合相似度 [0, 1]，门控由 Android 层自行判定。
 *    内部委托 SceneChangeAPI，与检测模型相互独立。
 *
 * ============================================================================
 * 推荐调用链（Android 10s 间隔）
 * ============================================================================
 *
 *   footfallEng eng;
 *   eng.init(param, bin);
 *
 *   byte[] prevBgr = null;
 *   // 每 10s:
 *   float sim = eng.similarity(w, h, currBgr, 0, 0, prevBgr);
 *   if (sim >= 0f && sim < 0.7f) {   // 有变化
 *       float[] det = eng.analyze(w, h, currBgr);
 *   }
 *   prevBgr = currBgr;
 *
 * 说明：上一帧由 Android 层缓存；C++ 不做业务编排。
 *
 * ============================================================================
 * JNI 返回布局（BGR 接口，见 people_counting_jni.cpp）
 * ============================================================================
 *
 * analyze:    [count, xmin, ymin, xmax, ymax, score, ...]
 * similarity: float [0, 1]；-1 表示参数无效
 */

/** 单个行人检测框（像素坐标，左上 + 右下） */
struct PeopleCountingResult
{
    int xmin;   ///< 左
    int ymin;   ///< 上
    int xmax;   ///< 右
    int ymax;   ///< 下
    float score; ///< 置信度
};

/** 底层检测器，与 person_detect_yolofast / person_detect_nanodet 对应 */
enum class PeopleCountingBackend
{
    YoloFast = 0,
    NanoDet = 1,
};

class PeopleCounting
{
public:
    PeopleCounting();
    ~PeopleCounting();

    PeopleCounting(const PeopleCounting &) = delete;
    PeopleCounting &operator=(const PeopleCounting &) = delete;
    PeopleCounting(PeopleCounting &&) noexcept;
    PeopleCounting &operator=(PeopleCounting &&) noexcept;

    /**
     * 加载 ncnn 模型，须在 analyze 前调用。
     * @param param_path .param 文件绝对路径
     * @param bin_path   .bin 文件绝对路径
     */
    bool init(const char *param_path, const char *bin_path,
              PeopleCountingBackend backend = PeopleCountingBackend::NanoDet);

    /**
     * 单帧人体检测，始终运行 ncnn（无门控）。
     * @return person 类检测框列表；模型未加载或输入为空时返回空 vector
     */
    std::vector<PeopleCountingResult> analyze(const cv::Mat &frame);

    /**
     * 两帧融合相似度（仅计算，不做门控判定）。
     * @return 实际相似度 [0, 1]；输入为空时返回 0
     */
    float similarity(const cv::Mat &current, const cv::Mat &previous);

    // /**
    //  * 两帧场景相似度判定（帧差门控）。
    //  * @param threshold 传入：门控阈值 [0,1]，如 0.92
    //  *                  返回：实际相似度 [0,1]
    //  * @return true  — 相似，上层可跳过 analyze
    //  *         false — 有变化，上层应调用 analyze
    //  */
    // bool compareScene(const cv::Mat &current, const cv::Mat &previous, float &threshold);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif
