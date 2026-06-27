#ifndef PERSON_REID_API_H_
#define PERSON_REID_API_H_

/**
 * @file person_reid_api.h
 * @brief 人体检测 + ReID 组合 API
 *
 * Pipeline: NanoDet person box -> 随机缩放 ROI -> YOLO26 reid embedding
 */

#include "person_detect_nanodet.h"
#include "reid_api.h"

#include <opencv2/core/core.hpp>
#include <random>
#include <vector>

/** 单图人体 ReID 结果 */
struct PersonReidResult
{
    cv::Rect det_box;             ///< NanoDet 原始检测框
    cv::Rect box;                 ///< 实际送入 ReID 的 ROI（可能相对 det_box 随机缩放）
    float det_score = 0.f;        ///< 检测置信度
    float roi_scale = 1.f;        ///< 相对 det_box 的缩放系数
    std::vector<float> embedding; ///< 512 维 L2 归一化特征
    cv::Mat crop_bgr;             ///< ReID ROI 裁剪
    cv::Mat vis_bgr;              ///< 原图 + 检测框(绿) + ReID ROI(橙)
};

/** NanoDet + YOLO26-reid 组合推理 */
class PersonReidAPI
{
public:
    PersonReidAPI();
    ~PersonReidAPI();

    /** 默认加载 NanoDet + yolo26n-reid-opt */
    bool load(bool use_gpu = false);
    bool load(ReidModelVariant reid_variant, bool use_gpu = false);

    bool init(const char *det_param_path, const char *det_bin_path, const char *reid_param_path,
              const char *reid_bin_path, bool use_gpu = false);

    ReidModelVariant reid_variant() const { return reid_variant_; }
    const char *reid_model_name() const { return reidModelVariantName(reid_variant_); }

    void set_num_threads(int num_threads);

    void set_det_threshold(float score_threshold, float nms_threshold);

    /** ROI 随机缩放范围 [min, max]，默认 [0.88, 1.12] */
    void set_roi_jitter_range(float scale_min, float scale_max);

    /**
     * 仅检测最大 person 框。
     * @return 0 成功；-1 输入为空；-2 未检测到 person
     */
    int detect(const cv::Mat &bgr, cv::Rect &det_box, float &det_score);

    /**
     * 在已知检测框上随机缩放 ROI 并提取 ReID。
     * @param roi_jitter true 时对 det_box 做随机缩放（同图两次调用会得到不同 ROI）
     */
    int extractReid(const cv::Mat &bgr, const cv::Rect &det_box, float det_score, PersonReidResult &result,
                    bool roi_jitter = true);

    /** 检测 + 随机 ROI + ReID */
    int extract(const cv::Mat &bgr, PersonReidResult &result, bool roi_jitter = true);

    static float cosineSimilarity(const std::vector<float> &feat1, const std::vector<float> &feat2);

private:
    cv::Rect jitterBox(const cv::Rect &det_box, int img_w, int img_h, float &out_scale) const;
    void drawResultVis(cv::Mat &bgr, const cv::Rect &det_box, const cv::Rect &roi_box, float det_score) const;

    PersonDetectNanodet detector_;
    ReidAPI reid_;
    ReidModelVariant reid_variant_ = ReidModelVariant::N;
    float score_threshold_ = 0.4f;
    float nms_threshold_ = 0.5f;
    float roi_scale_min_ = 0.88f;
    float roi_scale_max_ = 1.12f;
    mutable std::mt19937 rng_{std::random_device{}()};
};

#endif
