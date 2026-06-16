#ifndef ROBUST_SCENE_CHANGE_H_
#define ROBUST_SCENE_CHANGE_H_

#include <opencv2/core.hpp>
#include <vector>

/**
 * @file robust_scene_change.h
 * @brief 鲁棒场景相似度检测
 *
 * 核心接口 similarity(current, previous) -> [0, 1] 融合相似度。
 */

// /** analyze 调试输出 */
// struct RobustSceneChangeResult
// {
//     cv::Mat diff;
//     cv::Mat mask;
//     float similarity = 0.f;
//     float mean_diff = 0.f;
//     float edge_mean_diff = 0.f;
//     float motion_ratio = 0.f;
//     int motion_pixel_count = 0;
//     int max_region_area = 0;
//     std::vector<cv::Rect> change_boxes;
// };

/**
 * 鲁棒场景变化检测器（帧差 + 边缘差 + 连通域等多指标融合）。
 * SceneChangeAPI 的底层实现。
 */
class RobustSceneChange
{
public:
    RobustSceneChange();

    /**
     * 计算两帧融合相似度。
     * @return [0, 1]，越大越相似；输入为空时返回 0
     */
    float similarity(const cv::Mat &current, const cv::Mat &previous);

    // void setDownscaleWidth(int width);
    // int getDownscaleWidth() const;
    // void setPixelThreshold(int threshold);
    // int getPixelThreshold() const;
    // void setBlurSize(int blur_size);
    // int getBlurSize() const;
    // void setAdaptiveStdFactor(float factor);
    // float getAdaptiveStdFactor() const;
    // void setUseMorphology(bool enable);
    // bool getUseMorphology() const;
    // void setUseEdgeDiff(bool enable);
    // bool getUseEdgeDiff() const;
    // void setMeanDiffRef(float ref);
    // float getMeanDiffRef() const;
    // void setMotionRatioRef(float ref);
    // float getMotionRatioRef() const;
    // void setEdgeMeanDiffRef(float ref);
    // float getEdgeMeanDiffRef() const;
    // void setMaxRegionAreaRef(float ref);
    // float getMaxRegionAreaRef() const;
    // void setMinArea(int min_area);
    // int getMinArea() const;
    // void reset();
    // bool compare(const cv::Mat &current, const cv::Mat &previous, float &threshold);
    // bool process(const cv::Mat &frame, float &threshold);
    // RobustSceneChangeResult analyze(const cv::Mat &current, const cv::Mat &previous);

private:
    struct Metrics
    {
        float mean_diff = 0.f;
        float edge_mean_diff = 0.f;
        float motion_ratio = 0.f;
        int max_region_area = 0;
    };

    // cv::Mat prev_gray_ds_;
    // bool has_prev_ = false;

    int downscale_width_ = 160;
    int pixel_threshold_ = 20;
    int min_area_ = 40;
    int blur_size_ = 5;
    float adaptive_std_factor_ = 2.5f;
    bool use_morphology_ = true;
    bool use_edge_diff_ = true;

    float mean_diff_ref_ = 12.f;
    float motion_ratio_ref_ = 0.03f;
    float edge_mean_diff_ref_ = 8.f;
    float max_region_area_ref_ = 300.f;

    cv::Mat toGray(const cv::Mat &frame) const;
    cv::Mat downscaleGray(const cv::Mat &gray) const;
    cv::Mat preprocessGray(const cv::Mat &gray) const;
    cv::Mat computeEdgeMag(const cv::Mat &gray) const;
    float computeMeanAbsDiff(const cv::Mat &a, const cv::Mat &b, cv::Mat *diff_out) const;
    void buildMask(const cv::Mat &diff, cv::Mat &mask, int *motion_pixel_count,
                   float *motion_ratio) const;
    void extractRegions(const cv::Mat &mask, int src_width, int src_height,
                        std::vector<cv::Rect> *boxes, int *max_area) const;
    Metrics computeMetrics(const cv::Mat &current_ds, const cv::Mat &previous_ds);
    float computeSimilarity(const Metrics &m) const;
    // RobustSceneChangeResult buildResult(const cv::Mat &current_ds, const cv::Mat &previous_ds,
    //                                     int src_width, int src_height);
};

#endif
