#ifndef SCENE_CHANGE_API_H_
#define SCENE_CHANGE_API_H_

#include <opencv2/core.hpp>

/**
 * @file scene_change_api.h
 * @brief 场景相似度对外 API（薄封装，隐藏 RobustSceneChange 实现）
 *
 * 核心接口 similarity(current, previous) -> [0, 1] 融合相似度。
 */

class SceneChangeAPI
{
public:
    SceneChangeAPI();
    ~SceneChangeAPI();

    /** 两帧融合相似度 [0, 1]；输入为空时返回 0 */
    float similarity(const cv::Mat &current, const cv::Mat &previous);

    // bool compare(const cv::Mat &current, const cv::Mat &previous, float &threshold);
    // bool process(const cv::Mat &frame, float &threshold);
    // void reset();

private:
    class Impl;
    Impl *impl_;
};

#endif
