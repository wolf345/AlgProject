/**
 * @file jitterfilter.h
 * @brief 关键点时序平滑滤波（One Euro Filter）
 *
 * 用于 RTMPose 等姿态估计输出的关键点去抖动。
 * 参考：https://programtalk.com/vs4/python/HectorPulido/Vtuber-Framework-Unity-and-Python/source/TrackingBackend/pose_models/one_euro_filter.py/
 */

#ifndef JITTERFILTER_H_
#define JITTERFILTER_H_

#include <chrono>
#include <math.h>
#include <vector>

/** 一阶低通滤波器 */
class LowPassFilter {
private:
    float prev_x;
public:
    LowPassFilter();
    /** @param alpha 平滑系数，越大越跟随新值 */
    float filter(float x, float alpha=0.8);
};

/** 多关节低通滤波（x/y 各一个滤波器） */
class LowPassFilterJoints {
public:
    std::vector<std::pair<LowPassFilter, LowPassFilter>> filters;
    LowPassFilterJoints();
};

/** 单通道 One Euro Filter，自适应截止频率 */
class OneEuroFilter {
private:
    float freq;
    float min_cutoff;
    float beta;
    float d_cutoff;

    LowPassFilter x_filter, dx_filter;
    float prev_x;
    float dx;
    bool initialized = false;

public:
    OneEuroFilter();
    /** 输入新采样值，返回平滑后的值 */
    float filter(float x);
};

/** 多关节 One Euro Filter（每个关键点 x/y 独立滤波） */
class OneEuroFilterJoints {
public:
    std::vector<std::pair<OneEuroFilter, OneEuroFilter>> filters;
    explicit OneEuroFilterJoints(int num_joints = 17);
};

#endif
