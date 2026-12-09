#include "jitterfilter.h"

// 低通滤波器构造函数，初始化上一次输入值为0
LowPassFilter::LowPassFilter() {
    prev_x = 0;
}

// 低通滤波器主函数
// x: 当前输入值
// alpha: 平滑系数（0-1之间，越大越灵敏，越小越平滑）
// 返回滤波后的值
float LowPassFilter::filter(float x, float alpha) {
    // 计算滤波后的输出
    float filtered_x = alpha * x + (1 - alpha) * prev_x;
    // 更新上一次输出
    prev_x = filtered_x;
    return filtered_x;
}

// 低通滤波器关节组构造函数
// 为每个关节初始化两个低通滤波器（分别用于x和y）
LowPassFilterJoints::LowPassFilterJoints() {
    const int num_joints = 17; // 关节数量
    for (int i = 0; i < num_joints; ++i) {
        LowPassFilter filter_y, filter_x;
        filters.push_back({filter_y, filter_x});
    }
}

// 计算平滑系数alpha的函数
// rate: 采样率（Hz）
// cutoff: 截止频率（Hz）
// 返回alpha值
float get_alpha(float rate=30, float cutoff=1) {
    float tau = 1 / (2 * 3.1415926 * cutoff); // 时间常数
    float te = 1 / rate; // 采样周期
    return te / (te + tau);
}

// OneEuro滤波器构造函数
// 初始化参数和内部低通滤波器
OneEuroFilter::OneEuroFilter() : x_filter(), dx_filter()
{
    // freq: 采样频率
    freq = 25;
    // min_cutoff: 最小截止频率
    min_cutoff = 1;
    // beta: 截止频率调节参数
    beta = 0.05;
    // d_cutoff: 导数滤波器的截止频率
    d_cutoff = 1;
    // prev_x: 上一次输入值
    prev_x = 0;
}

/*
OneEuro滤波器主函数
@Yt = AXt +(1-A)Y(t-1)
@Y(t-1): 上次输出
@A: 平滑系数（0-1，越大越灵敏，越小越平滑）
x: 当前输入值
返回滤波后的值
*/
float OneEuroFilter::filter(float x) {
    if (!initialized) {
        prev_x = x;
        initialized = true;
        return x;
    }
    // 计算输入信号的导数
    dx = (x - prev_x) * freq;
    // 对导数进行低通滤波，得到平滑后的导数
    float dx_smoothed = dx_filter.filter(dx, get_alpha(freq, d_cutoff));
    // 根据平滑后的导数动态调整截止频率
    float cutoff = min_cutoff + beta * abs(dx_smoothed);
    // 对输入信号进行低通滤波
    float x_filtered = x_filter.filter(x, get_alpha(freq, cutoff));
    // 更新上一次输入值
    prev_x = x;

    return x_filtered;
}

// OneEuro滤波器关节组构造函数
// 为每个关节初始化两个OneEuro滤波器（分别用于x和y）
OneEuroFilterJoints::OneEuroFilterJoints(int num_joints) {
    filters.reserve(static_cast<size_t>(num_joints));
    for (int i = 0; i < num_joints; ++i) {
        filters.push_back({OneEuroFilter(), OneEuroFilter()});
    }
}