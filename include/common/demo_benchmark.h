#ifndef DEMO_BENCHMARK_H_
#define DEMO_BENCHMARK_H_

/**
 * @file demo_benchmark.h
 * @brief PC demo 推理耗时统计：模型预热 + 首帧不计入平均
 */

#include <opencv2/core/core.hpp>

/** 首帧不参与平均耗时统计（预热后的第一次正式推理仍排除） */
struct DemoStatGate
{
    bool skip_first = true;
    int stat_count = 0;

    /** @return true 表示本帧应计入平均 */
    bool should_count()
    {
        if (skip_first)
        {
            skip_first = false;
            return false;
        }
        ++stat_count;
        return true;
    }
};

inline double demo_tick_ms(int64_t start_tick)
{
    return (cv::getTickCount() - start_tick) * 1000.0 / cv::getTickFrequency();
}

inline const char *demo_stat_tag(bool counted)
{
    return counted ? "" : " [首帧不计入统计]";
}

#endif
