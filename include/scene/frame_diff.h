#ifndef FRAME_DIFF_H_
#define FRAME_DIFF_H_

#include <opencv2/core.hpp>
#include <vector>

/**
 * @file frame_diff.h
 * @brief 两帧帧差法运动/画面变化检测
 * @auto pengxiaofei
 *
 * ============================================================================
 * 设计说明
 * ============================================================================
 *
 * 1. 目标
 *    对比相邻两帧图像，判断画面是否发生显著变化，并输出变化区域位置。
 *    适用于：监控视频运动触发、静态场景过滤、预检测门控等。
 *
 * 2. 输入 / 输出
 *    - 输入：BGR / GRAY / BGRA 格式的 cv::Mat，支持 process（流式）或 compare（显式两帧）
 *    - 输出：FrameDiffResult，含差分图、二值掩码、统计量、变化框及 has_motion 判定
 *
 * 3. 处理流水线
 *
 *    当前帧 + 上一帧
 *         |
 *         v
 *    [灰度化 toGray]          BGR/BGRA -> 单通道灰度
 *         |
 *         v
 *    [高斯模糊 preprocessGray] blur_size > 0 时启用，抑制传感器噪声与压缩噪点
 *         |
 *         v
 *    [帧差 absdiff]            diff(x,y) = |curr(x,y) - prev(x,y)|
 *         |
 *         v
 *    [像素阈值 threshold]      diff > threshold -> mask=255，否则 mask=0
 *         |
 *         v
 *    [形态学开闭运算]           可选；开运算去孤立噪点，闭运算填补小孔洞
 *         |
 *         v
 *    [统计 + 连通域]           计算 motion_pixel_count / motion_ratio
 *                               findContours -> 过滤 area < min_area -> motion_boxes
 *         |
 *         v
 *    [运动判定 has_motion]     见第 4 节
 *
 * 4. 运动判定逻辑（has_motion）
 *
 *    满足以下 **任一** 条件，则 has_motion = true（画面有变化）：
 *
 *    条件 A — 全局占比：
 *      motion_ratio = motion_pixel_count / (width * height)
 *      motion_ratio >= motion_ratio_threshold
 *
 *    条件 B — 局部区域：
 *      存在至少一个连通变化区域，其轮廓面积 >= min_area
 *      （对应 motion_boxes 非空）
 *
 *    说明：
 *    - 条件 A 适合检测大面积变化（如镜头大幅移动、多人进入）
 *    - 条件 B 适合检测小目标运动（如远处行人），即使占比很低也能触发
 *    - 两条件为 OR 关系，任一满足即判定有变化
 *
 * 5. 可调参数
 *
 *    | 参数                      | 默认值 | 作用                                      |
 *    |---------------------------|--------|-------------------------------------------|
 *    | threshold                 | 25     | 像素灰度差阈值，越大越不敏感              |
 *    | motion_ratio_threshold    | 0.001  | 变化像素占比阈值（0.1%）                  |
 *    | min_area                  | 100    | 有效变化区域最小轮廓面积（像素²）         |
 *    | blur_size                 | 5      | 高斯模糊核（奇数），0 关闭                |
 *    | use_morphology            | true   | 是否对 mask 做开闭运算去噪                |
 *
 *    调参建议：
 *    - 噪声多 / 画面抖动：增大 threshold 或 blur_size
 *    - 漏检小目标：降低 threshold 或 min_area
 *    - 误报（光照渐变）：增大 motion_ratio_threshold 或 threshold
 *
 * 6. 两种调用方式
 *
 *    process(frame)  — 流式：内部缓存上一帧灰度图，首帧仅初始化，返回空结果
 *    compare(curr, prev) — 批处理：显式传入两帧，不依赖内部状态
 *
 *    切换视频源或跳帧时，应调用 reset() 清空上一帧缓存。
 *
 * 7. 结果字段（FrameDiffResult）
 *
 *    diff              灰度差分图，值域 [0, 255]
 *    mask              二值变化掩码，255=变化像素，0=不变
 *    has_motion        最终判定：画面是否有变化
 *    motion_pixel_count mask 中白点数量
 *    motion_ratio      变化像素占全图比例
 *    motion_boxes      有效变化区域的外接矩形列表
 *
 * ============================================================================
 */

/** 单帧帧差结果 */
struct FrameDiffResult
{
    cv::Mat diff;                       ///< 灰度差分图（0~255）
    cv::Mat mask;                       ///< 二值变化掩码
    bool has_motion = false;            ///< 画面是否有变化（见设计说明第 4 节）
    int motion_pixel_count = 0;         ///< 变化像素数（mask 白点数量）
    float motion_ratio = 0.f;           ///< 变化像素占比 [0, 1]
    std::vector<cv::Rect> motion_boxes; ///< 变化区域外接矩形（面积 >= min_area）
};

/** 两帧帧差法画面变化检测，详见文件头设计说明 */
class FrameDiff
{
public:
    FrameDiff();

    /** 像素差分阈值，范围 [0, 255]，默认 25 */
    void setThreshold(int threshold);
    int getThreshold() const;

    /** 判定画面变化的最小像素占比，默认 0.001（0.1%） */
    void setMotionRatioThreshold(float ratio);
    float getMotionRatioThreshold() const;

    /** 连通域最小面积，小于该值的区域忽略，默认 100 */
    void setMinArea(int min_area);
    int getMinArea() const;

    /** 高斯模糊核大小（奇数），0 表示关闭，默认 5 */
    void setBlurSize(int blur_size);
    int getBlurSize() const;

    /** 是否做开闭运算去噪，默认 true */
    void setUseMorphology(bool enable);
    bool getUseMorphology() const;

    /** 清空上一帧缓存 */
    void reset();

    /**
     * 与内部缓存的上一帧做帧差；首帧仅缓存、无运动。
     * @param frame 当前 BGR/GRAY 帧
     */
    FrameDiffResult process(const cv::Mat &frame);

    /** 显式指定两帧做帧差，不依赖内部缓存 */
    FrameDiffResult compare(const cv::Mat &current, const cv::Mat &previous);

private:
    cv::Mat prev_gray_;
    bool has_prev_ = false;

    int threshold_ = 25;
    int min_area_ = 100;
    int blur_size_ = 5;
    float motion_ratio_threshold_ = 0.001f;
    bool use_morphology_ = true;

    cv::Mat toGray(const cv::Mat &frame) const;
    cv::Mat preprocessGray(const cv::Mat &gray) const;
    FrameDiffResult compute(const cv::Mat &current_gray, const cv::Mat &previous_gray);
};

#endif
