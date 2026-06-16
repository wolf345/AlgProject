#ifndef HAND_DETECT_H_
#define HAND_DETECT_H_

/**
 * @file hand_detect.h
 * @brief 手部目标检测（YoloFastest 变体）
 *
 * 轻量级 ncnn 手部检测器，输出手部边界框。
 * 支持线程数、大小核、GPU 等运行时配置。
 */

#include "net.h"
#include <cpu.h>

#include <vector>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <iostream>

/** 单个手部检测框（原图像素坐标） */
class TargetBox
{
private:
    float getWidth() { return (x2 - x1); };
    float getHeight() { return (y2 - y1); };

public:
    float x1;    ///< 左
    float y1;    ///< 上
    float x2;    ///< 右
    float y2;    ///< 下
    int cate;    ///< 类别索引
    float score; ///< 置信度

    float area() { return getWidth() * getHeight(); };
};

/** 手部 YOLO 检测器（底层实现） */
class handDetect
{
private:
    ncnn::Net net;
    std::vector<float> anchor;

    char *inputName;
    char *outputName1;
    char *outputName2;

    int numAnchor;
    int numOutput;
    int numThreads;
    int numCategory;
    int inputWidth, inputHeight;

    float nmsThresh;

    int currentPowerSave = 1; // 默认为小核

    int nmsHandle(std::vector<TargetBox> &tmpBoxes, std::vector<TargetBox> &dstBoxes);
    int getCategory(const float *values, int index, int &category, float &score);
    int predHandle(const ncnn::Mat *out, std::vector<TargetBox> &dstBoxes,
                   const float scaleW, const float scaleH, const float thresh);
    float intersection_area(const TargetBox &a, const TargetBox &b);
    static bool scoreSort(TargetBox a, TargetBox b);

public:
    handDetect();
    ~handDetect();

    /** 加载 ncnn 模型 */
    int loadModel(const char* paramPath, const char* binPath);

    /**
     * 检测原图中的手部。
     * @param srcImg BGR 原图
     * @param dstBoxes 输出检测框列表
     * @param thresh 置信度阈值
     */
    int detection(const cv::Mat srcImg, std::vector<TargetBox> &dstBoxes,
                  const float thresh = 0.3);

    /** 设置 OpenMP 线程数 */
    void setNumThreads(int num_threads);
    /** 设置 CPU 能耗模式：1=小核，2=大核 */
    void setPowerSave(int powersave);
    /** 设置是否使用 Vulkan GPU */
    void setUseGPU(bool use_gpu);
};

#endif
