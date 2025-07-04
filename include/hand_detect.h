#ifndef NCNN_H_
#define NCNN_H_

#include "net.h"
#include <cpu.h>

#include <vector>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <iostream>

class TargetBox
{
private:
    float getWidth() { return (x2 - x1); };
    float getHeight() { return (y2 - y1); };

public:
    float x1;
    float y1;
    float x2;
    float y2;

    int cate;
    float score;

    float area() { return getWidth() * getHeight(); };
};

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

    int loadModel(const char* paramPath, const char* binPath);
    int detection(const cv::Mat srcImg, std::vector<TargetBox> &dstBoxes, 
                  const float thresh = 0.3);

    // 新增：设置线程数
    void setNumThreads(int num_threads);
    // 新增：设置能耗模式（1=小核，2=大核）
    void setPowerSave(int powersave);
    // 新增：设置是否使用GPU
    void setUseGPU(bool use_gpu);
};
#endif