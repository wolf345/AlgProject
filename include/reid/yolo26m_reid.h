#ifndef YOLO26M_REID_H_
#define YOLO26M_REID_H_

/**
 * @file yolo26m_reid.h
 * @brief Ultralytics YOLO26m-reid 行人/目标 ReID 特征提取（ncnn）
 *
 * 模型：yolo26m-reid-opt.param/.bin（由 yolo26m-reid.onnx 经 pnnx 导出）
 * 输入：448×448 BGR，像素 /255
 * 输出：512 维 L2 归一化 embedding（ncnn out0）
 */

#include <net.h>

#include <opencv2/core/core.hpp>
#include <vector>

/** ReID 特征维度 */
static const int YOLO26M_REID_DIM = 512;

/** 默认输入边长（与 ONNX metadata imgsz 一致） */
static const int YOLO26M_REID_INPUT_SIZE = 448;

/** YOLO26m-reid ncnn 推理 */
class Yolo26mReid
{
public:
    Yolo26mReid();
    ~Yolo26mReid();

    int loadModel(const char *param_path, const char *bin_path, bool use_gpu = false);

    void setNumThreads(int num_threads);

    /**
     * 整图提取 embedding。
     * 图像会被 resize 到 448×448。
     */
    int extract(const cv::Mat &bgr, std::vector<float> &embedding);

    /**
     * 按 bbox 裁剪后提取 embedding。
     * @param bgr 原图 BGR
     * @param box 目标框（像素坐标，可超出边界，内部 clip）
     */
    int extract(const cv::Mat &bgr, const cv::Rect &box, std::vector<float> &embedding);

    /** 余弦相似度（输入须为 L2 归一化向量） */
    static float cosineSimilarity(const std::vector<float> &feat1, const std::vector<float> &feat2);

private:
    int extractFromCrop(const cv::Mat &crop_bgr, std::vector<float> &embedding);

    ncnn::Net net_;
    bool use_gpu_ = false;
    int num_threads_ = 4;
    int input_size_ = YOLO26M_REID_INPUT_SIZE;
};

#endif
