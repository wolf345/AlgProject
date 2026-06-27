#ifndef MEDIAPIPE_HAND_LANDMARK_DETECT_H_
#define MEDIAPIPE_HAND_LANDMARK_DETECT_H_

/**
 * @file hand_landmark_detect.h
 * @brief MediaPipe Hand Landmark 模型（ncnn）
 *
 * 输入 224×224 RGB 裁剪图 + 仿射逆矩阵，输出 21 个关键点。
 * 模型：hand_lite-op / hand_full-op
 */

#include <net.h>
#include <opencv2/opencv.hpp>
#include <vector>

class MpHandLandmarkDetect
{
public:
    MpHandLandmarkDetect();
    ~MpHandLandmarkDetect();

    /** 加载 ncnn 模型 */
    int loadModel(const char *paramPath, const char *binPath, bool useGPU = false);

    /**
     * 在裁剪后的手部图像上推理关键点。
     * @param rgb 224×224 RGB 图
     * @param trans_mat_inv 裁剪仿射变换的逆矩阵（2×3）
     * @param landmarks 输出 21 点（原图像素坐标）
     * @return 手部 presence score
     */
    float detect(const cv::Mat &rgb, const cv::Mat &trans_mat_inv, std::vector<cv::Point2f> &landmarks);

    void setNumThreads(int num_threads);

private:
    ncnn::Net net_;
    int numThreads_ = 4;
    bool hasGPU_ = false;
};

#endif
