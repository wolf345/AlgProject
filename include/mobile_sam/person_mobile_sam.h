#ifndef PERSON_MOBILE_SAM_H
#define PERSON_MOBILE_SAM_H

/**
 * @file person_mobile_sam.h
 * @brief MobileSAM 点提示分割（MNN encoder + decoder，C++ prompt 编码）
 */

#include <memory>
#include <opencv2/core/core.hpp>
#include <string>
#include <vector>

#include "mobile_sam_types.h"

struct MobileSamPromptWeights
{
    float pe_gaussian[256];
    float point_embed[1024];
    float not_a_point[256];
    float no_mask[256];
};

class PersonMobileSam
{
public:
    PersonMobileSam();
    ~PersonMobileSam();

    void set_num_threads(int threads);
    void set_use_gpu(bool use_gpu);

    /** encoder_mnn / decoder_mnn / prompt_weights 可传 nullptr 使用默认 deploy 路径 */
    int load(const char *encoder_mnn = nullptr, const char *decoder_mnn = nullptr,
             const char *prompt_weights = nullptr);

    /** 编码图像 embedding，可复用 */
    int set_image(const cv::Mat &bgr);

    /** 单点/多点提示分割，坐标为原图像素坐标 */
    int predict(const std::vector<MobileSamPoint> &points, MobileSamResult &result);

    int draw(cv::Mat &bgr, const MobileSamResult &result, const cv::Scalar &color = cv::Scalar(30, 144, 144));

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    int load_prompt_weights(const char *path, MobileSamPromptWeights &w);
    int encode_prompt(const std::vector<MobileSamPoint> &points, std::vector<float> &sparse,
                      std::vector<float> &dense) const;
    int postprocess_mask(const std::vector<float> &iou_pred, const std::vector<float> &low_masks,
                         MobileSamResult &result) const;

    MobileSamPromptWeights prompt_w_;
    bool prompt_loaded_;
    int num_threads_;
    bool use_gpu_;

    int orig_w_;
    int orig_h_;
    int input_w_;
    int input_h_;
    float scale_;
    bool image_ready_;
    std::vector<float> image_embeddings_;
};

#endif // PERSON_MOBILE_SAM_H
