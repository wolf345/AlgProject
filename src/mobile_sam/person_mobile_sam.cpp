#include "person_mobile_sam.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>

#include <MNN/expr/Executor.hpp>
#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#ifndef ALG_MODELS_DIR
#define ALG_MODELS_DIR "models"
#endif

struct PersonMobileSam::Impl
{
    std::shared_ptr<MNN::Express::Executor::RuntimeManager> rtmgr;
    MNN::Express::Module *encoder = nullptr;
    MNN::Express::Module *decoder = nullptr;

    ~Impl()
    {
        if (encoder)
            MNN::Express::Module::destroy(encoder);
        if (decoder)
            MNN::Express::Module::destroy(decoder);
    }
};

namespace {

static const float kPixelMean[3] = {123.675f, 116.28f, 103.53f};
static const float kPixelStd[3] = {58.395f, 57.12f, 57.375f};

static int argmax4(const float *arr)
{
    int idx = 0;
    for (int i = 1; i < MOBILE_SAM_NUM_MASKS; i++)
    {
        if (arr[i] > arr[idx])
            idx = i;
    }
    return idx;
}

static void pe_encoding(const float *gaussian, const float *coords_xy, int num_points, int image_w, int image_h,
                        float *out_embed)
{
    for (int i = 0; i < num_points; i++)
    {
        const float x = coords_xy[i * 2 + 0] / image_w;
        const float y = coords_xy[i * 2 + 1] / image_h;
        const float cx = 2.f * x - 1.f;
        const float cy = 2.f * y - 1.f;
        for (int j = 0; j < 128; j++)
        {
            const float v = cx * gaussian[j] + cy * gaussian[128 + j];
            const float ang = 2.f * 3.14159265f * v;
            out_embed[i * MOBILE_SAM_EMBED_DIM + j] = std::sin(ang);
            out_embed[i * MOBILE_SAM_EMBED_DIM + 128 + j] = std::cos(ang);
        }
    }
}

static void resize_mask_bilinear(const float *src, int src_h, int src_w, float *dst, int dst_h, int dst_w)
{
    cv::Mat src_mat(src_h, src_w, CV_32FC1, (void *)src);
    cv::Mat dst_mat(dst_h, dst_w, CV_32FC1, dst);
    cv::resize(src_mat, dst_mat, cv::Size(dst_w, dst_h), 0, 0, cv::INTER_LINEAR);
}

static bool copy_varp_nchw(const MNN::Express::VARP &var, std::vector<float> &out)
{
    if (var.get() == nullptr)
        return false;
    using namespace MNN::Express;
    auto nchw = _Convert(var, NCHW);
    const auto *info = nchw->getInfo();
    if (!info)
        return false;
    const float *ptr = nchw->readMap<float>();
    if (!ptr)
        return false;
    out.assign(ptr, ptr + info->size);
    return true;
}

static void fill_input_nchw_normalized(const cv::Mat &rgb, float *dst)
{
    const int hw = rgb.rows * rgb.cols;
    for (int y = 0; y < rgb.rows; y++)
    {
        const uchar *row = rgb.ptr<uchar>(y);
        for (int x = 0; x < rgb.cols; x++)
        {
            const uchar *pix = row + x * 3;
            const int idx = y * rgb.cols + x;
            dst[0 * hw + idx] = (pix[0] - kPixelMean[0]) / kPixelStd[0];
            dst[1 * hw + idx] = (pix[1] - kPixelMean[1]) / kPixelStd[1];
            dst[2 * hw + idx] = (pix[2] - kPixelMean[2]) / kPixelStd[2];
        }
    }
}

static MNN::Express::Executor::RuntimeManager *create_runtime(int num_threads, bool use_gpu)
{
    MNN::ScheduleConfig config;
    config.numThread = num_threads;
    if (use_gpu)
    {
#if defined(MNN_USE_OPENCL)
        config.type = MNN_FORWARD_OPENCL;
#elif defined(MNN_USE_VULKAN)
        config.type = MNN_FORWARD_VULKAN;
#else
        config.type = MNN_FORWARD_CPU;
#endif
    }
    else
    {
        config.type = MNN_FORWARD_CPU;
    }
    return MNN::Express::Executor::RuntimeManager::createRuntimeManager(config);
}

} // namespace

PersonMobileSam::PersonMobileSam() : impl_(new Impl)
{
    num_threads_ = 4;
    use_gpu_ = false;
    prompt_loaded_ = false;
    orig_w_ = 0;
    orig_h_ = 0;
    input_w_ = 0;
    input_h_ = 0;
    scale_ = 1.f;
    image_ready_ = false;
    std::memset(&prompt_w_, 0, sizeof(prompt_w_));
}

PersonMobileSam::~PersonMobileSam() = default;

void PersonMobileSam::set_num_threads(int threads)
{
    num_threads_ = threads;
}

void PersonMobileSam::set_use_gpu(bool use_gpu)
{
    use_gpu_ = use_gpu;
}

int PersonMobileSam::load_prompt_weights(const char *path, MobileSamPromptWeights &w)
{
    if (!path)
        return -1;
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return -2;

    uint32_t count = 0;
    in.read(reinterpret_cast<char *>(&count), sizeof(count));
    if (count != 4)
        return -3;

    auto read_blob = [&](float *dst, size_t n) -> bool {
        uint32_t sz = 0;
        in.read(reinterpret_cast<char *>(&sz), sizeof(sz));
        if (sz != n)
            return false;
        in.read(reinterpret_cast<char *>(dst), sizeof(float) * n);
        return in.good();
    };

    if (!read_blob(w.pe_gaussian, 256))
        return -4;
    if (!read_blob(w.point_embed, 1024))
        return -5;
    if (!read_blob(w.not_a_point, 256))
        return -6;
    if (!read_blob(w.no_mask, 256))
        return -7;
    return 0;
}

int PersonMobileSam::load(const char *encoder_mnn, const char *decoder_mnn, const char *prompt_weights)
{
    const std::string base = std::string(ALG_MODELS_DIR) + "/mobile_sam/deploy/";
    const std::string enc_path = encoder_mnn ? encoder_mnn : (base + "mobile_sam_encoder.mnn");
    const std::string dec_path = decoder_mnn ? decoder_mnn : (base + "mobile_sam_decoder.mnn");
    const std::string prompt_path = prompt_weights ? prompt_weights : (base + "mobile_sam_prompt_weights.bin");

    if (load_prompt_weights(prompt_path.c_str(), prompt_w_) != 0)
        return -1;
    prompt_loaded_ = true;

    impl_->rtmgr.reset(create_runtime(num_threads_, use_gpu_));
    if (!impl_->rtmgr)
        return -2;

    MNN::Express::Module::Config mconfig;
    mconfig.shapeMutable = false;

    const std::vector<std::string> enc_inputs = {"image"};
    const std::vector<std::string> enc_outputs = {"image_embeddings"};
    impl_->encoder = MNN::Express::Module::load(enc_inputs, enc_outputs, enc_path.c_str(), impl_->rtmgr, &mconfig);
    if (!impl_->encoder)
        return -3;

    const std::vector<std::string> dec_inputs = {"image_embeddings", "sparse_prompt_embeddings",
                                                 "dense_prompt_embeddings"};
    const std::vector<std::string> dec_outputs = {"iou_predictions", "low_res_masks"};
    impl_->decoder = MNN::Express::Module::load(dec_inputs, dec_outputs, dec_path.c_str(), impl_->rtmgr, &mconfig);
    if (!impl_->decoder)
        return -4;

    image_ready_ = false;
    image_embeddings_.clear();
    return 0;
}

int PersonMobileSam::set_image(const cv::Mat &bgr)
{
    if (bgr.empty())
        return -1;
    if (!prompt_loaded_ || !impl_->encoder)
        return -2;

    orig_w_ = bgr.cols;
    orig_h_ = bgr.rows;

    scale_ = std::min((float)MOBILE_SAM_IMG_SIZE / orig_w_, (float)MOBILE_SAM_IMG_SIZE / orig_h_);
    input_w_ = (int)std::round(orig_w_ * scale_);
    input_h_ = (int)std::round(orig_h_ * scale_);
    const int padw = MOBILE_SAM_IMG_SIZE - input_w_;
    const int padh = MOBILE_SAM_IMG_SIZE - input_h_;

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(input_w_, input_h_), 0, 0, cv::INTER_LINEAR);
    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, 0, padh, 0, padw, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    using namespace MNN::Express;
    auto input = _Input({1, 3, MOBILE_SAM_IMG_SIZE, MOBILE_SAM_IMG_SIZE}, NCHW, halide_type_of<float>());
    fill_input_nchw_normalized(padded, input->writeMap<float>());

    const auto outputs = impl_->encoder->onForward({input});
    if (outputs.empty() || !copy_varp_nchw(outputs[0], image_embeddings_))
        return -3;

    image_ready_ = true;
    return 0;
}

int PersonMobileSam::encode_prompt(const std::vector<MobileSamPoint> &points, std::vector<float> &sparse,
                                   std::vector<float> &dense) const
{
    if (points.empty())
        return -1;

    const int num_user = (int)points.size();
    const int num_tokens = num_user + 1;

    std::vector<float> coords(num_tokens * 2, 0.f);
    std::vector<int> labels(num_tokens, -1);
    for (int i = 0; i < num_user; i++)
    {
        coords[i * 2 + 0] = points[i].x * scale_ + 0.5f;
        coords[i * 2 + 1] = points[i].y * scale_ + 0.5f;
        labels[i] = points[i].label;
    }

    sparse.assign(num_tokens * MOBILE_SAM_EMBED_DIM, 0.f);
    pe_encoding(prompt_w_.pe_gaussian, coords.data(), num_tokens, MOBILE_SAM_IMG_SIZE, MOBILE_SAM_IMG_SIZE,
                sparse.data());

    for (int i = 0; i < num_tokens; i++)
    {
        float *emb = sparse.data() + i * MOBILE_SAM_EMBED_DIM;
        const int lb = labels[i];
        if (lb == -1)
        {
            std::fill(emb, emb + MOBILE_SAM_EMBED_DIM, 0.f);
            for (int c = 0; c < MOBILE_SAM_EMBED_DIM; c++)
                emb[c] += prompt_w_.not_a_point[c];
        }
        else if (lb >= 0 && lb < 4)
        {
            const float *add = prompt_w_.point_embed + lb * MOBILE_SAM_EMBED_DIM;
            for (int c = 0; c < MOBILE_SAM_EMBED_DIM; c++)
                emb[c] += add[c];
        }
    }

    const int plane = MOBILE_SAM_EMBED_SIZE * MOBILE_SAM_EMBED_SIZE;
    dense.assign(MOBILE_SAM_EMBED_DIM * plane, 0.f);
    for (int c = 0; c < MOBILE_SAM_EMBED_DIM; c++)
        std::fill(dense.begin() + c * plane, dense.begin() + (c + 1) * plane, prompt_w_.no_mask[c]);

    return 0;
}

int PersonMobileSam::predict(const std::vector<MobileSamPoint> &points, MobileSamResult &result)
{
    if (!image_ready_ || image_embeddings_.empty())
        return -1;
    if (points.empty() || !impl_->decoder)
        return -2;

    std::vector<float> sparse;
    std::vector<float> dense;
    if (encode_prompt(points, sparse, dense) != 0)
        return -3;

    const int num_tokens = (int)points.size() + 1;
    using namespace MNN::Express;

    auto embed_in = _Input({1, MOBILE_SAM_EMBED_DIM, MOBILE_SAM_EMBED_SIZE, MOBILE_SAM_EMBED_SIZE}, NCHW,
                             halide_type_of<float>());
    std::memcpy(embed_in->writeMap<float>(), image_embeddings_.data(),
                image_embeddings_.size() * sizeof(float));

    auto sparse_in = _Input({1, num_tokens, MOBILE_SAM_EMBED_DIM}, NCHW, halide_type_of<float>());
    std::memcpy(sparse_in->writeMap<float>(), sparse.data(), sparse.size() * sizeof(float));

    auto dense_in = _Input({1, MOBILE_SAM_EMBED_DIM, MOBILE_SAM_EMBED_SIZE, MOBILE_SAM_EMBED_SIZE}, NCHW,
                           halide_type_of<float>());
    std::memcpy(dense_in->writeMap<float>(), dense.data(), dense.size() * sizeof(float));

    const auto outputs = impl_->decoder->onForward({embed_in, sparse_in, dense_in});
    if (outputs.size() < 2)
        return -4;

    std::vector<float> iou_pred;
    std::vector<float> low_masks;
    if (!copy_varp_nchw(outputs[0], iou_pred) || !copy_varp_nchw(outputs[1], low_masks))
        return -5;

    return postprocess_mask(iou_pred, low_masks, result);
}

int PersonMobileSam::postprocess_mask(const std::vector<float> &iou_pred, const std::vector<float> &low_masks,
                                      MobileSamResult &result) const
{
    if ((int)iou_pred.size() < MOBILE_SAM_NUM_MASKS)
        return -1;

    const int best = argmax4(iou_pred.data());
    const int low_h = MOBILE_SAM_LOW_MASK_SIZE;
    const int low_w = MOBILE_SAM_LOW_MASK_SIZE;
    const int plane = low_h * low_w;
    if ((int)low_masks.size() < MOBILE_SAM_NUM_MASKS * plane)
        return -2;

    const float *low = low_masks.data() + best * plane;

    std::vector<float> mask_img(MOBILE_SAM_IMG_SIZE * MOBILE_SAM_IMG_SIZE);
    resize_mask_bilinear(low, low_h, low_w, mask_img.data(), MOBILE_SAM_IMG_SIZE, MOBILE_SAM_IMG_SIZE);

    std::vector<float> mask_unpad(input_h_ * input_w_);
    for (int y = 0; y < input_h_; y++)
        std::memcpy(mask_unpad.data() + y * input_w_, mask_img.data() + y * MOBILE_SAM_IMG_SIZE,
                    sizeof(float) * input_w_);

    std::vector<float> mask_orig(orig_h_ * orig_w_);
    resize_mask_bilinear(mask_unpad.data(), input_h_, input_w_, mask_orig.data(), orig_h_, orig_w_);

    result.mask.create(orig_h_, orig_w_, CV_8UC1);
    for (int i = 0; i < orig_h_ * orig_w_; i++)
        result.mask.data[i] = mask_orig[i] > 0.f ? 255 : 0;
    result.score = iou_pred[best];
    result.mask_index = best;
    return 0;
}

int PersonMobileSam::draw(cv::Mat &bgr, const MobileSamResult &result, const cv::Scalar &color)
{
    if (bgr.empty() || result.mask.empty())
        return -1;
    if (result.mask.size() != bgr.size())
        return -2;

    const float alpha = 0.5f;
    for (int y = 0; y < bgr.rows; y++)
    {
        uchar *img = bgr.ptr<uchar>(y);
        const uchar *msk = result.mask.ptr<uchar>(y);
        for (int x = 0; x < bgr.cols; x++)
        {
            if (!msk[x])
                continue;
            const int off = x * 3;
            const auto clamp_u8 = [](double v) -> uchar {
                if (v < 0.0)
                    return 0;
                if (v > 255.0)
                    return 255;
                return (uchar)v;
            };
            img[off + 0] = clamp_u8(color[0] * (1 - alpha) + img[off + 0] * alpha);
            img[off + 1] = clamp_u8(color[1] * (1 - alpha) + img[off + 1] * alpha);
            img[off + 2] = clamp_u8(color[2] * (1 - alpha) + img[off + 2] * alpha);
        }
    }
    return 0;
}
