#include "paddle_person_attr.h"

namespace {

float atIndex(const ncnn::Mat &blob, int index)
{
    if (blob.dims == 1)
        return blob[index];
    if (blob.dims == 2 && blob.h >= 1 && blob.w > index)
        return blob.row(0)[index];
    if (blob.c > index && blob.h >= 1 && blob.w >= 1)
        return blob.channel(index)[0];
    return blob[index];
}

} // namespace

PaddlePersonAttr::PaddlePersonAttr() = default;

PaddlePersonAttr::~PaddlePersonAttr() { net.clear(); }

int PaddlePersonAttr::loadModel(const char *paramPath, const char *binPath, bool useGPU)
{
    net.clear();
    hasGPU = useGPU;
    net.opt.use_vulkan_compute = useGPU;
    net.opt.num_threads = numThreads;
    if (net.load_param(paramPath) != 0)
        return -1;
    if (net.load_model(binPath) != 0)
        return -1;
    return 0;
}

int PaddlePersonAttr::predict(const cv::Mat &personBgr, PaddlePersonAttrResult &result)
{
    result = PaddlePersonAttrResult{};
    if (personBgr.empty() || personBgr.cols < 2 || personBgr.rows < 2)
        return -1;

    cv::Mat resized;
    cv::resize(personBgr, resized, cv::Size(PADDLE_PERSON_ATTR_INPUT_W, PADDLE_PERSON_ATTR_INPUT_H), 0, 0,
               cv::INTER_LINEAR);

    ncnn::Mat in = ncnn::Mat::from_pixels(resized.data, ncnn::Mat::PIXEL_BGR2RGB, PADDLE_PERSON_ATTR_INPUT_W,
                                          PADDLE_PERSON_ATTR_INPUT_H);
    // (pixel / 255 - mean) / std
    const float mean_vals[3] = {0.485f * 255.f, 0.456f * 255.f, 0.406f * 255.f};
    const float norm_vals[3] = {1.f / (0.229f * 255.f), 1.f / (0.224f * 255.f), 1.f / (0.225f * 255.f)};
    in.substract_mean_normalize(mean_vals, norm_vals);

    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", in);

    ncnn::Mat out;
    if (ex.extract("out0", out) != 0)
        return -1;
    const int count = out.w * out.h * out.c;
    if (count < PADDLE_PERSON_ATTR_NUM)
        return -1;

    for (int i = 0; i < PADDLE_PERSON_ATTR_NUM; ++i)
        result.prob[i] = atIndex(out, i);
    result.valid = true;
    return 0;
}
