#include "person_detect_nanodet.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {

inline float fastExp(float x)
{
    union {
        uint32_t i;
        float f;
    } v{};
    v.i = (1 << 23) * (1.4426950409f * x + 126.93490512f);
    return v.f;
}

template <typename Tp>
int activationFunctionSoftmax(const Tp *src, Tp *dst, int length)
{
    const Tp alpha = *std::max_element(src, src + length);
    Tp denominator{0};

    for (int i = 0; i < length; ++i)
    {
        dst[i] = fastExp(src[i] - alpha);
        denominator += dst[i];
    }

    for (int i = 0; i < length; ++i)
        dst[i] /= denominator;

    return 0;
}

void generateGridCenterPriors(int inputHeight, int inputWidth, const std::vector<int> &strides,
                              std::vector<CenterPrior> &centerPriors)
{
    for (size_t i = 0; i < strides.size(); i++)
    {
        int stride = strides[i];
        int featW = static_cast<int>(std::ceil(static_cast<float>(inputWidth) / stride));
        int featH = static_cast<int>(std::ceil(static_cast<float>(inputHeight) / stride));
        for (int y = 0; y < featH; y++)
        {
            for (int x = 0; x < featW; x++)
            {
                CenterPrior ct{};
                ct.x = x;
                ct.y = y;
                ct.stride = stride;
                centerPriors.push_back(ct);
            }
        }
    }
}

struct EffectRoi
{
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

int resizeUniform(const cv::Mat &src, cv::Mat &dst, cv::Size dstSize, EffectRoi &effectArea)
{
    int w = src.cols;
    int h = src.rows;
    int dstW = dstSize.width;
    int dstH = dstSize.height;

    dst = cv::Mat(cv::Size(dstW, dstH), CV_8UC3, cv::Scalar(0));

    float ratioSrc = w * 1.0f / h;
    float ratioDst = dstW * 1.0f / dstH;

    int tmpW = 0;
    int tmpH = 0;
    if (ratioSrc > ratioDst)
    {
        tmpW = dstW;
        tmpH = static_cast<int>(std::floor((dstW * 1.0f / w) * h));
    }
    else if (ratioSrc < ratioDst)
    {
        tmpH = dstH;
        tmpW = static_cast<int>(std::floor((dstH * 1.0f / h) * w));
    }
    else
    {
        cv::resize(src, dst, dstSize);
        effectArea.x = 0;
        effectArea.y = 0;
        effectArea.width = dstW;
        effectArea.height = dstH;
        return 0;
    }

    cv::Mat tmp;
    cv::resize(src, tmp, cv::Size(tmpW, tmpH));

    if (tmpW != dstW)
    {
        int indexW = static_cast<int>(std::floor((dstW - tmpW) / 2.0));
        for (int i = 0; i < dstH; i++)
            memcpy(dst.data + i * dstW * 3 + indexW * 3, tmp.data + i * tmpW * 3, tmpW * 3);
        effectArea.x = indexW;
        effectArea.y = 0;
        effectArea.width = tmpW;
        effectArea.height = tmpH;
    }
    else if (tmpH != dstH)
    {
        int indexH = static_cast<int>(std::floor((dstH - tmpH) / 2.0));
        memcpy(dst.data + indexH * dstW * 3, tmp.data, tmpW * tmpH * 3);
        effectArea.x = 0;
        effectArea.y = indexH;
        effectArea.width = tmpW;
        effectArea.height = tmpH;
    }

    return 0;
}

void mapBoxesToSource(std::vector<NanoDetBox> &boxes, const EffectRoi &effectRoi, int srcW, int srcH)
{
    if (effectRoi.width <= 0 || effectRoi.height <= 0)
        return;

    float widthRatio = static_cast<float>(srcW) / static_cast<float>(effectRoi.width);
    float heightRatio = static_cast<float>(srcH) / static_cast<float>(effectRoi.height);

    for (auto &box : boxes)
    {
        box.x1 = (box.x1 - effectRoi.x) * widthRatio;
        box.y1 = (box.y1 - effectRoi.y) * heightRatio;
        box.x2 = (box.x2 - effectRoi.x) * widthRatio;
        box.y2 = (box.y2 - effectRoi.y) * heightRatio;

        box.x1 = std::max(0.f, std::min(box.x1, static_cast<float>(srcW - 1)));
        box.y1 = std::max(0.f, std::min(box.y1, static_cast<float>(srcH - 1)));
        box.x2 = std::max(0.f, std::min(box.x2, static_cast<float>(srcW - 1)));
        box.y2 = std::max(0.f, std::min(box.y2, static_cast<float>(srcH - 1)));
    }
}

} // namespace

PersonDetectNanodet::PersonDetectNanodet()
{
    printf("Create PersonDetectNanodet Detector...\n");
}

PersonDetectNanodet::~PersonDetectNanodet()
{
    printf("Destroy PersonDetectNanodet Detector...\n");
}

int PersonDetectNanodet::loadModel(const char *paramPath, const char *binPath, bool useGPU)
{
    printf("Ncnn model init:\n%s\n%s\n", paramPath, binPath);

#if NCNN_VULKAN
    hasGPU = ncnn::get_gpu_count() > 0;
#else
    hasGPU = false;
#endif

    net.opt.use_vulkan_compute = hasGPU && useGPU;
    net.opt.use_fp16_arithmetic = true;
    net.opt.num_threads = numThreads;
    if (net.load_param(paramPath) != 0)
        return -1;
    if (net.load_model(binPath) != 0)
        return -1;

    printf("Ncnn model init success...\n");
    return 0;
}

void PersonDetectNanodet::preprocess(cv::Mat &image, ncnn::Mat &in)
{
    in = ncnn::Mat::from_pixels(image.data, ncnn::Mat::PIXEL_BGR, image.cols, image.rows);

    const float meanVals[3] = {103.53f, 116.28f, 123.675f};
    const float normVals[3] = {0.017429f, 0.017507f, 0.017125f};
    in.substract_mean_normalize(meanVals, normVals);
}

std::vector<NanoDetBox> PersonDetectNanodet::detectOnLetterbox(cv::Mat image, float scoreThreshold,
                                                               float nmsThreshold)
{
    ncnn::Mat input;
    preprocess(image, input);

    auto ex = net.create_extractor();
    ex.set_light_mode(false);
#if NCNN_VULKAN
    ex.set_vulkan_compute(hasGPU);
#endif
    ex.input("in0", input);

    std::vector<std::vector<NanoDetBox>> results;
    results.resize(static_cast<size_t>(numClass));

    ncnn::Mat out;
    ex.extract("out0", out);

    std::vector<CenterPrior> centerPriors;
    generateGridCenterPriors(inputHeight, inputWidth, strides, centerPriors);
    decodeInfer(out, centerPriors, scoreThreshold, results);

    std::vector<NanoDetBox> dets;
    for (auto &clsBoxes : results)
    {
        nms(clsBoxes, nmsThreshold);
        for (const auto &box : clsBoxes)
            dets.push_back(box);
    }
    return dets;
}

void PersonDetectNanodet::decodeInfer(ncnn::Mat &feats, std::vector<CenterPrior> &centerPriors,
                                      float threshold, std::vector<std::vector<NanoDetBox>> &results)
{
    const int numPoints = static_cast<int>(centerPriors.size());
    const int numChannels = numClass + 4 * (regMax + 1);
    // pnnx 导出的 out0 常为 w=锚点数、h=通道；旧版 COCO 模型多为 w=通道、h=锚点数
    const bool channelMajor = feats.h == numChannels && feats.w >= numPoints;

    auto featAt = [&](int ch, int pt) -> float {
        return channelMajor ? feats.row(ch)[pt] : feats.row(pt)[ch];
    };

    for (int idx = 0; idx < numPoints; idx++)
    {
        const int ctX = centerPriors[idx].x;
        const int ctY = centerPriors[idx].y;
        const int stride = centerPriors[idx].stride;

        float score = 0;
        int curLabel = 0;
        for (int label = 0; label < numClass; label++)
        {
            const float s = featAt(label, idx);
            if (s > score)
            {
                score = s;
                curLabel = label;
            }
        }
        if (score > threshold)
        {
            results[curLabel].push_back(
                disPred2Bbox(feats, channelMajor, idx, curLabel, score, ctX, ctY, stride));
        }
    }
}

NanoDetBox PersonDetectNanodet::disPred2Bbox(const ncnn::Mat &feats, bool channelMajor, int ptIdx,
                                             int label, float score, int x, int y, int stride)
{
    auto featAt = [&](int ch) -> float {
        return channelMajor ? feats.row(ch)[ptIdx] : feats.row(ptIdx)[ch];
    };

    float ctX = x * stride;
    float ctY = y * stride;
    std::vector<float> disPred(4);
    for (int i = 0; i < 4; i++)
    {
        float dis = 0;
        std::vector<float> raw(regMax + 1);
        std::vector<float> disAfterSm(regMax + 1);
        for (int j = 0; j < regMax + 1; j++)
            raw[j] = featAt(numClass + i * (regMax + 1) + j);
        activationFunctionSoftmax(raw.data(), disAfterSm.data(), regMax + 1);
        for (int j = 0; j < regMax + 1; j++)
            dis += j * disAfterSm[j];
        dis *= stride;
        disPred[i] = dis;
    }

    float xmin = std::max(ctX - disPred[0], 0.f);
    float ymin = std::max(ctY - disPred[1], 0.f);
    float xmax = std::min(ctX + disPred[2], static_cast<float>(inputWidth));
    float ymax = std::min(ctY + disPred[3], static_cast<float>(inputHeight));

    return NanoDetBox{xmin, ymin, xmax, ymax, score, label};
}

void PersonDetectNanodet::nms(std::vector<NanoDetBox> &inputBoxes, float nmsThreshold)
{
    std::sort(inputBoxes.begin(), inputBoxes.end(),
              [](const NanoDetBox &a, const NanoDetBox &b) { return a.score > b.score; });
    std::vector<float> vArea(inputBoxes.size());
    for (size_t i = 0; i < inputBoxes.size(); ++i)
    {
        vArea[i] = (inputBoxes[i].x2 - inputBoxes[i].x1 + 1) * (inputBoxes[i].y2 - inputBoxes[i].y1 + 1);
    }

    for (size_t i = 0; i < inputBoxes.size(); ++i)
    {
        for (size_t j = i + 1; j < inputBoxes.size();)
        {
            float xx1 = std::max(inputBoxes[i].x1, inputBoxes[j].x1);
            float yy1 = std::max(inputBoxes[i].y1, inputBoxes[j].y1);
            float xx2 = std::min(inputBoxes[i].x2, inputBoxes[j].x2);
            float yy2 = std::min(inputBoxes[i].y2, inputBoxes[j].y2);
            float w = std::max(0.f, xx2 - xx1 + 1);
            float h = std::max(0.f, yy2 - yy1 + 1);
            float inter = w * h;
            float ovr = inter / (vArea[i] + vArea[j] - inter);
            if (ovr >= nmsThreshold)
            {
                inputBoxes.erase(inputBoxes.begin() + static_cast<long>(j));
                vArea.erase(vArea.begin() + static_cast<long>(j));
            }
            else
            {
                ++j;
            }
        }
    }
}

int PersonDetectNanodet::detection(const cv::Mat &srcImg, std::vector<NanoDetBox> &dstBoxes,
                                   float scoreThreshold, float nmsThreshold)
{
    dstBoxes.clear();
    if (srcImg.empty())
        return -1;

    EffectRoi effectRoi;
    cv::Mat resizedImg;
    resizeUniform(srcImg, resizedImg, cv::Size(inputWidth, inputHeight), effectRoi);

    dstBoxes = detectOnLetterbox(resizedImg, scoreThreshold, nmsThreshold);
    mapBoxesToSource(dstBoxes, effectRoi, srcImg.cols, srcImg.rows);
    return 0;
}
