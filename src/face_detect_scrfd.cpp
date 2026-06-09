#include "face_detect_scrfd.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace {

struct FaceProposal
{
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    float kps[SCRFD_NUM_KPS][2];
};

static inline float intersectionArea(const FaceProposal &a, const FaceProposal &b)
{
    const float xx1 = std::max(a.x1, b.x1);
    const float yy1 = std::max(a.y1, b.y1);
    const float xx2 = std::min(a.x2, b.x2);
    const float yy2 = std::min(a.y2, b.y2);
    const float w = std::max(0.f, xx2 - xx1);
    const float h = std::max(0.f, yy2 - yy1);
    return w * h;
}

static void qsortDescentInplace(std::vector<FaceProposal> &objs, int left, int right)
{
    int i = left;
    int j = right;
    const float pivot = objs[(left + right) / 2].score;

    while (i <= j)
    {
        while (objs[i].score > pivot)
            ++i;
        while (objs[j].score < pivot)
            --j;
        if (i <= j)
        {
            std::swap(objs[i], objs[j]);
            ++i;
            --j;
        }
    }

#pragma omp parallel sections
    {
#pragma omp section
        {
            if (left < j)
                qsortDescentInplace(objs, left, j);
        }
#pragma omp section
        {
            if (i < right)
                qsortDescentInplace(objs, i, right);
        }
    }
}

static void qsortDescentInplace(std::vector<FaceProposal> &objs)
{
    if (objs.empty())
        return;
    qsortDescentInplace(objs, 0, static_cast<int>(objs.size()) - 1);
}

static void nmsSortedBboxes(const std::vector<FaceProposal> &proposals, std::vector<int> &picked,
                            float nms_threshold)
{
    picked.clear();
    const int n = static_cast<int>(proposals.size());
    std::vector<float> areas(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
    {
        const float w = proposals[static_cast<size_t>(i)].x2 - proposals[static_cast<size_t>(i)].x1;
        const float h = proposals[static_cast<size_t>(i)].y2 - proposals[static_cast<size_t>(i)].y1;
        areas[static_cast<size_t>(i)] = std::max(0.f, w) * std::max(0.f, h);
    }

    for (int i = 0; i < n; ++i)
    {
        const FaceProposal &a = proposals[static_cast<size_t>(i)];
        int keep = 1;
        for (int idx : picked)
        {
            const FaceProposal &b = proposals[static_cast<size_t>(idx)];
            const float inter = intersectionArea(a, b);
            const float uni = areas[static_cast<size_t>(i)] + areas[static_cast<size_t>(idx)] - inter;
            if (uni > 0.f && inter / uni > nms_threshold)
            {
                keep = 0;
                break;
            }
        }
        if (keep)
            picked.push_back(i);
    }
}

/** insightface SCRFD：网格中心 + distance2bbox / distance2kps */
static void generateProposalsInsightface(const ncnn::Mat &score_blob, const ncnn::Mat &bbox_blob,
                                         const ncnn::Mat &kps_blob, int feat_stride, int feat_w,
                                         int feat_h, float prob_threshold,
                                         std::vector<FaceProposal> &faceobjects)
{
    const int num_anchors = 2;
    const int kps_dim = SCRFD_NUM_KPS * 2;
    const float *score_ptr = score_blob;

    for (int i = 0; i < feat_h; ++i)
    {
        for (int j = 0; j < feat_w; ++j)
        {
            const float cx = static_cast<float>(j * feat_stride);
            const float cy = static_cast<float>(i * feat_stride);
            const int spatial_idx = i * feat_w + j;

            for (int q = 0; q < num_anchors; ++q)
            {
                const int index = spatial_idx * num_anchors + q;
                const float prob = score_ptr[index];
                if (prob < prob_threshold)
                    continue;

                const float dl = bbox_blob.channel(q * 4 + 0)[spatial_idx] * feat_stride;
                const float dt = bbox_blob.channel(q * 4 + 1)[spatial_idx] * feat_stride;
                const float dr = bbox_blob.channel(q * 4 + 2)[spatial_idx] * feat_stride;
                const float db = bbox_blob.channel(q * 4 + 3)[spatial_idx] * feat_stride;

                FaceProposal obj{};
                obj.x1 = cx - dl;
                obj.y1 = cy - dt;
                obj.x2 = cx + dr;
                obj.y2 = cy + db;
                obj.score = prob;

                const int kps_base = q * kps_dim;
                for (int k = 0; k < SCRFD_NUM_KPS; ++k)
                {
                    const float dx = kps_blob.channel(kps_base + k * 2 + 0)[spatial_idx] * feat_stride;
                    const float dy = kps_blob.channel(kps_base + k * 2 + 1)[spatial_idx] * feat_stride;
                    obj.kps[k][0] = cx + dx;
                    obj.kps[k][1] = cy + dy;
                }

                faceobjects.push_back(obj);
            }
        }
    }
}

static void mapToOriginal(std::vector<FaceProposal> &proposals, float det_scale, int width,
                          int height)
{
    const float inv_scale = 1.f / det_scale;
    for (auto &obj : proposals)
    {
        obj.x1 *= inv_scale;
        obj.y1 *= inv_scale;
        obj.x2 *= inv_scale;
        obj.y2 *= inv_scale;

        for (int k = 0; k < SCRFD_NUM_KPS; ++k)
        {
            obj.kps[k][0] *= inv_scale;
            obj.kps[k][1] *= inv_scale;
        }

        obj.x1 = std::max(std::min(obj.x1, static_cast<float>(width - 1)), 0.f);
        obj.y1 = std::max(std::min(obj.y1, static_cast<float>(height - 1)), 0.f);
        obj.x2 = std::max(std::min(obj.x2, static_cast<float>(width - 1)), 0.f);
        obj.y2 = std::max(std::min(obj.y2, static_cast<float>(height - 1)), 0.f);

        for (int k = 0; k < SCRFD_NUM_KPS; ++k)
        {
            obj.kps[k][0] = std::max(std::min(obj.kps[k][0], static_cast<float>(width - 1)), 0.f);
            obj.kps[k][1] = std::max(std::min(obj.kps[k][1], static_cast<float>(height - 1)), 0.f);
        }
    }
}

} // namespace

FaceDetectScrfd::FaceDetectScrfd() = default;

FaceDetectScrfd::~FaceDetectScrfd() { net.clear(); }

int FaceDetectScrfd::loadModel(const char *paramPath, const char *binPath, bool useGPU)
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

int FaceDetectScrfd::detection(const cv::Mat &srcImg, std::vector<ScrfdFaceBox> &dstBoxes,
                               float score_threshold, float nms_threshold)
{
    dstBoxes.clear();
    if (srcImg.empty())
        return -1;

    const int width = srcImg.cols;
    const int height = srcImg.rows;
    const int target_size = 640;

    const float im_ratio = static_cast<float>(height) / width;
    const float model_ratio = 1.f;

    int new_width = 0;
    int new_height = 0;
    if (im_ratio > model_ratio)
    {
        new_height = target_size;
        new_width = static_cast<int>(new_height / im_ratio);
    }
    else
    {
        new_width = target_size;
        new_height = static_cast<int>(new_width * im_ratio);
    }

    const float det_scale = static_cast<float>(new_height) / height;

    // insightface SCRFD：固定 640x640 画布，resize 内容贴左上角（非 32 对齐可变尺寸）
    const int input_w = target_size;
    const int input_h = target_size;

    cv::Mat resized;
    cv::resize(srcImg, resized, cv::Size(new_width, new_height));
    cv::Mat padded = cv::Mat::zeros(input_h, input_w, CV_8UC3);
    resized.copyTo(padded(cv::Rect(0, 0, new_width, new_height)));

    ncnn::Mat in_pad = ncnn::Mat::from_pixels(padded.data, ncnn::Mat::PIXEL_BGR2RGB, input_w,
                                              input_h);

    const float mean_vals[3] = {127.5f, 127.5f, 127.5f};
    const float norm_vals[3] = {1 / 128.f, 1 / 128.f, 1 / 128.f};
    in_pad.substract_mean_normalize(mean_vals, norm_vals);

    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", in_pad);

    std::vector<FaceProposal> proposals;

    struct LevelConfig
    {
        const char *score_name;
        const char *bbox_name;
        const char *kps_name;
        int feat_stride;
    };

    const LevelConfig levels[] = {
        {"out0", "out3", "out6", 8},
        {"out1", "out4", "out7", 16},
        {"out2", "out5", "out8", 32},
    };

    for (const auto &lv : levels)
    {
        ncnn::Mat score_blob;
        ncnn::Mat bbox_blob;
        ncnn::Mat kps_blob;
        ex.extract(lv.score_name, score_blob);
        ex.extract(lv.bbox_name, bbox_blob);
        ex.extract(lv.kps_name, kps_blob);

        const int feat_w = input_w / lv.feat_stride;
        const int feat_h = input_h / lv.feat_stride;

        std::vector<FaceProposal> level_objs;
        generateProposalsInsightface(score_blob, bbox_blob, kps_blob, lv.feat_stride, feat_w, feat_h,
                                     score_threshold, level_objs);
        proposals.insert(proposals.end(), level_objs.begin(), level_objs.end());
    }

    qsortDescentInplace(proposals);

    std::vector<int> picked;
    nmsSortedBboxes(proposals, picked, nms_threshold);

    mapToOriginal(proposals, det_scale, width, height);

    dstBoxes.reserve(picked.size());
    for (int idx : picked)
    {
        const FaceProposal &p = proposals[static_cast<size_t>(idx)];
        ScrfdFaceBox box{};
        box.x1 = p.x1;
        box.y1 = p.y1;
        box.x2 = p.x2;
        box.y2 = p.y2;
        box.score = p.score;
        for (int k = 0; k < SCRFD_NUM_KPS; ++k)
        {
            box.kps[k][0] = p.kps[k][0];
            box.kps[k][1] = p.kps[k][1];
        }
        dstBoxes.push_back(box);
    }
    return 0;
}
