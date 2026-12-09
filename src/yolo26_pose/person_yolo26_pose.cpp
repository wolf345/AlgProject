#include "person_yolo26_pose.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc/imgproc.hpp>

#include "cpu.h"

namespace {

static inline float intersection_area(const Yolo26PoseObject &a, const Yolo26PoseObject &b)
{
    const cv::Rect_<float> inter = a.rect & b.rect;
    return inter.area();
}

static void qsort_descent_inplace(std::vector<Yolo26PoseObject> &objects, int left, int right)
{
    int i = left;
    int j = right;
    const float pivot = objects[(left + right) / 2].score;

    while (i <= j)
    {
        while (objects[i].score > pivot)
            i++;
        while (objects[j].score < pivot)
            j--;
        if (i <= j)
        {
            std::swap(objects[i], objects[j]);
            i++;
            j--;
        }
    }

    if (left < j)
        qsort_descent_inplace(objects, left, j);
    if (i < right)
        qsort_descent_inplace(objects, i, right);
}

static void qsort_descent_inplace(std::vector<Yolo26PoseObject> &objects)
{
    if (!objects.empty())
        qsort_descent_inplace(objects, 0, (int)objects.size() - 1);
}

static void nms_sorted_bboxes(const std::vector<Yolo26PoseObject> &objects, std::vector<int> &picked,
                              float nms_threshold)
{
    picked.clear();
    const int n = (int)objects.size();
    std::vector<float> areas(n);
    for (int i = 0; i < n; i++)
        areas[i] = objects[i].rect.area();

    for (int i = 0; i < n; i++)
    {
        const Yolo26PoseObject &a = objects[i];
        int keep = 1;
        for (int j = 0; j < (int)picked.size(); j++)
        {
            const Yolo26PoseObject &b = objects[picked[j]];
            if (a.label != b.label)
                continue;
            const float inter_area = intersection_area(a, b);
            const float union_area = areas[i] + areas[picked[j]] - inter_area;
            if (union_area > 0.f && inter_area / union_area > nms_threshold)
                keep = 0;
        }
        if (keep)
            picked.push_back(i);
    }
}

static inline bool is_channel_major_layout(const ncnn::Mat &m)
{
    return m.h == YOLO26_POSE_OUT_CHANNELS && m.w > m.h;
}

static inline int num_anchors(const ncnn::Mat &m)
{
    return is_channel_major_layout(m) ? m.w : m.h;
}

static inline float mat_at(const ncnn::Mat &m, int channel, int anchor)
{
    if (is_channel_major_layout(m))
        return m.row(channel)[anchor];
    return m.row(anchor)[channel];
}

static void generate_proposals(const ncnn::Mat &out, float prob_threshold,
                             std::vector<Yolo26PoseObject> &objects)
{
    if (!is_channel_major_layout(out) && out.w < YOLO26_POSE_OUT_CHANNELS)
        return;
    if (is_channel_major_layout(out) && out.h < YOLO26_POSE_OUT_CHANNELS)
        return;

    const int n = num_anchors(out);
    for (int i = 0; i < n; i++)
    {
        const float score = mat_at(out, 4, i);
        if (score < prob_threshold)
            continue;

        const float cx = mat_at(out, 0, i);
        const float cy = mat_at(out, 1, i);
        const float bw = mat_at(out, 2, i);
        const float bh = mat_at(out, 3, i);
        const float x0 = cx - bw * 0.5f;
        const float y0 = cy - bh * 0.5f;

        Yolo26PoseObject obj;
        obj.rect = cv::Rect_<float>(x0, y0, bw, bh);
        obj.label = 0;
        obj.score = score;
        for (int k = 0; k < YOLO26_POSE_NUM_JOINTS; k++)
        {
            const int base = 5 + k * 3;
            obj.keypoints[k].x = mat_at(out, base + 0, i);
            obj.keypoints[k].y = mat_at(out, base + 1, i);
            obj.keypoints[k].prob = mat_at(out, base + 2, i);
        }
        objects.push_back(obj);
    }
}

static const int kCocoSkeleton[][2] = {
    {0, 1}, {0, 2}, {1, 3}, {2, 4}, {5, 6}, {5, 7}, {7, 9}, {6, 8},
    {8, 10}, {5, 11}, {6, 12}, {11, 12}, {11, 13}, {12, 14}, {13, 15}, {14, 16},
};

} // namespace

PersonYolo26Pose::PersonYolo26Pose()
{
    target_size = 640;
    num_threads = 4;
}

PersonYolo26Pose::~PersonYolo26Pose() = default;

void PersonYolo26Pose::set_target_size(int size)
{
    target_size = size;
}

void PersonYolo26Pose::set_num_threads(int threads)
{
    num_threads = threads;
}

int PersonYolo26Pose::load(const char *parampath, const char *modelpath, bool use_gpu)
{
    net.clear();
    ncnn::set_cpu_powersave(2);
    ncnn::set_omp_num_threads(num_threads);
    net.opt = ncnn::Option();
#if NCNN_VULKAN
    net.opt.use_vulkan_compute = use_gpu;
#endif
    net.opt.num_threads = num_threads;
    net.opt.use_packing_layout = true;

    if (net.load_param(parampath) != 0)
        return -1;
    if (net.load_model(modelpath) != 0)
        return -2;
    return 0;
}

int PersonYolo26Pose::detect(const cv::Mat &bgr, std::vector<Yolo26PoseObject> &objects,
                             float score_threshold, float nms_threshold)
{
    objects.clear();
    if (bgr.empty())
        return -3;

    const int img_w = bgr.cols;
    const int img_h = bgr.rows;

    int w = img_w;
    int h = img_h;
    float scale = 1.f;
    if (w > h)
    {
        scale = (float)target_size / w;
        w = target_size;
        h = (int)std::round(img_h * scale);
    }
    else
    {
        scale = (float)target_size / h;
        h = target_size;
        w = (int)std::round(img_w * scale);
    }

    ncnn::Mat in = ncnn::Mat::from_pixels_resize(bgr.data, ncnn::Mat::PIXEL_BGR2RGB, img_w, img_h, w, h);

    // YOLO26 官方 NCNN 模型固定 square input（默认 640x640），需补成正方形
    const int wpad = target_size - w;
    const int hpad = target_size - h;
    ncnn::Mat in_pad;
    ncnn::copy_make_border(in, in_pad, hpad / 2, hpad - hpad / 2, wpad / 2, wpad - wpad / 2,
                           ncnn::BORDER_CONSTANT, 114.f);

    const float norm_vals[3] = {1 / 255.f, 1 / 255.f, 1 / 255.f};
    in_pad.substract_mean_normalize(0, norm_vals);

    ncnn::Extractor ex = net.create_extractor();
    ex.set_light_mode(true);
    ex.input("in0", in_pad);

    ncnn::Mat out;
    if (ex.extract("out0", out) != 0)
        return -4;

    std::vector<Yolo26PoseObject> proposals;
    generate_proposals(out, score_threshold, proposals);

    qsort_descent_inplace(proposals);

    std::vector<int> picked;
    nms_sorted_bboxes(proposals, picked, nms_threshold);

    objects.resize(picked.size());
    for (size_t i = 0; i < picked.size(); i++)
    {
        objects[i] = proposals[picked[i]];

        float x0 = (objects[i].rect.x - (wpad / 2)) / scale;
        float y0 = (objects[i].rect.y - (hpad / 2)) / scale;
        float x1 = (objects[i].rect.x + objects[i].rect.width - (wpad / 2)) / scale;
        float y1 = (objects[i].rect.y + objects[i].rect.height - (hpad / 2)) / scale;

        for (int j = 0; j < YOLO26_POSE_NUM_JOINTS; j++)
        {
            objects[i].keypoints[j].x = (objects[i].keypoints[j].x - (wpad / 2)) / scale;
            objects[i].keypoints[j].y = (objects[i].keypoints[j].y - (hpad / 2)) / scale;
        }

        x0 = std::max(std::min(x0, (float)(img_w - 1)), 0.f);
        y0 = std::max(std::min(y0, (float)(img_h - 1)), 0.f);
        x1 = std::max(std::min(x1, (float)(img_w - 1)), 0.f);
        y1 = std::max(std::min(y1, (float)(img_h - 1)), 0.f);

        objects[i].rect = cv::Rect_<float>(x0, y0, x1 - x0, y1 - y0);
    }

    std::sort(objects.begin(), objects.end(),
              [](const Yolo26PoseObject &a, const Yolo26PoseObject &b) {
                  return a.rect.area() > b.rect.area();
              });

    return 0;
}

int PersonYolo26Pose::draw(cv::Mat &bgr, const std::vector<Yolo26PoseObject> &objects)
{
    if (bgr.empty())
        return -1;

    for (const auto &obj : objects)
    {
        const int x1 = (int)obj.rect.x;
        const int y1 = (int)obj.rect.y;
        const int x2 = (int)(obj.rect.x + obj.rect.width);
        const int y2 = (int)(obj.rect.y + obj.rect.height);
        cv::rectangle(bgr, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 255, 0), 2);

        char label[64];
        std::snprintf(label, sizeof(label), "person %.1f%%", obj.score * 100.f);
        int baseline = 0;
        const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        int tx = x1;
        int ty = std::max(y1 - 4, ts.height + 4);
        cv::rectangle(bgr, cv::Point(tx, ty - ts.height - 4),
                      cv::Point(tx + ts.width + 4, ty + baseline), cv::Scalar(0, 255, 0), cv::FILLED);
        cv::putText(bgr, label, cv::Point(tx + 2, ty), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 0, 0), 1);

        for (const auto &sk : kCocoSkeleton)
        {
            const Yolo26PoseKeypoint &pa = obj.keypoints[sk[0]];
            const Yolo26PoseKeypoint &pb = obj.keypoints[sk[1]];
            if (pa.prob < 0.2f || pb.prob < 0.2f)
                continue;
            cv::line(bgr, cv::Point((int)pa.x, (int)pa.y), cv::Point((int)pb.x, (int)pb.y),
                     cv::Scalar(255, 128, 0), 2, cv::LINE_AA);
        }

        for (int j = 0; j < YOLO26_POSE_NUM_JOINTS; j++)
        {
            if (obj.keypoints[j].prob < 0.2f)
                continue;
            cv::circle(bgr, cv::Point((int)obj.keypoints[j].x, (int)obj.keypoints[j].y), 3,
                       cv::Scalar(0, 255, 255), -1, cv::LINE_AA);
        }
    }
    return 0;
}
