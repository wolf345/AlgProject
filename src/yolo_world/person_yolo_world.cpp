#include "person_yolo_world.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <sys/stat.h>

#include <opencv2/imgproc/imgproc.hpp>

#include "cpu.h"

#ifndef ALG_MODELS_DIR
#define ALG_MODELS_DIR "models"
#endif

namespace {

static inline float intersection_area(const YoloWorldObject &a, const YoloWorldObject &b)
{
    const cv::Rect_<float> inter = a.rect & b.rect;
    return inter.area();
}

static void qsort_descent_inplace(std::vector<YoloWorldObject> &objects, int left, int right)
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

static void qsort_descent_inplace(std::vector<YoloWorldObject> &objects)
{
    if (!objects.empty())
        qsort_descent_inplace(objects, 0, (int)objects.size() - 1);
}

static void nms_sorted_bboxes(const std::vector<YoloWorldObject> &objects, std::vector<int> &picked,
                              float nms_threshold)
{
    picked.clear();
    const int n = (int)objects.size();
    std::vector<float> areas(n);
    for (int i = 0; i < n; i++)
        areas[i] = objects[i].rect.area();

    for (int i = 0; i < n; i++)
    {
        const YoloWorldObject &a = objects[i];
        int keep = 1;
        for (int j = 0; j < (int)picked.size(); j++)
        {
            const YoloWorldObject &b = objects[picked[j]];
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

static inline bool is_channel_major_layout(const ncnn::Mat &m, int out_channels)
{
    return m.h == out_channels && m.w > m.h;
}

static inline int num_anchors(const ncnn::Mat &m, int out_channels)
{
    return is_channel_major_layout(m, out_channels) ? m.w : m.h;
}

static inline float mat_at(const ncnn::Mat &m, int channel, int anchor, int out_channels)
{
    if (is_channel_major_layout(m, out_channels))
        return m.row(channel)[anchor];
    return m.row(anchor)[channel];
}

static void generate_proposals(const ncnn::Mat &out, int num_classes, float prob_threshold,
                               const std::vector<std::string> &class_names,
                               std::vector<YoloWorldObject> &objects)
{
    const int out_channels = 4 + num_classes;
    if (num_classes <= 0)
        return;
    if (!is_channel_major_layout(out, out_channels) && out.w < out_channels)
        return;
    if (is_channel_major_layout(out, out_channels) && out.h < out_channels)
        return;

    const int n = num_anchors(out, out_channels);
    for (int i = 0; i < n; i++)
    {
        int best_label = 0;
        float best_score = mat_at(out, 4, i, out_channels);
        for (int c = 1; c < num_classes; c++)
        {
            const float score = mat_at(out, 4 + c, i, out_channels);
            if (score > best_score)
            {
                best_score = score;
                best_label = c;
            }
        }
        if (best_score < prob_threshold)
            continue;

        const float cx = mat_at(out, 0, i, out_channels);
        const float cy = mat_at(out, 1, i, out_channels);
        const float bw = mat_at(out, 2, i, out_channels);
        const float bh = mat_at(out, 3, i, out_channels);
        const float x0 = cx - bw * 0.5f;
        const float y0 = cy - bh * 0.5f;

        YoloWorldObject obj;
        obj.rect = cv::Rect_<float>(x0, y0, bw, bh);
        obj.label = best_label;
        obj.score = best_score;
        obj.class_name = (best_label >= 0 && best_label < (int)class_names.size())
                             ? class_names[best_label]
                             : std::string();
        objects.push_back(obj);
    }
}

static bool file_exists(const std::string &path)
{
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static bool ensure_dir(const std::string &path)
{
    struct stat st{};
    if (stat(path.c_str(), &st) == 0)
        return S_ISDIR(st.st_mode);
    return mkdir(path.c_str(), 0755) == 0;
}

} // namespace

PersonYoloWorld::PersonYoloWorld()
{
    target_size = 640;
    num_threads = 4;
    use_gpu = false;
    num_classes_ = 0;
    base_pt_path_ = std::string(ALG_MODELS_DIR) + "/yolo_world/base/yolov8s-worldv2.pt";
    cache_root_ = std::string(ALG_MODELS_DIR) + "/yolo_world/cache";
    fuse_script_path_ = std::string(ALG_MODELS_DIR) + "/yolo_world/fuse_export_ncnn.py";
}

PersonYoloWorld::~PersonYoloWorld() = default;

void PersonYoloWorld::set_target_size(int size)
{
    target_size = size;
}

void PersonYoloWorld::set_num_threads(int threads)
{
    num_threads = threads;
}

void PersonYoloWorld::set_use_gpu(bool gpu)
{
    use_gpu = gpu;
}

std::string PersonYoloWorld::classes_cache_key(const std::vector<std::string> &classes)
{
    std::ostringstream oss;
    for (size_t i = 0; i < classes.size(); i++)
    {
        if (i)
            oss << "|";
        oss << classes[i];
    }
    std::string s = oss.str();
    std::hash<std::string> hasher;
    const size_t h = hasher(s);
    std::ostringstream key;
    key << std::hex << h;
    return key.str();
}

int PersonYoloWorld::fuse_and_load(const std::vector<std::string> &classes)
{
    if (classes.empty())
        return -1;

    const std::string key = classes_cache_key(classes);
    const std::string cache_dir = cache_root_ + "/" + key;
    const std::string param_path = cache_dir + "/model.ncnn.param";
    const std::string bin_path = cache_dir + "/model.ncnn.bin";

    if (!file_exists(param_path) || !file_exists(bin_path))
    {
        if (!file_exists(base_pt_path_))
            return -2;
        if (!file_exists(fuse_script_path_))
            return -3;
        if (!ensure_dir(cache_root_) || !ensure_dir(cache_dir))
            return -4;

        std::ostringstream classes_arg;
        for (size_t i = 0; i < classes.size(); i++)
        {
            if (i)
                classes_arg << ",";
            classes_arg << classes[i];
        }

        std::ostringstream cmd;
        cmd << "python3 \"" << fuse_script_path_ << "\""
            << " --pt \"" << base_pt_path_ << "\""
            << " --classes \"" << classes_arg.str() << "\""
            << " --output-dir \"" << cache_dir << "\""
            << " --imgsz " << target_size
            << " > \"" << cache_dir << "/fuse.log\" 2>&1";

        const int ret = std::system(cmd.str().c_str());
        if (ret != 0 || !file_exists(param_path) || !file_exists(bin_path))
            return -5;
    }

    net.clear();
    ncnn::set_cpu_powersave(2);
    ncnn::set_omp_num_threads(num_threads);
    net.opt = ncnn::Option();
#if NCNN_VULKAN
    net.opt.use_vulkan_compute = use_gpu;
#endif
    net.opt.num_threads = num_threads;
    net.opt.use_packing_layout = true;

    if (net.load_param(param_path.c_str()) != 0)
        return -6;
    if (net.load_model(bin_path.c_str()) != 0)
        return -7;

    classes_ = classes;
    num_classes_ = (int)classes.size();
    loaded_cache_key_ = key;
    return 0;
}

int PersonYoloWorld::set_classes(const std::vector<std::string> &classes)
{
    if (classes.empty())
        return -1;

    const std::string key = classes_cache_key(classes);
    if (key == loaded_cache_key_ && num_classes_ == (int)classes.size())
        return 0;

    return fuse_and_load(classes);
}

int PersonYoloWorld::ensure_model_loaded()
{
    if (num_classes_ > 0 && !loaded_cache_key_.empty())
        return 0;
    return -8;
}

int PersonYoloWorld::detect(const cv::Mat &bgr, std::vector<YoloWorldObject> &objects,
                            float score_threshold, float nms_threshold)
{
    objects.clear();
    if (bgr.empty())
        return -3;
    if (ensure_model_loaded() != 0)
        return -8;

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

    std::vector<YoloWorldObject> proposals;
    generate_proposals(out, num_classes_, score_threshold, classes_, proposals);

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

        x0 = std::max(std::min(x0, (float)(img_w - 1)), 0.f);
        y0 = std::max(std::min(y0, (float)(img_h - 1)), 0.f);
        x1 = std::max(std::min(x1, (float)(img_w - 1)), 0.f);
        y1 = std::max(std::min(y1, (float)(img_h - 1)), 0.f);

        objects[i].rect = cv::Rect_<float>(x0, y0, x1 - x0, y1 - y0);
    }

    std::sort(objects.begin(), objects.end(),
              [](const YoloWorldObject &a, const YoloWorldObject &b) {
                  return a.rect.area() > b.rect.area();
              });

    return 0;
}

int PersonYoloWorld::draw(cv::Mat &bgr, const std::vector<YoloWorldObject> &objects)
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

        char label[128];
        if (!obj.class_name.empty())
            std::snprintf(label, sizeof(label), "%s %.1f%%", obj.class_name.c_str(), obj.score * 100.f);
        else
            std::snprintf(label, sizeof(label), "%d %.1f%%", obj.label, obj.score * 100.f);

        int baseline = 0;
        const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        int ty = std::max(y1 - 4, ts.height + 4);
        cv::rectangle(bgr, cv::Point(x1, ty - ts.height - 4),
                      cv::Point(x1 + ts.width + 4, ty + baseline), cv::Scalar(0, 255, 0), cv::FILLED);
        cv::putText(bgr, label, cv::Point(x1 + 2, ty), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 0, 0), 1);
    }
    return 0;
}
