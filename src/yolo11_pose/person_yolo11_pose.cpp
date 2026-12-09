#include "person_yolo11_pose.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc/imgproc.hpp>

#include "cpu.h"
#include "layer.h"

namespace {

static inline float intersection_area(const Yolo11PoseObject &a, const Yolo11PoseObject &b)
{
    const cv::Rect_<float> inter = a.rect & b.rect;
    return inter.area();
}

static void qsort_descent_inplace(std::vector<Yolo11PoseObject> &objects, int left, int right)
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

static void qsort_descent_inplace(std::vector<Yolo11PoseObject> &objects)
{
    if (!objects.empty())
        qsort_descent_inplace(objects, 0, (int)objects.size() - 1);
}

static void nms_sorted_bboxes(const std::vector<Yolo11PoseObject> &objects, std::vector<int> &picked,
                              float nms_threshold)
{
    picked.clear();
    const int n = (int)objects.size();
    std::vector<float> areas(n);
    for (int i = 0; i < n; i++)
        areas[i] = objects[i].rect.area();

    for (int i = 0; i < n; i++)
    {
        const Yolo11PoseObject &a = objects[i];
        int keep = 1;
        for (int j = 0; j < (int)picked.size(); j++)
        {
            const Yolo11PoseObject &b = objects[picked[j]];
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

static inline float sigmoid(float x)
{
    return 1.f / (1.f + std::exp(-x));
}

static void generate_proposals(const ncnn::Mat &pred, const ncnn::Mat &pred_points, int stride,
                               int num_grid_x, int num_grid_y, float prob_threshold,
                               std::vector<Yolo11PoseObject> &objects)
{
    const int reg_max_1 = 16;
    const int num_points = pred_points.w / 3;

    for (int y = 0; y < num_grid_y; y++)
    {
        for (int x = 0; x < num_grid_x; x++)
        {
            const int grid_index = y * num_grid_x + x;
            const ncnn::Mat pred_grid = pred.row_range(grid_index, 1);
            const ncnn::Mat pred_points_grid = pred_points.row_range(grid_index, 1).reshape(3, num_points);

            const int label = 0;
            const float score = sigmoid(pred_grid[reg_max_1 * 4]);
            if (score < prob_threshold)
                continue;

            ncnn::Mat pred_bbox = pred_grid.range(0, reg_max_1 * 4).reshape(reg_max_1, 4).clone();
            {
                ncnn::Layer *softmax = ncnn::create_layer("Softmax");
                ncnn::ParamDict pd;
                pd.set(0, 1);
                pd.set(1, 1);
                softmax->load_param(pd);

                ncnn::Option opt;
                opt.num_threads = 1;
                opt.use_packing_layout = false;
                softmax->create_pipeline(opt);
                softmax->forward_inplace(pred_bbox, opt);
                softmax->destroy_pipeline(opt);
                delete softmax;
            }

            float pred_ltrb[4];
            for (int k = 0; k < 4; k++)
            {
                float dis = 0.f;
                const float *dis_after_sm = pred_bbox.row(k);
                for (int l = 0; l < reg_max_1; l++)
                    dis += l * dis_after_sm[l];
                pred_ltrb[k] = dis * stride;
            }

            const float pb_cx = (x + 0.5f) * stride;
            const float pb_cy = (y + 0.5f) * stride;
            const float x0 = pb_cx - pred_ltrb[0];
            const float y0 = pb_cy - pred_ltrb[1];
            const float x1 = pb_cx + pred_ltrb[2];
            const float y1 = pb_cy + pred_ltrb[3];

            Yolo11PoseObject obj;
            obj.rect = cv::Rect_<float>(x0, y0, x1 - x0, y1 - y0);
            obj.label = label;
            obj.score = score;
            for (int k = 0; k < num_points && k < YOLO11_POSE_NUM_JOINTS; k++)
            {
                obj.keypoints[k].x = (x + pred_points_grid.row(k)[0] * 2.f) * stride;
                obj.keypoints[k].y = (y + pred_points_grid.row(k)[1] * 2.f) * stride;
                obj.keypoints[k].prob = sigmoid(pred_points_grid.row(k)[2]);
            }
            objects.push_back(obj);
        }
    }
}

static void generate_proposals(const ncnn::Mat &pred, const ncnn::Mat &pred_points, int padded_w,
                               int padded_h, float prob_threshold, std::vector<Yolo11PoseObject> &objects)
{
    const std::vector<int> strides = {8, 16, 32};
    int pred_row_offset = 0;
    for (const int stride : strides)
    {
        const int num_grid_x = padded_w / stride;
        const int num_grid_y = padded_h / stride;
        const int num_grid = num_grid_x * num_grid_y;

        generate_proposals(pred.row_range(pred_row_offset, num_grid),
                           pred_points.row_range(pred_row_offset, num_grid), stride, num_grid_x,
                           num_grid_y, prob_threshold, objects);
        pred_row_offset += num_grid;
    }
}

static const int kCocoSkeleton[][2] = {
    {0, 1}, {0, 2}, {1, 3}, {2, 4}, {5, 6}, {5, 7}, {7, 9}, {6, 8},
    {8, 10}, {5, 11}, {6, 12}, {11, 12}, {11, 13}, {12, 14}, {13, 15}, {14, 16},
};

} // namespace

PersonYolo11Pose::PersonYolo11Pose()
{
    target_size = 640;
    num_threads = 4;
}

PersonYolo11Pose::~PersonYolo11Pose() = default;

void PersonYolo11Pose::set_target_size(int size)
{
    target_size = size;
}

void PersonYolo11Pose::set_num_threads(int threads)
{
    num_threads = threads;
}

int PersonYolo11Pose::load(const char *parampath, const char *modelpath, bool use_gpu)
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

int PersonYolo11Pose::detect(const cv::Mat &bgr, std::vector<Yolo11PoseObject> &objects,
                             float score_threshold, float nms_threshold)
{
    objects.clear();
    if (bgr.empty())
        return -3;

    const int img_w = bgr.cols;
    const int img_h = bgr.rows;
    const int max_stride = 32;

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

    const int wpad = (w + max_stride - 1) / max_stride * max_stride - w;
    const int hpad = (h + max_stride - 1) / max_stride * max_stride - h;
    ncnn::Mat in_pad;
    ncnn::copy_make_border(in, in_pad, hpad / 2, hpad - hpad / 2, wpad / 2, wpad - wpad / 2,
                           ncnn::BORDER_CONSTANT, 114.f);

    const float norm_vals[3] = {1 / 255.f, 1 / 255.f, 1 / 255.f};
    in_pad.substract_mean_normalize(0, norm_vals);

    ncnn::Extractor ex = net.create_extractor();
    ex.set_light_mode(true);
    ex.input("in0", in_pad);

    ncnn::Mat out;
    ncnn::Mat out_points;
    if (ex.extract("out0", out) != 0)
        return -4;
    if (ex.extract("out1", out_points) != 0)
        return -5;

    std::vector<Yolo11PoseObject> proposals;
    generate_proposals(out, out_points, in_pad.w, in_pad.h, score_threshold, proposals);

    qsort_descent_inplace(proposals);

    std::vector<int> picked;
    nms_sorted_bboxes(proposals, picked, nms_threshold);

    objects.resize(picked.size());
    const int num_points = std::min(out_points.w / 3, YOLO11_POSE_NUM_JOINTS);
    for (size_t i = 0; i < picked.size(); i++)
    {
        objects[i] = proposals[picked[i]];

        float x0 = (objects[i].rect.x - (wpad / 2)) / scale;
        float y0 = (objects[i].rect.y - (hpad / 2)) / scale;
        float x1 = (objects[i].rect.x + objects[i].rect.width - (wpad / 2)) / scale;
        float y1 = (objects[i].rect.y + objects[i].rect.height - (hpad / 2)) / scale;

        for (int j = 0; j < num_points; j++)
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
              [](const Yolo11PoseObject &a, const Yolo11PoseObject &b) {
                  return a.rect.area() > b.rect.area();
              });

    return 0;
}

int PersonYolo11Pose::draw(cv::Mat &bgr, const std::vector<Yolo11PoseObject> &objects)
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
            const Yolo11PoseKeypoint &pa = obj.keypoints[sk[0]];
            const Yolo11PoseKeypoint &pb = obj.keypoints[sk[1]];
            if (pa.prob < 0.2f || pb.prob < 0.2f)
                continue;
            cv::line(bgr, cv::Point((int)pa.x, (int)pa.y), cv::Point((int)pb.x, (int)pb.y),
                     cv::Scalar(255, 128, 0), 2, cv::LINE_AA);
        }

        for (int j = 0; j < YOLO11_POSE_NUM_JOINTS; j++)
        {
            if (obj.keypoints[j].prob < 0.2f)
                continue;
            cv::circle(bgr, cv::Point((int)obj.keypoints[j].x, (int)obj.keypoints[j].y), 3,
                       cv::Scalar(0, 255, 255), -1, cv::LINE_AA);
        }
    }
    return 0;
}
