#include "hand_landmarker.h"

#include "hand_landmark_detect.h"

#include <algorithm>
#include <cmath>
#include <list>

#include <cpu.h>
#include <gpu.h>

namespace {

struct Anchor
{
    float x_center = 0.f;
    float y_center = 0.f;
    float w = 0.f;
    float h = 0.f;
};

struct AnchorsParams
{
    int input_size_width = 192;
    int input_size_height = 192;
    float min_scale = 0.1484375f;
    float max_scale = 0.75f;
    float anchor_offset_x = 0.5f;
    float anchor_offset_y = 0.5f;
    std::vector<int> strides;
    std::vector<float> aspect_ratios;
};

struct DetectRegion
{
    float score = 0.f;
    cv::Point2f topleft;
    cv::Point2f btmright;
    cv::Point2f landmarks[7];
    float rotation = 0.f;
};

struct PalmObject
{
    float score = 0.f;
    cv::Point2f landmarks[7];
    float rotation = 0.f;
    float hand_cx = 0.f;
    float hand_cy = 0.f;
    float hand_w = 0.f;
    float hand_h = 0.f;
    cv::Point2f hand_pos[4];
    cv::Mat trans_image;
    std::vector<cv::Point2f> skeleton;
};

static float calculateScale(float min_scale, float max_scale, int stride_index, int num_strides)
{
    if (num_strides == 1)
        return (min_scale + max_scale) * 0.5f;
    return min_scale + (max_scale - min_scale) * stride_index / (num_strides - 1.0f);
}

static void generateAnchors(std::vector<Anchor> &anchors, const AnchorsParams &params)
{
    int layer_id = 0;
    while (layer_id < static_cast<int>(params.strides.size()))
    {
        std::vector<float> anchor_height;
        std::vector<float> anchor_width;
        std::vector<float> aspect_ratios;
        std::vector<float> scales;

        int last_same_stride_layer = layer_id;
        while (last_same_stride_layer < static_cast<int>(params.strides.size()) &&
               params.strides[last_same_stride_layer] == params.strides[layer_id])
        {
            const float scale =
                calculateScale(params.min_scale, params.max_scale, last_same_stride_layer,
                               static_cast<int>(params.strides.size()));
            for (float aspect_ratio : params.aspect_ratios)
            {
                aspect_ratios.push_back(aspect_ratio);
                scales.push_back(scale);
            }
            const float scale_next =
                last_same_stride_layer == static_cast<int>(params.strides.size()) - 1
                    ? 1.0f
                    : calculateScale(params.min_scale, params.max_scale, last_same_stride_layer + 1,
                                     static_cast<int>(params.strides.size()));
            scales.push_back(std::sqrt(scale * scale_next));
            aspect_ratios.push_back(1.0f);
            ++last_same_stride_layer;
        }

        for (size_t i = 0; i < aspect_ratios.size(); ++i)
        {
            const float ratio_sqrt = std::sqrt(aspect_ratios[i]);
            anchor_height.push_back(scales[i] / ratio_sqrt);
            anchor_width.push_back(scales[i] * ratio_sqrt);
        }

        const int stride = params.strides[layer_id];
        const int feature_map_height = static_cast<int>(std::ceil(1.0f * params.input_size_height / stride));
        const int feature_map_width = static_cast<int>(std::ceil(1.0f * params.input_size_width / stride));

        for (int y = 0; y < feature_map_height; ++y)
        {
            for (int x = 0; x < feature_map_width; ++x)
            {
                for (size_t anchor_id = 0; anchor_id < anchor_height.size(); ++anchor_id)
                {
                    Anchor anchor;
                    anchor.x_center = (x + params.anchor_offset_x) * 1.0f / feature_map_width;
                    anchor.y_center = (y + params.anchor_offset_y) * 1.0f / feature_map_height;
                    anchor.w = 1.0f;
                    anchor.h = 1.0f;
                    anchors.push_back(anchor);
                }
            }
        }
        layer_id = last_same_stride_layer;
    }
}

static void createSsdAnchors(int input_w, int input_h, std::vector<Anchor> &anchors)
{
    AnchorsParams params;
    params.input_size_width = input_w;
    params.input_size_height = input_h;
    params.strides = {8, 16, 16, 16};
    params.aspect_ratios = {1.0f};
    generateAnchors(anchors, params);
}

static inline float sigmoid(float x)
{
    return 1.f / (1.f + std::exp(-x));
}

static void decodeBounds(std::list<DetectRegion> &region_list, float score_thresh, int input_img_w,
                         int input_img_h, const float *scores_ptr, const float *bboxes_ptr,
                         const std::vector<Anchor> &anchors)
{
    int i = 0;
    for (const auto &anchor : anchors)
    {
        const float score = sigmoid(scores_ptr[i]);
        if (score > score_thresh)
        {
            const float *p = bboxes_ptr + (i * 18);
            const float cx = p[0] / input_img_w + anchor.x_center;
            const float cy = p[1] / input_img_h + anchor.y_center;
            const float w = p[2] / input_img_w;
            const float h = p[3] / input_img_h;

            DetectRegion region;
            region.score = score;
            region.topleft.x = cx - w * 0.5f;
            region.topleft.y = cy - h * 0.5f;
            region.btmright.x = cx + w * 0.5f;
            region.btmright.y = cy + h * 0.5f;

            for (int j = 0; j < 7; ++j)
            {
                float lx = p[4 + (2 * j) + 0];
                float ly = p[4 + (2 * j) + 1];
                lx += anchor.x_center * input_img_w;
                ly += anchor.y_center * input_img_h;
                lx /= static_cast<float>(input_img_w);
                ly /= static_cast<float>(input_img_h);
                region.landmarks[j].x = lx;
                region.landmarks[j].y = ly;
            }
            region_list.push_back(region);
        }
        ++i;
    }
}

static float calcIoU(const DetectRegion &region0, const DetectRegion &region1)
{
    const float xmin0 = std::min(region0.topleft.x, region0.btmright.x);
    const float ymin0 = std::min(region0.topleft.y, region0.btmright.y);
    const float xmax0 = std::max(region0.topleft.x, region0.btmright.x);
    const float ymax0 = std::max(region0.topleft.y, region0.btmright.y);
    const float xmin1 = std::min(region1.topleft.x, region1.btmright.x);
    const float ymin1 = std::min(region1.topleft.y, region1.btmright.y);
    const float xmax1 = std::max(region1.topleft.x, region1.btmright.x);
    const float ymax1 = std::max(region1.topleft.y, region1.btmright.y);

    const float area0 = std::max(0.f, ymax0 - ymin0) * std::max(0.f, xmax0 - xmin0);
    const float area1 = std::max(0.f, ymax1 - ymin1) * std::max(0.f, xmax1 - xmin1);
    if (area0 <= 0.f || area1 <= 0.f)
        return 0.f;

    const float intersect_xmin = std::max(xmin0, xmin1);
    const float intersect_ymin = std::max(ymin0, ymin1);
    const float intersect_xmax = std::min(xmax0, xmax1);
    const float intersect_ymax = std::min(ymax0, ymax1);
    const float intersect_area =
        std::max(0.f, intersect_ymax - intersect_ymin) * std::max(0.f, intersect_xmax - intersect_xmin);
    return intersect_area / (area0 + area1 - intersect_area);
}

static void nonMaxSuppression(std::list<DetectRegion> &region_list,
                              std::list<DetectRegion> &region_nms_list, float iou_thresh,
                              int max_results)
{
    region_list.sort([](const DetectRegion &a, const DetectRegion &b) { return a.score > b.score; });

    for (const DetectRegion &candidate : region_list)
    {
        bool ignore = false;
        for (const DetectRegion &kept : region_nms_list)
        {
            if (calcIoU(candidate, kept) >= iou_thresh)
            {
                ignore = true;
                break;
            }
        }
        if (!ignore)
        {
            region_nms_list.push_back(candidate);
            if (static_cast<int>(region_nms_list.size()) >= max_results)
                break;
        }
    }
}

static float normalizeRadians(float angle)
{
    return angle - 2 * static_cast<float>(M_PI) *
                       std::floor((angle - (-static_cast<float>(M_PI))) / (2 * static_cast<float>(M_PI)));
}

static void computeRotation(DetectRegion &region)
{
    const float x0 = region.landmarks[0].x;
    const float y0 = region.landmarks[0].y;
    const float x1 = region.landmarks[2].x;
    const float y1 = region.landmarks[2].y;
    const float target_angle = static_cast<float>(M_PI) * 0.5f;
    region.rotation = normalizeRadians(target_angle - std::atan2(-(y1 - y0), x1 - x0));
}

static void rotVec(cv::Point2f &vec, float rotation)
{
    const float sx = vec.x;
    const float sy = vec.y;
    vec.x = sx * std::cos(rotation) - sy * std::sin(rotation);
    vec.y = sx * std::sin(rotation) + sy * std::cos(rotation);
}

static void computeDetectToRoi(const DetectRegion &region, PalmObject &palm)
{
    const float width = region.btmright.x - region.topleft.x;
    const float height = region.btmright.y - region.topleft.y;
    const float palm_cx = region.topleft.x + width * 0.5f;
    const float palm_cy = region.topleft.y + height * 0.5f;

    const float rotation = region.rotation;
    const float shift_x = 0.0f;
    const float shift_y = -0.5f;

    float hand_cx = 0.f;
    float hand_cy = 0.f;
    if (rotation == 0.0f)
    {
        hand_cx = palm_cx + (width * shift_x);
        hand_cy = palm_cy + (height * shift_y);
    }
    else
    {
        const float dx = (width * shift_x) * std::cos(rotation) - (height * shift_y) * std::sin(rotation);
        const float dy = (width * shift_x) * std::sin(rotation) + (height * shift_y) * std::cos(rotation);
        hand_cx = palm_cx + dx;
        hand_cy = palm_cy + dy;
    }

    const float long_side = std::max(width, height);
    const float hand_w = long_side * 2.6f;
    const float hand_h = long_side * 2.6f;

    palm.hand_cx = hand_cx;
    palm.hand_cy = hand_cy;
    palm.hand_w = hand_w;
    palm.hand_h = hand_h;
    palm.rotation = rotation;
    palm.score = region.score;

    const float dx = hand_w * 0.5f;
    const float dy = hand_h * 0.5f;
    palm.hand_pos[0] = cv::Point2f(-dx, -dy);
    palm.hand_pos[1] = cv::Point2f(+dx, -dy);
    palm.hand_pos[2] = cv::Point2f(+dx, +dy);
    palm.hand_pos[3] = cv::Point2f(-dx, +dy);

    for (int i = 0; i < 4; ++i)
    {
        rotVec(palm.hand_pos[i], rotation);
        palm.hand_pos[i].x += hand_cx;
        palm.hand_pos[i].y += hand_cy;
    }

    for (int i = 0; i < 7; ++i)
        palm.landmarks[i] = region.landmarks[i];
}

static void mapPalmToImage(PalmObject &palm, float scale, int wpad, int hpad, int target_size)
{
    for (int i = 0; i < 4; ++i)
    {
        palm.hand_pos[i].x = (palm.hand_pos[i].x * target_size - (wpad / 2)) / scale;
        palm.hand_pos[i].y = (palm.hand_pos[i].y * target_size - (hpad / 2)) / scale;
    }
}

} // namespace

struct MpHandLandmarker::Impl
{
    ncnn::Net palm_net;
    MpHandLandmarkDetect landmark;
    std::vector<Anchor> anchors;
    int target_size = 192;
    int num_threads = 4;
    bool has_gpu = false;
    ncnn::UnlockedPoolAllocator blob_pool;
    ncnn::PoolAllocator workspace_pool;
};

MpHandLandmarker::MpHandLandmarker()
    : impl_(new Impl)
{
    impl_->blob_pool.set_size_compare_ratio(0.f);
    impl_->workspace_pool.set_size_compare_ratio(0.f);
}

MpHandLandmarker::~MpHandLandmarker() = default;

int MpHandLandmarker::loadModel(const char *palm_param, const char *palm_bin,
                                const char *landmark_param, const char *landmark_bin, bool useGPU,
                                int target_size)
{
    impl_->palm_net.clear();
    impl_->blob_pool.clear();
    impl_->workspace_pool.clear();
    impl_->anchors.clear();

    impl_->has_gpu = useGPU;
    impl_->target_size = target_size;

#ifdef ANDROID_PLATFORM
    if (useGPU)
        ncnn::create_gpu_instance();
#endif

    impl_->palm_net.opt = ncnn::Option();
    impl_->palm_net.opt.num_threads = impl_->num_threads;
#if NCNN_VULKAN
    impl_->palm_net.opt.use_vulkan_compute = useGPU;
#endif
    impl_->palm_net.opt.blob_allocator = &impl_->blob_pool;
    impl_->palm_net.opt.workspace_allocator = &impl_->workspace_pool;

    if (impl_->palm_net.load_param(palm_param) != 0)
        return -1;
    if (impl_->palm_net.load_model(palm_bin) != 0)
        return -1;

    if (impl_->landmark.loadModel(landmark_param, landmark_bin, useGPU) != 0)
        return -1;

    createSsdAnchors(target_size, target_size, impl_->anchors);
    return 0;
}

void MpHandLandmarker::setNumThreads(int num_threads)
{
    if (num_threads > 0)
    {
        impl_->num_threads = num_threads;
        impl_->palm_net.opt.num_threads = num_threads;
        impl_->landmark.setNumThreads(num_threads);
    }
}

int MpHandLandmarker::detect(const cv::Mat &bgr, std::vector<MpHandResult> &results,
                             float prob_threshold, float nms_threshold, int max_hands)
{
    results.clear();
    if (bgr.empty())
        return -1;

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    const int width = rgb.cols;
    const int height = rgb.rows;

    int w = width;
    int h = height;
    float scale = 1.f;
    if (w > h)
    {
        scale = static_cast<float>(impl_->target_size) / w;
        w = impl_->target_size;
        h = static_cast<int>(height * scale);
    }
    else
    {
        scale = static_cast<float>(impl_->target_size) / h;
        h = impl_->target_size;
        w = static_cast<int>(width * scale);
    }

    ncnn::Mat in = ncnn::Mat::from_pixels_resize(rgb.data, ncnn::Mat::PIXEL_RGB, width, height, w, h);
    const int wpad = impl_->target_size - w;
    const int hpad = impl_->target_size - h;
    ncnn::Mat in_pad;
    ncnn::copy_make_border(in, in_pad, hpad / 2, hpad - hpad / 2, wpad / 2, wpad - wpad / 2,
                           ncnn::BORDER_CONSTANT, 0.f);
    const float norm_vals[3] = {1 / 255.f, 1 / 255.f, 1 / 255.f};
    in_pad.substract_mean_normalize(nullptr, norm_vals);

    ncnn::Extractor ex = impl_->palm_net.create_extractor();
    ncnn::Mat cls, reg;
    ex.input("input", in_pad);
    ex.extract("cls", cls);
    ex.extract("reg", reg);

    std::list<DetectRegion> region_list;
    std::list<DetectRegion> region_nms_list;
    decodeBounds(region_list, prob_threshold, impl_->target_size, impl_->target_size, cls, reg,
                 impl_->anchors);
    nonMaxSuppression(region_list, region_nms_list, nms_threshold, 5);

    std::vector<PalmObject> palms;
    for (const DetectRegion &region : region_nms_list)
    {
        DetectRegion mutable_region = region;
        computeRotation(mutable_region);
        PalmObject palm;
        computeDetectToRoi(mutable_region, palm);
        mapPalmToImage(palm, scale, wpad, hpad, impl_->target_size);
        palms.push_back(palm);
    }

    if (palms.empty())
        return 0;

    const int count = std::min(max_hands, static_cast<int>(palms.size()));
    for (int i = 0; i < count; ++i)
    {
        PalmObject &palm = palms[static_cast<size_t>(i)];

        cv::Point2f srcPts[4];
        cv::Point2f dstPts[4];
        for (int j = 0; j < 4; ++j)
            srcPts[j] = palm.hand_pos[j];
        dstPts[0] = cv::Point2f(0, 0);
        dstPts[1] = cv::Point2f(224, 0);
        dstPts[2] = cv::Point2f(224, 224);
        dstPts[3] = cv::Point2f(0, 224);

        cv::Mat trans_mat = cv::getAffineTransform(srcPts, dstPts);
        cv::Mat trans_mat_inv;
        cv::invertAffineTransform(trans_mat, trans_mat_inv);

        cv::Mat crop;
        cv::warpAffine(rgb, crop, trans_mat, cv::Size(224, 224), cv::INTER_LINEAR, cv::BORDER_CONSTANT);

        std::vector<cv::Point2f> skeleton;
        const float score = impl_->landmark.detect(crop, trans_mat_inv, skeleton);

        MpHandResult result;
        result.score = score;
        for (int j = 0; j < 4; ++j)
            result.hand_roi[j] = palm.hand_pos[j];
        for (size_t j = 0; j < skeleton.size() && j < static_cast<size_t>(MP_HAND_NUM_LANDMARKS); ++j)
        {
            result.landmarks[j].x = skeleton[j].x;
            result.landmarks[j].y = skeleton[j].y;
        }

        const float index_x = result.landmarks[5].x;
        const float pinky_x = result.landmarks[17].x;
        if (index_x < pinky_x)
            result.handedness = MpHandedness::Right;
        else if (index_x > pinky_x)
            result.handedness = MpHandedness::Left;
        else
            result.handedness = MpHandedness::Unknown;

        results.push_back(result);
    }

    return 0;
}
