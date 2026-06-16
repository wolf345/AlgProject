#include "person_rtmo.h"

#include <opencv2/imgproc/imgproc.hpp>

#include "cpu.h"

#ifndef ALG_MODELS_DIR
#define ALG_MODELS_DIR "models"
#endif

PersonRtmo::PersonRtmo()
{
    input_size = 416;
    num_threads = 4;
    dcc_loaded = false;
    weights_path = std::string(ALG_MODELS_DIR) + "/rtmo/deploy/rtmo_dcc_weights.bin";
    blob_pool_allocator.set_size_compare_ratio(0.f);
    workspace_pool_allocator.set_size_compare_ratio(0.f);
}

PersonRtmo::~PersonRtmo() = default;

int PersonRtmo::load(const char *parampath, const char *modelpath,
                     const char *weights_path_in, bool use_gpu)
{
    if (weights_path_in && weights_path_in[0])
        weights_path = weights_path_in;

    net.clear();
    ncnn::set_cpu_powersave(2);
    ncnn::set_omp_num_threads(num_threads);
    net.opt = ncnn::Option();
#if NCNN_VULKAN
    net.opt.use_vulkan_compute = use_gpu;
#endif
    net.opt.num_threads = num_threads;
    net.opt.use_packing_layout = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_winograd_convolution = false;
    net.opt.use_sgemm_convolution = true;
    if (net.load_param(parampath) != 0)
        return -1;
    if (net.load_model(modelpath) != 0)
        return -2;

    dcc_loaded = rtmo_dcc_load(weights_path.c_str(), dcc);
    if (!dcc_loaded)
        return -3;
    return 0;
}

ncnn::Mat PersonRtmo::preprocess(const cv::Mat &bgr, LetterboxInfo &info) const
{
    const int target = input_size;
    info.scale = std::min(target / (float)bgr.cols, target / (float)bgr.rows);
    const int rw = (int)std::round(bgr.cols * info.scale);
    const int rh = (int)std::round(bgr.rows * info.scale);
    info.pad_left = (target - rw) / 2;
    info.pad_top = (target - rh) / 2;

    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(rw, rh));
    cv::Mat padded(target, target, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(padded(cv::Rect(info.pad_left, info.pad_top, rw, rh)));
    return ncnn::Mat::from_pixels(padded.data, ncnn::Mat::PIXEL_BGR, target, target);
}

void PersonRtmo::map_to_image(float x, float y, const LetterboxInfo &info, float &ox, float &oy) const
{
    ox = (x - info.pad_left) / info.scale;
    oy = (y - info.pad_top) / info.scale;
}

int PersonRtmo::detect(const cv::Mat &bgr, std::vector<RtmoObject> &objects,
                       float score_threshold, float nms_threshold, int max_per_img)
{
    objects.clear();
    if (!dcc_loaded)
        return -4;

    LetterboxInfo info;
    ncnn::Mat in = preprocess(bgr, info);

    ncnn::Extractor ex = net.create_extractor();
    ex.set_light_mode(true);
    ex.input("in0", in);

    ncnn::Mat scores, bbox_raw, pose_vecs, kpt_vis;
    if (ex.extract("out0", scores) != 0)
        return -5;
    if (ex.extract("out1", bbox_raw) != 0)
        return -6;
    if (ex.extract("out2", pose_vecs) != 0)
        return -7;
    if (ex.extract("out3", kpt_vis) != 0)
        return -8;

    const int num = scores.h;
    std::vector<RtmoCandidate> candidates;
    candidates.reserve(128);
    for (int i = 0; i < num; i++)
    {
        const float score = scores.row(i)[0];
        if (score < score_threshold)
            continue;
        RtmoCandidate c;
        c.score = score;
        c.index = i;
        const float *raw = bbox_raw.row(i);
        c.box[0] = raw[0];
        c.box[1] = raw[1];
        c.box[2] = raw[2];
        c.box[3] = raw[3];
        const float *pv = pose_vecs.row(i);
        std::memcpy(c.pose_vec, pv, RTMO_POSE_DIM * sizeof(float));
        const float *kv = kpt_vis.row(i);
        std::memcpy(c.kpt_vis, kv, RTMO_NUM_JOINTS * sizeof(float));
        candidates.push_back(c);
    }

    std::vector<RtmoDecoded> decoded;
    rtmo_postprocess(candidates, dcc, nms_threshold, max_per_img, decoded);

    objects.reserve(decoded.size());
    for (const auto &d : decoded)
    {
        RtmoObject obj;
        obj.score = d.score;
        float x1, y1, x2, y2;
        map_to_image(d.rect.x, d.rect.y, info, x1, y1);
        map_to_image(d.rect.x + d.rect.width, d.rect.y + d.rect.height, info, x2, y2);
        obj.rect = cv::Rect_<float>(x1, y1, x2 - x1, y2 - y1);
        for (int j = 0; j < RTMO_NUM_JOINTS; j++)
        {
            float kx, ky;
            map_to_image(d.keypoints[j].x, d.keypoints[j].y, info, kx, ky);
            obj.keypoints[j] = cv::Point3f(kx, ky, d.keypoints[j].z);
        }
        objects.push_back(obj);
    }
    return 0;
}

int PersonRtmo::draw(cv::Mat &bgr, const std::vector<RtmoObject> &objects)
{
    return rtmo_draw(bgr, objects);
}
