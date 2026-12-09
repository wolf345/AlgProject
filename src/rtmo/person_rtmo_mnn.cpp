#include "person_rtmo_mnn.h"

#include <cstring>
#include <unordered_map>
#include <vector>

#include <MNN/expr/Executor.hpp>
#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#ifndef ALG_MODELS_DIR
#define ALG_MODELS_DIR "models"
#endif

struct PersonRtmoMnn::Impl
{
    std::shared_ptr<MNN::Express::Executor::RuntimeManager> rtmgr;
    MNN::Express::Module *module = nullptr;
    MNN::Express::Dimensionformat input_order = MNN::Express::NCHW;

    ~Impl()
    {
        if (module)
            MNN::Express::Module::destroy(module);
    }
};

namespace {

struct LetterboxInfo
{
    float scale;
    int pad_left;
    int pad_top;
};

void letterbox_bgr(const cv::Mat &bgr, int target, cv::Mat &padded, LetterboxInfo &info)
{
    info.scale = std::min(target / (float)bgr.cols, target / (float)bgr.rows);
    const int rw = (int)std::round(bgr.cols * info.scale);
    const int rh = (int)std::round(bgr.rows * info.scale);
    info.pad_left = (target - rw) / 2;
    info.pad_top = (target - rh) / 2;

    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(rw, rh));
    padded.create(target, target, CV_8UC3);
    padded.setTo(cv::Scalar(114, 114, 114));
    resized.copyTo(padded(cv::Rect(info.pad_left, info.pad_top, rw, rh)));
}

void fill_input_nchw(const cv::Mat &padded, float *dst)
{
    const int hw = padded.rows * padded.cols;
    for (int y = 0; y < padded.rows; y++)
    {
        const uchar *row = padded.ptr<uchar>(y);
        for (int x = 0; x < padded.cols; x++)
        {
            const uchar *pix = row + x * 3;
            dst[0 * hw + y * padded.cols + x] = pix[0];
            dst[1 * hw + y * padded.cols + x] = pix[1];
            dst[2 * hw + y * padded.cols + x] = pix[2];
        }
    }
}

bool copy_varp(const MNN::Express::VARP &var, std::vector<float> &out)
{
    if (var.get() == nullptr)
        return false;
    const auto *info = var->getInfo();
    if (!info)
        return false;
    const float *ptr = var->readMap<float>();
    if (!ptr)
        return false;
    out.assign(ptr, ptr + info->size);
    return true;
}

void map_to_image(float x, float y, const LetterboxInfo &info, float &ox, float &oy)
{
    ox = (x - info.pad_left) / info.scale;
    oy = (y - info.pad_top) / info.scale;
}

static const char *kInputName = "in0";
static const char *kOutputNames[] = {"scores", "bboxes", "pose_vecs", "kpt_vis"};

} // namespace

PersonRtmoMnn::PersonRtmoMnn()
    : impl_(new Impl),
      dcc_loaded_(false),
      weights_path_(std::string(ALG_MODELS_DIR) + "/rtmo/deploy/rtmo_dcc_weights.bin"),
      input_size_(416),
      num_threads_(4)
{
}

PersonRtmoMnn::~PersonRtmoMnn() = default;

int PersonRtmoMnn::load(const char *mnn_path, const char *weights_path_in, bool use_gpu)
{
    if (!mnn_path || !mnn_path[0])
        return -1;
    if (weights_path_in && weights_path_in[0])
        weights_path_ = weights_path_in;

    MNN::ScheduleConfig config;
    config.numThread = num_threads_;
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

    impl_->rtmgr.reset(MNN::Express::Executor::RuntimeManager::createRuntimeManager(config));
    if (!impl_->rtmgr)
        return -1;

    MNN::Express::Module::Config mconfig;
    mconfig.shapeMutable = false;

    const std::vector<std::string> inputs = {kInputName};
    const std::vector<std::string> outputs = {
        kOutputNames[0], kOutputNames[1], kOutputNames[2], kOutputNames[3]};
    impl_->module = MNN::Express::Module::load(inputs, outputs, mnn_path, impl_->rtmgr, &mconfig);
    if (!impl_->module)
        return -2;

    const auto *minfo = impl_->module->getInfo();
    if (minfo && !minfo->inputs.empty())
        impl_->input_order = minfo->inputs[0].order;
    else if (minfo)
        impl_->input_order = minfo->defaultFormat;

    dcc_loaded_ = rtmo_dcc_load(weights_path_.c_str(), dcc_);
    if (!dcc_loaded_)
        return -4;
    return 0;
}

int PersonRtmoMnn::detect(const cv::Mat &bgr, std::vector<RtmoObject> &objects,
                          float score_threshold, float nms_threshold, int max_per_img,
                          RtmoMnnDetectTiming *timing)
{
    objects.clear();
    if (timing)
    {
        timing->backbone_ms = 0.0;
        timing->dcc_ms = 0.0;
    }
    if (!dcc_loaded_ || !impl_->module)
        return -5;

    const double tick_freq = cv::getTickFrequency();
    const int64_t backbone_start = cv::getTickCount();

    LetterboxInfo info;
    cv::Mat padded;
    letterbox_bgr(bgr, input_size_, padded, info);

    using namespace MNN::Express;
    auto input = _Input({1, 3, input_size_, input_size_}, NCHW, halide_type_of<float>());
    fill_input_nchw(padded, input->writeMap<float>());
    if (impl_->input_order != NCHW)
        input = _Convert(input, impl_->input_order);

    const auto outputs = impl_->module->onForward({input});
    const auto *minfo = impl_->module->getInfo();
    if (!minfo || outputs.size() < 4)
        return -6;

    std::unordered_map<std::string, MNN::Express::VARP> out_map;
    for (size_t i = 0; i < outputs.size() && i < minfo->outputNames.size(); i++)
        out_map[minfo->outputNames[i]] = outputs[i];

    std::vector<float> scores, bboxes, pose_vecs, kpt_vis;
    if (!copy_varp(_Convert(out_map["scores"], NCHW), scores) ||
        !copy_varp(_Convert(out_map["bboxes"], NCHW), bboxes) ||
        !copy_varp(_Convert(out_map["pose_vecs"], NCHW), pose_vecs) ||
        !copy_varp(_Convert(out_map["kpt_vis"], NCHW), kpt_vis))
        return -6;

    const double backbone_ms = (cv::getTickCount() - backbone_start) * 1000.0 / tick_freq;
    const int64_t dcc_start = cv::getTickCount();

    const int num = 845;
    std::vector<RtmoCandidate> candidates;
    candidates.reserve(128);
    for (int i = 0; i < num; i++)
    {
        const float score = scores[i];
        if (score < score_threshold)
            continue;
        RtmoCandidate c;
        c.score = score;
        c.index = i;
        const float *raw = bboxes.data() + i * 4;
        c.box[0] = raw[0];
        c.box[1] = raw[1];
        c.box[2] = raw[2];
        c.box[3] = raw[3];
        std::memcpy(c.pose_vec, pose_vecs.data() + i * RTMO_POSE_DIM, RTMO_POSE_DIM * sizeof(float));
        std::memcpy(c.kpt_vis, kpt_vis.data() + i * RTMO_NUM_JOINTS, RTMO_NUM_JOINTS * sizeof(float));
        candidates.push_back(c);
    }

    std::vector<RtmoDecoded> decoded;
    rtmo_postprocess(candidates, dcc_, nms_threshold, max_per_img, decoded);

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

    if (timing)
    {
        timing->backbone_ms = backbone_ms;
        timing->dcc_ms = (cv::getTickCount() - dcc_start) * 1000.0 / tick_freq;
    }
    return 0;
}

int PersonRtmoMnn::draw(cv::Mat &bgr, const std::vector<RtmoObject> &objects)
{
    return rtmo_draw(bgr, objects);
}
