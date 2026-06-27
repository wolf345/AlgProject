#include "gesture_recognizer_api.h"

#include "mp_result_converter.h"

#include <cstdlib>
#include <vector>

#include "mediapipe/tasks/c/vision/gesture_recognizer/gesture_recognizer.h"

namespace {

void freeMpError(char *error_msg)
{
    if (error_msg != nullptr)
        std::free(error_msg);
}

ClassifierOptions makeClassifierOptions(float score_threshold)
{
    ClassifierOptions opts{};
    opts.display_names_locale = nullptr;
    opts.max_results = -1;
    opts.score_threshold = score_threshold;
    opts.category_allowlist = nullptr;
    opts.category_allowlist_count = 0;
    opts.category_denylist = nullptr;
    opts.category_denylist_count = 0;
    return opts;
}

bool convertBgrToRgb(const cv::Mat &bgr, std::vector<uchar> &rgb)
{
    if (bgr.empty() || bgr.cols <= 0 || bgr.rows <= 0)
        return false;

    const int ch = bgr.channels();
    if (ch != 1 && ch != 3 && ch != 4)
        return false;

    rgb.resize(static_cast<size_t>(bgr.rows) * static_cast<size_t>(bgr.cols) * 3);
    for (int y = 0; y < bgr.rows; ++y)
    {
        const uchar *src = bgr.ptr<uchar>(y);
        uchar *dst = rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(bgr.cols) * 3;
        for (int x = 0; x < bgr.cols; ++x)
        {
            if (ch == 3)
            {
                dst[x * 3 + 0] = src[x * 3 + 2];
                dst[x * 3 + 1] = src[x * 3 + 1];
                dst[x * 3 + 2] = src[x * 3 + 0];
            }
            else if (ch == 4)
            {
                dst[x * 3 + 0] = src[x * 4 + 2];
                dst[x * 3 + 1] = src[x * 4 + 1];
                dst[x * 3 + 2] = src[x * 4 + 0];
            }
            else
            {
                dst[x * 3 + 0] = src[x];
                dst[x * 3 + 1] = src[x];
                dst[x * 3 + 2] = src[x];
            }
        }
    }
    return true;
}

MpImage makeMpImageFromRgbBuffer(int width, int height, const std::vector<uchar> &rgb)
{
    MpImage image{};
    image.type = MpImage::IMAGE_FRAME;
    image.image_frame.format = SRGB;
    image.image_frame.image_buffer = rgb.data();
    image.image_frame.width = width;
    image.image_frame.height = height;
    return image;
}

} // namespace

struct GestureRecognizerAPI::Impl
{
    void *recognizer = nullptr;
    std::string model_path;
    int num_hands = 2;
    float min_hand_detection_confidence = 0.5f;
    float min_hand_presence_confidence = 0.5f;
    float min_tracking_confidence = 0.5f;
    float gesture_score_threshold = 0.5f;
};

GestureRecognizerAPI::GestureRecognizerAPI()
    : impl_(new Impl)
{
}

GestureRecognizerAPI::~GestureRecognizerAPI()
{
    if (impl_->recognizer != nullptr)
    {
        char *error_msg = nullptr;
        gesture_recognizer_close(impl_->recognizer, &error_msg);
        freeMpError(error_msg);
        impl_->recognizer = nullptr;
    }
}

bool GestureRecognizerAPI::Init(const char *task_model_path, int num_hands, float gesture_threshold)
{
    if (task_model_path == nullptr || task_model_path[0] == '\0')
        return false;

    if (impl_->recognizer != nullptr)
    {
        char *error_msg = nullptr;
        gesture_recognizer_close(impl_->recognizer, &error_msg);
        freeMpError(error_msg);
        impl_->recognizer = nullptr;
    }

    impl_->model_path = task_model_path;
    impl_->num_hands = num_hands > 0 ? num_hands : 2;
    impl_->gesture_score_threshold = gesture_threshold;

    GestureRecognizerOptions options{};
    options.base_options.model_asset_buffer = nullptr;
    options.base_options.model_asset_buffer_count = 0;
    options.base_options.model_asset_path = impl_->model_path.c_str();
    options.running_mode = IMAGE;
    options.num_hands = impl_->num_hands;
    options.min_hand_detection_confidence = impl_->min_hand_detection_confidence;
    options.min_hand_presence_confidence = impl_->min_hand_presence_confidence;
    options.min_tracking_confidence = impl_->min_tracking_confidence;
    options.canned_gestures_classifier_options = makeClassifierOptions(gesture_threshold);
    options.custom_gestures_classifier_options = makeClassifierOptions(gesture_threshold);
    options.result_callback = nullptr;

    char *error_msg = nullptr;
    impl_->recognizer = gesture_recognizer_create(&options, &error_msg);
    if (impl_->recognizer == nullptr)
    {
        freeMpError(error_msg);
        return false;
    }

    return true;
}

bool GestureRecognizerAPI::Recognize(const cv::Mat &bgr, std::vector<MpGestureResult> &results,
                                     float prob_threshold, float gesture_threshold, int max_hands)
{
    results.clear();
    if (impl_->recognizer == nullptr || bgr.empty())
        return false;

    bool needs_reinit = false;
    if (prob_threshold > 0.f && prob_threshold != impl_->min_hand_detection_confidence)
    {
        impl_->min_hand_detection_confidence = prob_threshold;
        needs_reinit = true;
    }
    if (gesture_threshold > 0.f && gesture_threshold != impl_->gesture_score_threshold)
    {
        impl_->gesture_score_threshold = gesture_threshold;
        needs_reinit = true;
    }
    if (max_hands > 0 && max_hands != impl_->num_hands)
    {
        impl_->num_hands = max_hands;
        needs_reinit = true;
    }
    if (needs_reinit &&
        !Init(impl_->model_path.c_str(), impl_->num_hands, impl_->gesture_score_threshold))
        return false;

    std::vector<uchar> rgb;
    if (!convertBgrToRgb(bgr, rgb))
        return false;

    const MpImage mp_image = makeMpImageFromRgbBuffer(bgr.cols, bgr.rows, rgb);

    GestureRecognizerResult mp_result{};
    char *error_msg = nullptr;
    const int status =
        gesture_recognizer_recognize_image(impl_->recognizer, &mp_image, &mp_result, &error_msg);
    if (status != 0)
    {
        freeMpError(error_msg);
        return false;
    }

    mpConvertOfficialResult(mp_result, bgr.cols, bgr.rows, results);
    gesture_recognizer_close_result(&mp_result);
    return true;
}

void GestureRecognizerAPI::SetNumThreads(int /*num_threads*/) {}

void GestureRecognizerAPI::SetUseGPU(bool /*use_gpu*/) {}
