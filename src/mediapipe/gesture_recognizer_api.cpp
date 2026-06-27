#include "gesture_recognizer_api.h"

#include "gesture_classifier.h"
#include "hand_landmarker.h"

struct GestureRecognizerAPI::Impl
{
    MpHandLandmarker landmarker;
    MpGestureClassifier classifier;
    bool use_gpu = false;
    int num_threads = 4;
};

GestureRecognizerAPI::GestureRecognizerAPI()
    : impl_(new Impl)
{
}

GestureRecognizerAPI::~GestureRecognizerAPI() = default;

bool GestureRecognizerAPI::Init(const char *palm_param, const char *palm_bin,
                                const char *landmark_param, const char *landmark_bin, bool use_gpu)
{
    impl_->use_gpu = use_gpu;
    impl_->landmarker.setNumThreads(impl_->num_threads);
    return impl_->landmarker.loadModel(palm_param, palm_bin, landmark_param, landmark_bin, use_gpu) == 0;
}

bool GestureRecognizerAPI::Recognize(const cv::Mat &bgr, std::vector<MpGestureResult> &results,
                                     float prob_threshold, float gesture_threshold, int max_hands)
{
    results.clear();
    if (bgr.empty())
        return false;

    std::vector<MpHandResult> hands;
    if (impl_->landmarker.detect(bgr, hands, prob_threshold, 0.3f, max_hands) != 0)
        return false;

    results.reserve(hands.size());
    for (const MpHandResult &hand : hands)
        results.push_back(impl_->classifier.classify(hand, gesture_threshold));

    return true;
}

void GestureRecognizerAPI::SetNumThreads(int num_threads)
{
    if (num_threads > 0)
    {
        impl_->num_threads = num_threads;
        impl_->landmarker.setNumThreads(num_threads);
    }
}

void GestureRecognizerAPI::SetUseGPU(bool use_gpu)
{
    impl_->use_gpu = use_gpu;
}
