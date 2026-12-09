#include "rtmo_mnn_api.h"

#include "person_rtmo_mnn.h"

struct RtmoMnnAPI::Impl
{
    PersonRtmoMnn detector;
    bool use_gpu = false;
    int num_threads = 4;
};

RtmoMnnAPI::RtmoMnnAPI()
    : impl_(new Impl)
{
}

RtmoMnnAPI::~RtmoMnnAPI() = default;

void RtmoMnnAPI::set_use_gpu(bool use_gpu)
{
    impl_->use_gpu = use_gpu;
}

void RtmoMnnAPI::set_num_threads(int num_threads)
{
    if (num_threads > 0)
        impl_->num_threads = num_threads;
}

int RtmoMnnAPI::load(const char *mnn_path, const char *weights_path)
{
    return impl_->detector.load(mnn_path, weights_path, impl_->use_gpu);
}

int RtmoMnnAPI::detect(const cv::Mat &bgr, std::vector<RtmoObject> &objects,
                       float score_threshold, float nms_threshold, int max_per_img)
{
    return impl_->detector.detect(bgr, objects, score_threshold, nms_threshold, max_per_img);
}
