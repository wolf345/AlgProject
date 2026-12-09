#include "mobile_sam_api.h"

#include "person_mobile_sam.h"

struct MobileSamAPI::Impl
{
    PersonMobileSam sam;
};

MobileSamAPI::MobileSamAPI() : impl_(new Impl) {}

MobileSamAPI::~MobileSamAPI() = default;

void MobileSamAPI::set_use_gpu(bool use_gpu)
{
    impl_->sam.set_use_gpu(use_gpu);
}

int MobileSamAPI::load(const char *encoder_mnn, const char *decoder_mnn, const char *prompt_weights)
{
    return impl_->sam.load(encoder_mnn, decoder_mnn, prompt_weights);
}

int MobileSamAPI::set_image(const cv::Mat &bgr)
{
    return impl_->sam.set_image(bgr);
}

int MobileSamAPI::predict(const std::vector<MobileSamPoint> &points, MobileSamResult &result)
{
    return impl_->sam.predict(points, result);
}

int MobileSamAPI::draw(cv::Mat &bgr, const MobileSamResult &result)
{
    return impl_->sam.draw(bgr, result);
}
