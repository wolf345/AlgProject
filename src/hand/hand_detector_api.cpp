#include "hand_detector_api.h"

HandDetectorAPI::HandDetectorAPI() : detector_(std::make_unique<handDetect>()) {}

HandDetectorAPI::~HandDetectorAPI() = default;

bool HandDetectorAPI::Init(const char* paramPath, const char* binPath) {
    if (!detector_) return false;
    return detector_->loadModel(paramPath, binPath) == 0;
}

bool HandDetectorAPI::Detect(const cv::Mat& img, std::vector<TargetBox>& results, float thresh) {
    if (!detector_) return false;
    return detector_->detection(img, results, thresh) == 0;
}

void HandDetectorAPI::SetNumThreads(int num_threads) {
    if (detector_) detector_->setNumThreads(num_threads);
}

void HandDetectorAPI::SetPowerSave(int powersave) {
    if (detector_) detector_->setPowerSave(powersave);
}

void HandDetectorAPI::SetUseGPU(bool use_gpu) {
    if (detector_) detector_->setUseGPU(use_gpu);
} 