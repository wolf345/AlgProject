#include "face_recognize_mbf.h"

#include <cmath>

namespace {

static const float ARCFACE_DST[SCRFD_NUM_KPS][2] = {
    {38.2946f, 51.6963f}, {73.5318f, 51.5014f}, {56.0252f, 71.7366f},
    {41.5493f, 92.3655f}, {70.7299f, 92.2041f},
};

/**
 * 相似变换（4 自由度：旋转 + 均匀缩放 + 平移），与 cv::estimateAffinePartial2D 等价。
 * opencv-mobile 不含 calib3d，故本地实现，桌面端/Android 共用。
 */
cv::Mat estimateAffinePartial2DCompat(const std::vector<cv::Point2f> &src,
                                      const std::vector<cv::Point2f> &dst)
{
    const int n = static_cast<int>(src.size());
    if (n < 2 || static_cast<int>(dst.size()) != n)
        return cv::Mat();

    cv::Mat A(2 * n, 4, CV_64F);
    cv::Mat b(2 * n, 1, CV_64F);
    for (int i = 0; i < n; ++i)
    {
        const double x = src[static_cast<size_t>(i)].x;
        const double y = src[static_cast<size_t>(i)].y;
        const double u = dst[static_cast<size_t>(i)].x;
        const double v = dst[static_cast<size_t>(i)].y;

        // u = a*x - b*y + tx,  v = b*x + a*y + ty
        A.at<double>(2 * i, 0) = x;
        A.at<double>(2 * i, 1) = -y;
        A.at<double>(2 * i, 2) = 1;
        A.at<double>(2 * i, 3) = 0;
        b.at<double>(2 * i, 0) = u;

        A.at<double>(2 * i + 1, 0) = y;
        A.at<double>(2 * i + 1, 1) = x;
        A.at<double>(2 * i + 1, 2) = 0;
        A.at<double>(2 * i + 1, 3) = 1;
        b.at<double>(2 * i + 1, 0) = v;
    }

    cv::Mat params;
    if (!cv::solve(A, b, params, cv::DECOMP_SVD))
        return cv::Mat();

    const double a = params.at<double>(0, 0);
    const double bb = params.at<double>(1, 0);
    const double tx = params.at<double>(2, 0);
    const double ty = params.at<double>(3, 0);

    cv::Mat M(2, 3, CV_64F);
    M.at<double>(0, 0) = a;
    M.at<double>(0, 1) = -bb;
    M.at<double>(0, 2) = tx;
    M.at<double>(1, 0) = bb;
    M.at<double>(1, 1) = a;
    M.at<double>(1, 2) = ty;
    return M;
}

cv::Mat estimateNormAffine(const ScrfdFaceBox &box, int image_size)
{
    std::vector<cv::Point2f> src(SCRFD_NUM_KPS);
    std::vector<cv::Point2f> dst(SCRFD_NUM_KPS);

    const float ratio = static_cast<float>(image_size) / 112.f;
    const float diff_x = (image_size % 128 == 0) ? 8.f * ratio : 0.f;

    for (int i = 0; i < SCRFD_NUM_KPS; ++i)
    {
        src[static_cast<size_t>(i)] = cv::Point2f(box.kps[i][0], box.kps[i][1]);
        dst[static_cast<size_t>(i)] =
            cv::Point2f(ARCFACE_DST[i][0] * ratio + diff_x, ARCFACE_DST[i][1] * ratio);
    }

    return estimateAffinePartial2DCompat(src, dst);
}

void l2Normalize(std::vector<float> &feat)
{
    double sum = 0.0;
    for (float v : feat)
        sum += static_cast<double>(v) * static_cast<double>(v);
    if (sum <= 1e-12)
        return;
    const float inv = static_cast<float>(1.0 / std::sqrt(sum));
    for (float &v : feat)
        v *= inv;
}

} // namespace

FaceRecognizeMbf::FaceRecognizeMbf() = default;

FaceRecognizeMbf::~FaceRecognizeMbf() { net.clear(); }

int FaceRecognizeMbf::loadModel(const char *paramPath, const char *binPath, bool useGPU)
{
    net.clear();
    hasGPU = useGPU;
    net.opt.use_vulkan_compute = useGPU;
    net.opt.num_threads = numThreads;

    if (net.load_param(paramPath) != 0)
        return -1;
    if (net.load_model(binPath) != 0)
        return -1;
    return 0;
}

int FaceRecognizeMbf::extract(const cv::Mat &srcImg, const ScrfdFaceBox &box,
                               std::vector<float> &embedding)
{
    embedding.clear();
    if (srcImg.empty())
        return -1;

    const cv::Mat affine = estimateNormAffine(box, inputSize);
    if (affine.empty())
        return -1;

    cv::Mat aligned;
    cv::warpAffine(srcImg, aligned, affine, cv::Size(inputSize, inputSize), cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    ncnn::Mat in =
        ncnn::Mat::from_pixels(aligned.data, ncnn::Mat::PIXEL_BGR2RGB, inputSize, inputSize);

    const float mean_vals[3] = {127.5f, 127.5f, 127.5f};
    const float norm_vals[3] = {1 / 127.5f, 1 / 127.5f, 1 / 127.5f};
    in.substract_mean_normalize(mean_vals, norm_vals);

    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", in);

    ncnn::Mat out;
    ex.extract("out0", out);

    if (out.w < FACE_RECOGNIZE_MBF_DIM)
        return -1;

    const float *ptr = out;
    embedding.assign(ptr, ptr + FACE_RECOGNIZE_MBF_DIM);
    l2Normalize(embedding);
    return 0;
}

float FaceRecognizeMbf::cosineSimilarity(const std::vector<float> &feat1,
                                          const std::vector<float> &feat2)
{
    if (feat1.size() != feat2.size() || feat1.empty())
        return 0.f;

    double dot = 0.0;
    for (size_t i = 0; i < feat1.size(); ++i)
        dot += static_cast<double>(feat1[i]) * static_cast<double>(feat2[i]);
    return static_cast<float>(dot);
}
