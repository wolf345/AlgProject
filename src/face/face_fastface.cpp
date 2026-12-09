#include "face_fastface.h"

#include <algorithm>
#include <cmath>

namespace {

static const float ARCFACE_DST[SCRFD_NUM_KPS][2] = {
    {38.2946f, 51.6963f}, {73.5318f, 51.5014f}, {56.0252f, 71.7366f},
    {41.5493f, 92.3655f}, {70.7299f, 92.2041f},
};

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

float atIndex(const ncnn::Mat &blob, int index)
{
    if (blob.dims == 1)
        return blob[index];
    if (blob.dims == 2 && blob.h >= 1 && blob.w > index)
        return blob.row(0)[index];
    return blob[index];
}

void softmax2(float &a, float &b)
{
    const float m = std::max(a, b);
    a = std::exp(a - m);
    b = std::exp(b - m);
    const float s = a + b;
    if (s <= 1e-12f)
        return;
    a /= s;
    b /= s;
}

float ageExpectation(const ncnn::Mat &logits)
{
    const int n = logits.w * logits.h * logits.c;
    if (n <= 0)
        return 0.f;
    float max_v = atIndex(logits, 0);
    for (int i = 1; i < n; ++i)
        max_v = std::max(max_v, atIndex(logits, i));
    double denom = 0.0;
    double expect = 0.0;
    for (int i = 0; i < n; ++i)
    {
        const double p = std::exp(static_cast<double>(atIndex(logits, i) - max_v));
        denom += p;
        expect += p * static_cast<double>(i);
    }
    if (denom <= 1e-12)
        return 0.f;
    return static_cast<float>(expect / denom);
}

} // namespace

FaceFastface::FaceFastface(FaceFastfaceVariant variant) : variant_(variant), inputSize(faceFastfaceInputSize(variant))
{
}

FaceFastface::~FaceFastface() { net.clear(); }

int FaceFastface::loadModel(const char *paramPath, const char *binPath, bool useGPU)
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

int FaceFastface::predict(const cv::Mat &srcImg, const ScrfdFaceBox &box, FaceFastfaceResult &result)
{
    result = FaceFastfaceResult{};
    if (srcImg.empty())
        return -1;

    cv::Mat face;
    const cv::Mat affine = estimateNormAffine(box, inputSize);
    if (!affine.empty())
    {
        cv::warpAffine(srcImg, face, affine, cv::Size(inputSize, inputSize), cv::INTER_LINEAR,
                       cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    }
    else
    {
        const int x1 = std::max(0, static_cast<int>(std::floor(box.x1)));
        const int y1 = std::max(0, static_cast<int>(std::floor(box.y1)));
        const int x2 = std::min(srcImg.cols, static_cast<int>(std::ceil(box.x2)));
        const int y2 = std::min(srcImg.rows, static_cast<int>(std::ceil(box.y2)));
        if (x2 - x1 < 2 || y2 - y1 < 2)
            return -1;
        cv::resize(srcImg(cv::Rect(x1, y1, x2 - x1, y2 - y1)), face, cv::Size(inputSize, inputSize), 0, 0,
                   cv::INTER_LINEAR);
    }

    ncnn::Mat in = ncnn::Mat::from_pixels(face.data, ncnn::Mat::PIXEL_BGR2RGB, inputSize, inputSize);
    const float mean_vals[3] = {255.f * 0.485f, 255.f * 0.456f, 255.f * 0.406f};
    const float norm_vals[3] = {1.f / (255.f * 0.229f), 1.f / (255.f * 0.224f), 1.f / (255.f * 0.225f)};
    in.substract_mean_normalize(mean_vals, norm_vals);

    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", in);

    ncnn::Mat gender_blob;
    ncnn::Mat age_blob;
    if (ex.extract("out0", gender_blob) != 0)
        return -1;
    if (ex.extract("out1", age_blob) != 0)
        return -1;
    if (gender_blob.w * gender_blob.h * gender_blob.c < 2 || age_blob.w * age_blob.h * age_blob.c < 2)
        return -1;

    float female = atIndex(gender_blob, 0);
    float male = atIndex(gender_blob, 1);
    softmax2(female, male);

    result.female_prob = female;
    result.male_prob = male;
    result.gender = male > female ? 1 : 0;
    result.age_raw = ageExpectation(age_blob);
    result.age = std::max(0, static_cast<int>(std::lround(result.age_raw)));
    result.valid = true;
    return 0;
}
