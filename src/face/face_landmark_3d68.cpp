#include "face_landmark_3d68.h"

#include <algorithm>
#include <cmath>

namespace {

static const float MEANSHAPE_68[68][3] = {
    {-0.626695f, -0.292700f, -0.314002f}, {-0.599665f, -0.122503f, -0.292441f},
    {-0.571026f, 0.051187f, -0.254947f},  {-0.533857f, 0.212848f, -0.186633f},
    {-0.479733f, 0.350646f, -0.047700f},  {-0.395756f, 0.446512f, 0.073287f},
    {-0.298808f, 0.510661f, 0.179778f},  {-0.188387f, 0.554440f, 0.316660f},
    {0.001471f, 0.584439f, 0.388416f},    {0.190991f, 0.551707f, 0.314331f},
    {0.326929f, 0.489576f, 0.168400f},    {0.440026f, 0.402358f, 0.035962f},
    {0.506879f, 0.311625f, -0.094761f},  {0.540895f, 0.204526f, -0.202671f},
    {0.574118f, 0.045703f, -0.284176f},  {0.599142f, -0.145859f, -0.296496f},
    {0.627544f, -0.307748f, -0.301995f},  {-0.474668f, -0.437605f, 0.236487f},
    {-0.416660f, -0.471756f, 0.315993f},  {-0.347539f, -0.484078f, 0.366114f},
    {-0.260640f, -0.476391f, 0.399232f},  {-0.167123f, -0.457775f, 0.416609f},
    {0.123174f, -0.458740f, 0.425062f},   {0.206362f, -0.480419f, 0.415784f},
    {0.286673f, -0.490149f, 0.391954f},   {0.362397f, -0.476860f, 0.352786f},
    {0.425568f, -0.450058f, 0.295319f},   {-0.007628f, -0.323089f, 0.461944f},
    {-0.007877f, -0.255739f, 0.510469f},  {-0.007688f, -0.199180f, 0.552546f},
    {-0.007345f, -0.142617f, 0.598667f},  {-0.144962f, 0.033127f, 0.419691f},
    {-0.084343f, 0.031274f, 0.473174f},   {-0.005500f, 0.039751f, 0.514670f},
    {0.063463f, 0.046135f, 0.479224f},    {0.133984f, 0.022040f, 0.419079f},
    {-0.386751f, -0.313398f, 0.259632f},  {-0.316661f, -0.350072f, 0.328527f},
    {-0.234138f, -0.354914f, 0.333493f},  {-0.155162f, -0.315249f, 0.314328f},
    {-0.230922f, -0.284270f, 0.325583f},  {-0.317509f, -0.285165f, 0.309883f},
    {0.138957f, -0.309824f, 0.318284f},   {0.219456f, -0.353192f, 0.338028f},
    {0.301747f, -0.349665f, 0.333102f},   {0.376653f, -0.313518f, 0.263229f},
    {0.296695f, -0.287144f, 0.322013f},   {0.214624f, -0.290528f, 0.331242f},
    {-0.201438f, 0.237361f, 0.379537f},   {-0.137321f, 0.185786f, 0.465252f},
    {-0.076486f, 0.151193f, 0.503572f},   {-0.002536f, 0.168727f, 0.516438f},
    {0.064421f, 0.150880f, 0.504524f},    {0.126465f, 0.179476f, 0.468592f},
    {0.218248f, 0.238992f, 0.375674f},    {0.132883f, 0.283928f, 0.440051f},
    {0.068022f, 0.297354f, 0.477404f},    {-0.000469f, 0.300041f, 0.487109f},
    {-0.069343f, 0.296969f, 0.480540f},   {-0.142520f, 0.274303f, 0.438080f},
    {-0.178135f, 0.230590f, 0.396359f},   {-0.074031f, 0.214719f, 0.465326f},
    {-0.002636f, 0.214142f, 0.483230f},   {0.059816f, 0.210764f, 0.472244f},
    {0.166900f, 0.231271f, 0.396789f},    {0.059809f, 0.223764f, 0.466413f},
    {-0.001434f, 0.225759f, 0.475244f},   {-0.075221f, 0.230656f, 0.467148f},
};

cv::Mat buildCropAffine(const cv::Point2f &center, float scale, int output_size)
{
    cv::Mat m = (cv::Mat_<float>(2, 3) << scale, 0.f, output_size * 0.5f - scale * center.x, 0.f, scale,
                 output_size * 0.5f - scale * center.y);
    return m;
}

float affineScale(const cv::Mat &affine)
{
    const float a = affine.at<float>(0, 0);
    const float b = affine.at<float>(0, 1);
    return std::sqrt(a * a + b * b);
}

void mapLandmarks3dToOriginal(const cv::Mat &inv_affine, std::vector<FaceLandmark3d68Point> &landmarks)
{
    const float z_scale = affineScale(inv_affine);
    for (auto &pt : landmarks)
    {
        const float x = inv_affine.at<float>(0, 0) * pt.x + inv_affine.at<float>(0, 1) * pt.y +
                        inv_affine.at<float>(0, 2);
        const float y = inv_affine.at<float>(1, 0) * pt.x + inv_affine.at<float>(1, 1) * pt.y +
                        inv_affine.at<float>(1, 2);
        pt.x = x;
        pt.y = y;
        pt.z *= z_scale;
    }
}

bool estimateAffineMatrix3d23d(const std::vector<FaceLandmark3d68Point> &moving,
                               cv::Mat &affine_p_3x4)
{
    if (moving.size() != FACE_LANDMARK_3D68_NUM)
        return false;

    cv::Mat x_homo(FACE_LANDMARK_3D68_NUM, 4, CV_32F);
    cv::Mat y_mat(FACE_LANDMARK_3D68_NUM, 3, CV_32F);
    for (int i = 0; i < FACE_LANDMARK_3D68_NUM; ++i)
    {
        x_homo.at<float>(i, 0) = MEANSHAPE_68[i][0];
        x_homo.at<float>(i, 1) = MEANSHAPE_68[i][1];
        x_homo.at<float>(i, 2) = MEANSHAPE_68[i][2];
        x_homo.at<float>(i, 3) = 1.f;

        y_mat.at<float>(i, 0) = moving[static_cast<size_t>(i)].x;
        y_mat.at<float>(i, 1) = moving[static_cast<size_t>(i)].y;
        y_mat.at<float>(i, 2) = moving[static_cast<size_t>(i)].z;
    }

    cv::Mat coeff;
    if (!cv::solve(x_homo, y_mat, coeff, cv::DECOMP_SVD))
        return false;

    affine_p_3x4 = coeff.t(); // 3 x 4
    return true;
}

bool decomposePose(const cv::Mat &p_3x4, FaceHeadPose &pose)
{
    if (p_3x4.rows != 3 || p_3x4.cols != 4)
        return false;

    cv::Mat r1 = p_3x4.row(0).colRange(0, 3);
    cv::Mat r2 = p_3x4.row(1).colRange(0, 3);
    const float n1 = static_cast<float>(cv::norm(r1));
    const float n2 = static_cast<float>(cv::norm(r2));
    if (n1 < 1e-6f || n2 < 1e-6f)
        return false;

    const cv::Mat r1n = r1 / n1;
    const cv::Mat r2n = r2 / n2;
    cv::Mat r3n = r1n.cross(r2n);

    cv::Mat R(3, 3, CV_32F);
    r1n.copyTo(R.row(0));
    r2n.copyTo(R.row(1));
    r3n.reshape(1, 1).copyTo(R.row(2));

    const float sy = std::sqrt(R.at<float>(0, 0) * R.at<float>(0, 0) + R.at<float>(1, 0) * R.at<float>(1, 0));
    constexpr float kRad2Deg = 57.2957795f;
    float rx = 0.f;
    float ry = 0.f;
    float rz = 0.f;

    if (sy >= 1e-6f)
    {
        rx = std::atan2(R.at<float>(2, 1), R.at<float>(2, 2));
        ry = std::atan2(-R.at<float>(2, 0), sy);
        rz = std::atan2(R.at<float>(1, 0), R.at<float>(0, 0));
    }
    else
    {
        rx = std::atan2(-R.at<float>(1, 2), R.at<float>(1, 1));
        ry = std::atan2(-R.at<float>(2, 0), sy);
        rz = 0.f;
    }

    pose.pitch = rx * kRad2Deg;
    pose.yaw = ry * kRad2Deg;
    pose.roll = rz * kRad2Deg;
    return true;
}

} // namespace

FaceLandmark3d68::FaceLandmark3d68() = default;

FaceLandmark3d68::~FaceLandmark3d68() { net.clear(); }

int FaceLandmark3d68::loadModel(const char *paramPath, const char *binPath, bool useGPU)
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

int FaceLandmark3d68::detect(const cv::Mat &srcImg, const ScrfdFaceBox &box,
                              std::vector<FaceLandmark3d68Point> &landmarks, FaceHeadPose *pose)
{
    landmarks.clear();
    if (pose != nullptr)
        *pose = FaceHeadPose{};

    if (srcImg.empty())
        return -1;

    const float bw = box.x2 - box.x1;
    const float bh = box.y2 - box.y1;
    if (bw <= 0.f || bh <= 0.f)
        return -1;

    const cv::Point2f center((box.x1 + box.x2) * 0.5f, (box.y1 + box.y2) * 0.5f);
    const float scale = static_cast<float>(inputSize) / (std::max(bw, bh) * 1.5f);

    const cv::Mat affine = buildCropAffine(center, scale, inputSize);
    cv::Mat cropped;
    cv::warpAffine(srcImg, cropped, affine, cv::Size(inputSize, inputSize), cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    ncnn::Mat in =
        ncnn::Mat::from_pixels(cropped.data, ncnn::Mat::PIXEL_BGR2RGB, inputSize, inputSize);

    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", in);

    ncnn::Mat out;
    ex.extract("out0", out);

    constexpr int kRawPointCount = 1103;
    constexpr int kOutputDim = kRawPointCount * 3;
    if (out.w < kOutputDim)
        return -1;

    const float *ptr = out;
    const int offset = (kRawPointCount - FACE_LANDMARK_3D68_NUM) * 3;
    const float half = static_cast<float>(inputSize) * 0.5f;

    landmarks.resize(FACE_LANDMARK_3D68_NUM);
    for (int i = 0; i < FACE_LANDMARK_3D68_NUM; ++i)
    {
        const int base = offset + i * 3;
        float x = (ptr[base + 0] + 1.f) * half;
        float y = (ptr[base + 1] + 1.f) * half;
        float z = ptr[base + 2] * half;
        landmarks[static_cast<size_t>(i)] = {x, y, z};
    }

    cv::Mat inv_affine;
    cv::invertAffineTransform(affine, inv_affine);
    mapLandmarks3dToOriginal(inv_affine, landmarks);

    const int width = srcImg.cols;
    const int height = srcImg.rows;
    for (auto &pt : landmarks)
    {
        pt.x = std::max(0.f, std::min(pt.x, static_cast<float>(width - 1)));
        pt.y = std::max(0.f, std::min(pt.y, static_cast<float>(height - 1)));
    }

    if (pose != nullptr)
    {
        cv::Mat p_3x4;
        if (estimateAffineMatrix3d23d(landmarks, p_3x4))
            decomposePose(p_3x4, *pose);
    }
    return 0;
}
