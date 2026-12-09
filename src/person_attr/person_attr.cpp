#include "person_attr.h"

#include <algorithm>
#include <vector>

namespace {

float channel0(const ncnn::Mat &blob, int index)
{
    if (blob.c > index && blob.h >= 1 && blob.w >= 1)
        return blob.channel(index)[0];
    return blob[index];
}

cv::Vec3b dominantColor(const cv::Mat &image)
{
    if (image.empty())
        return cv::Vec3b(0, 0, 0);

    cv::Mat image32f;
    image.convertTo(image32f, CV_32F);
    image32f = image32f.reshape(1, image32f.rows * image32f.cols);
    int cluster_count = std::min(5, image32f.rows);
    if (cluster_count <= 1)
    {
        const cv::Scalar mean = cv::mean(image);
        return cv::Vec3b(static_cast<uchar>(mean[0]), static_cast<uchar>(mean[1]), static_cast<uchar>(mean[2]));
    }

    cv::Mat labels;
    cv::Mat centers;
    cv::kmeans(image32f, cluster_count, labels,
               cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 10, 1.0), 10,
               cv::KMEANS_PP_CENTERS, centers);
    centers.convertTo(centers, CV_8U);
    centers = centers.reshape(3, cluster_count);

    std::vector<int> freq(cluster_count, 0);
    for (int i = 0; i < labels.rows; ++i)
        freq[labels.at<int>(i)]++;
    const int best = static_cast<int>(std::max_element(freq.begin(), freq.end()) - freq.begin());
    return centers.at<cv::Vec3b>(best);
}

cv::Rect colorPatch(int px, int py, int cols, int rows)
{
    cv::Rect rect;
    rect.x = px - cols / 6;
    rect.y = py - rows / 10;
    rect.width = 2 * cols / 6;
    rect.height = 2 * rows / 8;
    return rect & cv::Rect(0, 0, cols, rows);
}

} // namespace

PersonAttr::PersonAttr() = default;

PersonAttr::~PersonAttr() { net.clear(); }

int PersonAttr::loadModel(const char *paramPath, const char *binPath, bool useGPU)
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

int PersonAttr::predict(const cv::Mat &personBgr, PersonAttrResult &result)
{
    result = PersonAttrResult{};
    if (personBgr.empty() || personBgr.cols < 2 || personBgr.rows < 2)
        return -1;

    cv::Mat resized;
    cv::resize(personBgr, resized, cv::Size(PERSON_ATTR_INPUT_W, PERSON_ATTR_INPUT_H), 0, 0, cv::INTER_LINEAR);

    ncnn::Mat in = ncnn::Mat::from_pixels(resized.data, ncnn::Mat::PIXEL_BGR, PERSON_ATTR_INPUT_W, PERSON_ATTR_INPUT_H);
    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", in);

    ncnn::Mat attr;
    ncnn::Mat top;
    ncnn::Mat bottom;
    if (ex.extract("out0", attr) != 0 || ex.extract("out1", top) != 0 || ex.extract("out2", bottom) != 0)
        return -1;
    if (attr.c < PERSON_ATTR_NUM && attr.w < PERSON_ATTR_NUM)
        return -1;
    if ((top.c < 2 && top.w < 2) || (bottom.c < 2 && bottom.w < 2))
        return -1;

    for (int i = 0; i < PERSON_ATTR_NUM; ++i)
        result.prob[i] = channel0(attr, i);

    result.top_x = channel0(top, 0);
    result.top_y = channel0(top, 1);
    result.bottom_x = channel0(bottom, 0);
    result.bottom_y = channel0(bottom, 1);

    const int cols = personBgr.cols;
    const int rows = personBgr.rows;
    const int top_px = std::max(0, std::min(cols - 1, static_cast<int>(result.top_x * cols)));
    const int top_py = std::max(0, std::min(rows - 1, static_cast<int>(result.top_y * rows)));
    const int bot_px = std::max(0, std::min(cols - 1, static_cast<int>(result.bottom_x * cols)));
    const int bot_py = std::max(0, std::min(rows - 1, static_cast<int>(result.bottom_y * rows)));

    const cv::Rect top_rect = colorPatch(top_px, top_py, cols, rows);
    const cv::Rect bot_rect = colorPatch(bot_px, bot_py, cols, rows);
    if (top_rect.area() > 0)
    {
        result.top_color = dominantColor(personBgr(top_rect));
        result.has_top_color = true;
    }
    if (bot_rect.area() > 0)
    {
        result.bottom_color = dominantColor(personBgr(bot_rect));
        result.has_bottom_color = true;
    }
    result.valid = true;
    return 0;
}
