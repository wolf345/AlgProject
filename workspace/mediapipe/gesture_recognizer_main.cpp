/**
 * @file gesture_recognizer_main.cpp
 * @brief MediaPipe 手势识别 PC 端 demo
 *
 * 功能：
 *   - palm detection + hand landmark（21 点）
 *   - 预置手势分类（Closed_Fist / Open_Palm / Pointing_Up / Thumb_Up / Victory / ILoveYou 等）
 *
 * 模型：models/mediapipe/palm-lite-op + hand_lite-op
 *
 * 用法：
 *   ./gesture_recognizer_main <图片或文件夹> [输出目录]
 *
 * 输出：<输出目录>/<文件名>_gesture.jpg，默认 result_mediapipe_gesture/
 *
 * 模型下载：scripts/mediapipe/download_models.sh
 */

#include "gesture_recognizer_api.h"

#include <algorithm>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifndef ALG_MODELS_DIR
#define ALG_MODELS_DIR "models"
#endif

namespace {

static const int kSkeletonPairs[][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 4},       {0, 5},  {5, 6},  {6, 7},  {7, 8},
    {0, 9}, {9, 10}, {10, 11}, {11, 12}, {0, 13}, {13, 14}, {14, 15}, {15, 16},
    {0, 17}, {17, 18}, {18, 19}, {19, 20},
};

bool isDirectory(const std::string &path)
{
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

void collectImagePaths(const std::string &input, std::vector<std::string> &paths)
{
    paths.clear();
    if (!isDirectory(input))
    {
        paths.push_back(input);
        return;
    }

    std::string prefix = input;
    if (prefix.back() != '/')
        prefix += '/';

    static const char *patterns[] = {
        "*.jpg", "*.jpeg", "*.JPG", "*.JPEG", "*.png", "*.PNG",
        "*.bmp", "*.BMP", "*.webp", "*.WEBP",
    };
    for (const char *pat : patterns)
    {
        std::vector<cv::String> found;
        cv::glob(prefix + pat, found, false);
        for (const auto &f : found)
            paths.push_back(f);
    }
    std::sort(paths.begin(), paths.end());
    paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
}

std::string basenameNoExt(const std::string &path)
{
    const size_t slash = path.find_last_of("/\\");
    std::string name = (slash == std::string::npos) ? path : path.substr(slash + 1);
    const size_t dot = name.find_last_of('.');
    if (dot != std::string::npos)
        name = name.substr(0, dot);
    return name;
}

void ensureDirectory(const std::string &dir)
{
    struct stat st{};
    if (stat(dir.c_str(), &st) != 0)
        mkdir(dir.c_str(), 0755);
}

void drawHandSkeleton(cv::Mat &img, const MpHandResult &hand)
{
    static const cv::Scalar colors[] = {
        cv::Scalar(255, 48, 48), cv::Scalar(255, 99, 71), cv::Scalar(255, 140, 0),
        cv::Scalar(255, 215, 0), cv::Scalar(50, 205, 50),
    };

    for (size_t i = 0; i < sizeof(kSkeletonPairs) / sizeof(kSkeletonPairs[0]); ++i)
    {
        const int a = kSkeletonPairs[i][0];
        const int b = kSkeletonPairs[i][1];
        const cv::Point p1(static_cast<int>(hand.landmarks[a].x), static_cast<int>(hand.landmarks[a].y));
        const cv::Point p2(static_cast<int>(hand.landmarks[b].x), static_cast<int>(hand.landmarks[b].y));
        const cv::Scalar color = colors[std::min(i / 4, static_cast<size_t>(4))];
        cv::line(img, p1, p2, color, 2, cv::LINE_AA);
    }

    for (int i = 0; i < MP_HAND_NUM_LANDMARKS; ++i)
    {
        const cv::Point pt(static_cast<int>(hand.landmarks[i].x), static_cast<int>(hand.landmarks[i].y));
        cv::circle(img, pt, 3, cv::Scalar(0, 255, 255), -1, cv::LINE_AA);
    }

    std::vector<cv::Point> roi_poly;
    for (int i = 0; i < 4; ++i)
        roi_poly.emplace_back(static_cast<int>(hand.hand_roi[i].x), static_cast<int>(hand.hand_roi[i].y));
    cv::polylines(img, roi_poly, true, cv::Scalar(0, 0, 255), 1, cv::LINE_AA);
}

void drawResult(cv::Mat &img, const MpGestureResult &result)
{
    drawHandSkeleton(img, result.hand);

    std::ostringstream oss;
    oss << mpHandednessName(result.hand.handedness) << " | " << result.gesture_name
        << " (" << result.gesture_score << ")";
    const std::string label = oss.str();

    int baseline = 0;
    const cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &baseline);
    const cv::Point origin(10, 30);
    cv::rectangle(img, cv::Rect(origin.x - 2, origin.y - text_size.height - 4,
                                text_size.width + 4, text_size.height + baseline + 6),
                  cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(img, label, origin, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <图片或文件夹> [输出目录]\n";
        return 1;
    }

    const std::string input = argv[1];
    const std::string output_dir = (argc >= 3) ? argv[2] : "result_mediapipe_gesture";
    ensureDirectory(output_dir);

    const std::string palm_param = std::string(ALG_MODELS_DIR) + "/mediapipe/palm-lite-op.param";
    const std::string palm_bin = std::string(ALG_MODELS_DIR) + "/mediapipe/palm-lite-op.bin";
    const std::string landmark_param = std::string(ALG_MODELS_DIR) + "/mediapipe/hand_lite-op.param";
    const std::string landmark_bin = std::string(ALG_MODELS_DIR) + "/mediapipe/hand_lite-op.bin";

    GestureRecognizerAPI recognizer;
    if (!recognizer.Init(palm_param.c_str(), palm_bin.c_str(), landmark_param.c_str(),
                         landmark_bin.c_str(), false))
    {
        std::cerr << "模型加载失败，请先运行: scripts/mediapipe/download_models.sh\n";
        return 1;
    }
    recognizer.SetNumThreads(4);

    std::vector<std::string> image_paths;
    collectImagePaths(input, image_paths);
    if (image_paths.empty())
    {
        std::cerr << "未找到图片: " << input << "\n";
        return 1;
    }

    for (const std::string &path : image_paths)
    {
        cv::Mat img = cv::imread(path);
        if (img.empty())
        {
            std::cerr << "读取失败: " << path << "\n";
            continue;
        }

        std::vector<MpGestureResult> results;
        recognizer.Recognize(img, results);

        cv::Mat vis = img.clone();
        for (size_t i = 0; i < results.size(); ++i)
        {
            drawResult(vis, results[i]);
            cv::putText(vis, std::to_string(i), cv::Point(10, 60 + static_cast<int>(i) * 28),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 0), 2, cv::LINE_AA);
        }

        const std::string out_path = output_dir + "/" + basenameNoExt(path) + "_gesture.jpg";
        cv::imwrite(out_path, vis);
        std::cout << path << " -> " << out_path << " (hands=" << results.size() << ")\n";
        for (const auto &r : results)
            std::cout << "  " << mpHandednessName(r.hand.handedness) << " " << r.gesture_name
                      << " score=" << r.gesture_score << "\n";
    }

    return 0;
}
