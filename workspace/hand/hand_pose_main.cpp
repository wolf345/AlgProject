/**
 * @file hand_pose_main.cpp
 * @brief 手部检测 + MMPose RTMPose 21 关键点 PC 端 demo
 *
 * 模型：hand_detect_opt_0630 + hand-pose-m-opt / hand-pose-s-opt
 *
 * 编译：make -j hand_pose_main
 *
 * 用法：
 *   ./hand_pose_main <图片或文件夹> [输出目录] [m|s]
 *
 * 快捷脚本：scripts/hand/test_hand_pose.sh
 * 模型导出：scripts/hand/convert_hand_pose_pnnx.sh
 */

#include "hand_pose_detect_api.h"
#include "demo_benchmark.h"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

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

void drawHandBox(cv::Mat &frame, const TargetBox &box)
{
    cv::rectangle(frame, cv::Point(static_cast<int>(box.x1), static_cast<int>(box.y1)),
                  cv::Point(static_cast<int>(box.x2), static_cast<int>(box.y2)), cv::Scalar(255, 255, 0), 2);
    char text[64];
    snprintf(text, sizeof(text), "hand %.1f%%", box.score * 100.f);
    cv::putText(frame, text, cv::Point(static_cast<int>(box.x1), std::max(0, static_cast<int>(box.y1) - 5)),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 0), 1);
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <输入图片或文件夹> [输出目录] [m|s]\n"
                  << "  检测模型: models/hand/hand_detect_opt_0630.param(.bin)\n"
                  << "  关键点 m: models/hand/hand-pose-m-opt.param(.bin)\n"
                  << "  关键点 s: models/hand/hand-pose-s-opt.param(.bin)\n"
                  << "  输出目录默认: result_hand_pose/\n";
        return 1;
    }

    std::string output_dir = "result_hand_pose";
    HandPoseModelVariant variant = HandPoseModelVariant::M;
    if (argc >= 3)
    {
        const std::string arg2 = argv[2];
        if (arg2 == "m" || arg2 == "s")
            variant = (arg2 == "s") ? HandPoseModelVariant::S : HandPoseModelVariant::M;
        else
            output_dir = arg2;
    }
    if (argc >= 4)
    {
        const std::string arg3 = argv[3];
        if (arg3 == "m" || arg3 == "s")
            variant = (arg3 == "s") ? HandPoseModelVariant::S : HandPoseModelVariant::M;
    }

    const double tick_freq = cv::getTickFrequency();

    HandPoseDetectAPI api;
    api.set_power_save(2);
    api.set_num_threads(4);

    const int64_t load_start = cv::getTickCount();
    if (!api.load(variant, false))
    {
        std::cerr << "模型加载失败 (variant=" << api.variant_name() << ")，请先运行:\n"
                  << "  m: ./scripts/hand/convert_hand_pose_pnnx.sh m\n"
                  << "  s: ./scripts/hand/export_hand_pose_onnx.sh s && ./scripts/hand/convert_hand_pose_pnnx.sh s\n";
        return 1;
    }
    const double load_ms = (cv::getTickCount() - load_start) * 1000.0 / tick_freq;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "hand_pose_api 加载耗时: " << load_ms << " ms"
              << " | variant=" << api.variant_name() << std::endl;

    std::vector<std::string> image_paths;
    collectImagePaths(argv[1], image_paths);
    if (image_paths.empty())
    {
        std::cerr << "未找到图片: " << argv[1] << std::endl;
        return 1;
    }

    mkdir(output_dir.c_str(), 0755);

    for (const auto &image_path : image_paths)
    {
        cv::Mat warm = cv::imread(image_path);
        if (!warm.empty())
        {
            std::vector<HandPoseResult> warm_results;
            const int64_t warm_start = cv::getTickCount();
            api.detect_and_pose(warm, warm_results, 0.3f);
            std::cout << "模型预热: " << demo_tick_ms(warm_start) << " ms（不计入统计）" << std::endl;
            break;
        }
    }

    HandPoseRtm drawer;
    int failed = 0;
    int processed = 0;
    double total_ms = 0.0;
    DemoStatGate stat_gate;

    for (const auto &image_path : image_paths)
    {
        const int64_t frame_start = cv::getTickCount();
        cv::Mat frame = cv::imread(image_path);
        if (frame.empty())
        {
            std::cerr << "无法读取: " << image_path << std::endl;
            ++failed;
            continue;
        }

        std::vector<HandPoseResult> results;
        if (api.detect_and_pose(frame, results, 0.3f) != 0)
        {
            std::cerr << "推理失败: " << image_path << std::endl;
            ++failed;
            continue;
        }

        for (const auto &item : results)
        {
            drawHandBox(frame, item.box);
            drawer.draw(frame, item.landmarks);
        }

        const std::string out_path = output_dir + "/" + basenameNoExt(image_path) + "_hand_pose.jpg";
        cv::imwrite(out_path, frame);

        const double frame_ms = (cv::getTickCount() - frame_start) * 1000.0 / tick_freq;
        const bool count_stat = stat_gate.should_count();
        if (count_stat)
            total_ms += frame_ms;
        ++processed;
        std::cout << "[" << processed << "/" << image_paths.size() << "] "
                  << image_path << " -> " << out_path << " | hands=" << results.size()
                  << " | " << frame_ms << " ms" << demo_stat_tag(count_stat) << std::endl;
    }

    if (stat_gate.stat_count > 0)
        std::cout << "平均耗时: " << (total_ms / stat_gate.stat_count) << " ms/张（不含首帧）" << std::endl;
    if (failed > 0)
        std::cerr << "失败 " << failed << " 张" << std::endl;

    return failed > 0 ? 1 : 0;
}
