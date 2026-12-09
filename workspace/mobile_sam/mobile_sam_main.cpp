/**
 * @file mobile_sam_main.cpp
 * @brief MobileSAM 点提示分割 PC demo
 *
 * 用法:
 *   mobile_sam_main <图片或文件夹> [输出路径或目录] [x] [y]
 *
 * 默认在图像中心点一个前景点。
 */
#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include "demo_benchmark.h"
#include "mobile_sam_api.h"

namespace {

bool tryParseFloat(const char *s, float &out)
{
    if (!s || !s[0])
        return false;
    char *end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s)
        return false;
    out = v;
    return true;
}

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

bool ensureDirectory(const std::string &dir)
{
    struct stat st{};
    if (stat(dir.c_str(), &st) == 0)
        return S_ISDIR(st.st_mode);
    return mkdir(dir.c_str(), 0755) == 0;
}

std::string defaultOutputPath(const std::string &input, bool dir_input)
{
    if (dir_input)
        return "result_mobile_sam";
    const size_t dot = input.find_last_of('.');
    if (dot == std::string::npos)
        return input + "_mobile_sam.jpg";
    return input.substr(0, dot) + "_mobile_sam.jpg";
}

std::string makeOutputFile(const std::string &output_root, bool dir_input, const std::string &image_path)
{
    if (!dir_input)
        return output_root;
    return output_root + "/" + basenameNoExt(image_path) + "_mobile_sam.jpg";
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <图片或文件夹> [输出路径或目录] [x] [y]\n"
                  << "  单张图片默认输出: <原名>_mobile_sam.jpg\n"
                  << "  文件夹默认输出目录: result_mobile_sam/\n"
                  << "  x,y 为原图坐标前景点，默认每张图中心\n";
        return 1;
    }

    const std::string input = argv[1];
    std::string output_root;
    float px = -1.f;
    float py = -1.f;
    const bool fixed_point = (argc >= 5);

    if (argc >= 3)
        output_root = argv[2];
    if (fixed_point)
    {
        tryParseFloat(argv[3], px);
        tryParseFloat(argv[4], py);
    }

    std::vector<std::string> image_paths;
    collectImagePaths(input, image_paths);
    if (image_paths.empty())
    {
        std::cerr << "未找到图片: " << input << "\n";
        return 1;
    }

    const bool dir_input = isDirectory(input);
    if (output_root.empty())
        output_root = defaultOutputPath(input, dir_input);
    if (dir_input && !ensureDirectory(output_root))
    {
        std::cerr << "创建输出目录失败: " << output_root << "\n";
        return 1;
    }

    MobileSamAPI api;
    const int64_t load_start = cv::getTickCount();
    const int load_ret = api.load();
    if (load_ret != 0)
    {
        std::cerr << "模型加载失败 (" << load_ret << ")，请先执行:\n"
                  << "  scripts/mobile_sam/download_models.sh\n"
                  << "  scripts/build/build_mnn_x86.sh（若尚未编译 MNN）\n";
        return 1;
    }
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "mobile_sam 模型加载: " << demo_tick_ms(load_start) << " ms\n";

    int failed = 0;
    int processed = 0;
    double total_ms = 0.0;
    DemoStatGate stat_gate;

    for (const auto &image_path : image_paths)
    {
        const int64_t frame_start = cv::getTickCount();
        cv::Mat bgr = cv::imread(image_path, cv::IMREAD_COLOR);
        if (bgr.empty())
        {
            std::cerr << "无法读取图片: " << image_path << "\n";
            failed++;
            continue;
        }

        float use_px = px;
        float use_py = py;
        if (!fixed_point)
        {
            use_px = bgr.cols * 0.5f;
            use_py = bgr.rows * 0.5f;
        }

        const int64_t set_start = cv::getTickCount();
        if (api.set_image(bgr) != 0)
        {
            std::cerr << "set_image 失败: " << image_path << "\n";
            failed++;
            continue;
        }

        std::vector<MobileSamPoint> points = {{use_px, use_py, 1}};
        MobileSamResult result;
        const int64_t pred_start = cv::getTickCount();
        const int pred_ret = api.predict(points, result);
        if (pred_ret != 0)
        {
            std::cerr << "predict 失败: " << image_path << " ret=" << pred_ret << "\n";
            failed++;
            continue;
        }

        api.draw(bgr, result);
        cv::circle(bgr, cv::Point((int)use_px, (int)use_py), 6, cv::Scalar(0, 0, 255), -1);

        const std::string output = makeOutputFile(output_root, dir_input, image_path);
        if (!cv::imwrite(output, bgr))
        {
            std::cerr << "保存失败: " << output << "\n";
            failed++;
            continue;
        }

        const double frame_ms = demo_tick_ms(frame_start);
        const bool count_stat = stat_gate.should_count();
        if (count_stat)
            total_ms += frame_ms;
        ++processed;

        std::cout << "[" << processed << "/" << image_paths.size() << "] "
                  << basenameNoExt(image_path)
                  << " score=" << result.score
                  << " mask_index=" << result.mask_index
                  << " point=(" << use_px << "," << use_py << ")"
                  << " predict=" << demo_tick_ms(pred_start) << " ms"
                  << " -> " << output << " | " << frame_ms << " ms"
                  << demo_stat_tag(count_stat) << "\n";
    }

    if (stat_gate.stat_count > 0)
        std::cout << "平均耗时: " << (total_ms / stat_gate.stat_count)
                  << " ms/张（不含首帧）\n";
    if (image_paths.size() > 1)
        std::cout << "完成 " << processed << "/" << image_paths.size()
                  << " 张，输出目录: " << output_root << "\n";

    return failed > 0 ? 1 : 0;
}
