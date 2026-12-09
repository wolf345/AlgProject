/**
 * @file yolo_world_main.cpp
 * @brief YOLOv8-Worldv2 开放词汇检测 PC demo
 *
 * 用法:
 *   yolo_world_main <图片或文件夹> [输出路径或目录] [classes_csv] [score_thr] [nms_thr]
 *
 * classes_csv 示例: person,car,dog
 * 默认类别: person,car,bus
 */
#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include "demo_benchmark.h"
#include "yolo_world_api.h"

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
        return "result_yolo_world";
    const size_t dot = input.find_last_of('.');
    if (dot == std::string::npos)
        return input + "_yolo_world.jpg";
    return input.substr(0, dot) + "_yolo_world.jpg";
}

std::string makeOutputFile(const std::string &output_root, bool dir_input,
                         const std::string &image_path)
{
    if (!dir_input)
        return output_root;
    return output_root + "/" + basenameNoExt(image_path) + "_yolo_world.jpg";
}

std::vector<std::string> parseClassesCsv(const std::string &csv)
{
    std::vector<std::string> classes;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ','))
    {
        const size_t start = item.find_first_not_of(" \t");
        const size_t end = item.find_last_not_of(" \t");
        if (start == std::string::npos)
            continue;
        classes.push_back(item.substr(start, end - start + 1));
    }
    return classes;
}

bool looksLikeClassesCsv(const char *s)
{
    if (!s || !s[0])
        return false;
    float dummy = 0.f;
    if (tryParseFloat(s, dummy))
        return false;
    for (const char *p = s; *p; ++p)
    {
        if ((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') || *p == ',' || *p == ' ' || *p == '_')
            continue;
        return false;
    }
    return std::strchr(s, ',') != nullptr || std::isalpha((unsigned char)s[0]);
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0]
                  << " <图片或文件夹> [输出路径或目录] [classes_csv] [score_thr] [nms_thr]\n"
                  << "  classes_csv 示例: person,car,dog\n"
                  << "  默认类别: person,car,bus\n";
        return 1;
    }

    const std::string input = argv[1];
    std::string output_root;
    std::vector<std::string> classes = {"person", "car", "bus"};
    float score_thr = 0.25f;
    float nms_thr = 0.45f;

    int last = argc - 1;
    float tmp = 0.f;
    if (last >= 5 && tryParseFloat(argv[last], nms_thr))
    {
        last--;
        if (last >= 4 && tryParseFloat(argv[last], score_thr))
            last--;
    }
    if (last >= 3 && looksLikeClassesCsv(argv[last]))
    {
        classes = parseClassesCsv(argv[last]);
        last--;
    }
    if (last >= 2)
        output_root = argv[2];

    if (classes.empty())
    {
        std::cerr << "类别列表为空\n";
        return 1;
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

    YoloWorldAPI api;
    api.set_use_gpu(demo_ncnn_use_gpu());
    std::cout << "设置开放词汇类别: ";
    for (size_t i = 0; i < classes.size(); i++)
    {
        if (i)
            std::cout << ", ";
        std::cout << classes[i];
    }
    std::cout << "\n";

    const int64_t fuse_start = cv::getTickCount();
    const int set_ret = api.set_classes(classes);
    if (set_ret != 0)
    {
        std::cerr << "set_classes 失败 (" << set_ret << ")，请先执行:\n"
                  << "  scripts/yolo_world/download_models.sh\n";
        return 1;
    }
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "类别融合/模型加载耗时: " << demo_tick_ms(fuse_start) << " ms\n";

    for (const auto &image_path : image_paths)
    {
        cv::Mat warm = cv::imread(image_path, cv::IMREAD_COLOR);
        if (!warm.empty())
        {
            std::vector<YoloWorldObject> warm_objects;
            const int64_t warm_start = cv::getTickCount();
            api.detect(warm, warm_objects, score_thr, nms_thr);
            std::cout << "模型预热: " << demo_tick_ms(warm_start) << " ms（不计入统计）\n";
            break;
        }
    }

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

        std::vector<YoloWorldObject> objects;
        const int det_ret = api.detect(bgr, objects, score_thr, nms_thr);
        if (det_ret != 0)
        {
            std::cerr << "推理失败: " << image_path << " ret=" << det_ret << "\n";
            failed++;
            continue;
        }

        std::cout << "[" << processed + 1 << "/" << image_paths.size() << "] "
                  << basenameNoExt(image_path) << " 检测到 " << objects.size() << " 个目标\n";
        for (size_t i = 0; i < objects.size(); i++)
        {
            const auto &obj = objects[i];
            std::cout << "  [" << i << "] " << obj.class_name << " score=" << obj.score
                      << " rect=" << obj.rect.x << "," << obj.rect.y
                      << "," << obj.rect.width << "x" << obj.rect.height << "\n";
        }

        api.draw(bgr, objects);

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
        std::cout << "  -> " << output << " | " << frame_ms << " ms"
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
