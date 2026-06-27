/**
 * @file face_detect_main.cpp
 * @brief SCRFD 人脸检测 PC 端测试
 *
 * 功能：
 *   - 对单张图片或文件夹（递归）做人脸检测
 *   - 绘制人脸框 + 5 关键点，保存可视化结果
 *   - 打印 read / detect / vis+save 各阶段耗时
 *
 * 模型：models/face/det_500m-opt.param / .bin
 *
 * 编译：make -j face_detect_main
 *
 * 用法：
 *   ./face_detect_main <图片或文件夹> [输出目录]
 *
 * 输出：
 *   <输出目录>/run_<YYYYMMDD_HHMMSS>/  按输入路径结构保存 jpg
 *   默认输出目录：result_face/
 *
 * 快捷脚本：
 *   AlgProject/scripts/face/test_face_detect.sh <图片或文件夹>
 */

#include "face_detect_scrfd.h"
#include "demo_benchmark.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

enum class InputKind
{
    ImageFile,
    ImageDir,
    NotFound,
};

static bool hasImageExtension(const std::string &filename)
{
    const size_t dot = filename.find_last_of('.');
    if (dot == std::string::npos)
        return false;

    std::string ext = filename.substr(dot);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".webp";
}

static void collectImagesRecursive(const std::string &dir, std::vector<std::string> &paths)
{
    DIR *dp = opendir(dir.c_str());
    if (!dp)
        return;

    while (const dirent *entry = readdir(dp))
    {
        if (std::strcmp(entry->d_name, ".") == 0 || std::strcmp(entry->d_name, "..") == 0)
            continue;

        const std::string full_path = dir + "/" + entry->d_name;
        struct stat st{};
        if (stat(full_path.c_str(), &st) != 0)
            continue;

        if (S_ISDIR(st.st_mode))
            collectImagesRecursive(full_path, paths);
        else if (S_ISREG(st.st_mode) && hasImageExtension(entry->d_name))
            paths.push_back(full_path);
    }
    closedir(dp);
}

bool collectImagePaths(const std::string &input, std::vector<std::string> &paths, InputKind &kind)
{
    paths.clear();
    struct stat st{};
    if (stat(input.c_str(), &st) != 0)
    {
        kind = InputKind::NotFound;
        return false;
    }

    if (S_ISDIR(st.st_mode))
    {
        kind = InputKind::ImageDir;
        collectImagesRecursive(input, paths);
        std::sort(paths.begin(), paths.end());
        paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
        return !paths.empty();
    }

    if (S_ISREG(st.st_mode))
    {
        kind = InputKind::ImageFile;
        paths.push_back(input);
        return true;
    }

    kind = InputKind::NotFound;
    return false;
}

std::string normalizePath(const std::string &path)
{
    std::string out = path;
    while (!out.empty() && (out.back() == '/' || out.back() == '\\'))
        out.pop_back();
    return out;
}

std::string makeRunTimestamp()
{
    std::time_t now = std::time(nullptr);
    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &now);
#else
    localtime_r(&now, &tm_buf);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
}

void ensureDirectory(const std::string &dir)
{
    mkdir(dir.c_str(), 0755);
}

void ensureParentDirs(const std::string &file_path)
{
    for (size_t i = 1; i < file_path.size(); ++i)
    {
        if (file_path[i] != '/')
            continue;
        const std::string sub = file_path.substr(0, i);
        if (!sub.empty())
            mkdir(sub.c_str(), 0755);
    }
}

std::string replaceExtension(const std::string &path, const std::string &new_ext)
{
    const size_t slash = path.find_last_of("/\\");
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash))
        return path + new_ext;
    return path.substr(0, dot) + new_ext;
}

std::string relativeImagePath(const std::string &input_root, const std::string &image_path)
{
    const std::string root = normalizePath(input_root);
    if (image_path.size() > root.size() && image_path.compare(0, root.size(), root) == 0 &&
        image_path[root.size()] == '/')
        return image_path.substr(root.size() + 1);
    const size_t slash = image_path.find_last_of("/\\");
    return (slash == std::string::npos) ? image_path : image_path.substr(slash + 1);
}

std::string makeOutputPath(const std::string &run_dir, const std::string &input_root,
                           InputKind input_kind, const std::string &image_path)
{
    const std::string rel =
        (input_kind == InputKind::ImageDir) ? relativeImagePath(input_root, image_path)
                                            : relativeImagePath("", image_path);
    const std::string rel_face = replaceExtension(rel, "_face.jpg");
    return run_dir + "/" + rel_face;
}

void drawFaceResults(cv::Mat &vis, const std::vector<ScrfdFaceBox> &boxes)
{
    const int min_side = std::min(vis.cols, vis.rows);
    const int line_thickness = std::max(2, min_side / 80);
    const int kps_radius = std::max(2, min_side / 100);
    const double font_scale = std::max(0.4, min_side / 400.0);

    for (const auto &box : boxes)
    {
        const cv::Point p1(static_cast<int>(box.x1), static_cast<int>(box.y1));
        const cv::Point p2(static_cast<int>(box.x2), static_cast<int>(box.y2));
        cv::rectangle(vis, p1, p2, cv::Scalar(0, 255, 0), line_thickness);

        std::ostringstream score_ss;
        score_ss << std::fixed << std::setprecision(2) << box.score;
        const std::string score_text = score_ss.str();
        int baseline = 0;
        cv::Size text_size =
            cv::getTextSize(score_text, cv::FONT_HERSHEY_SIMPLEX, font_scale, line_thickness, &baseline);
        cv::Point text_org(p1.x, std::max(text_size.height, p1.y));
        cv::rectangle(vis, cv::Point(text_org.x, text_org.y - text_size.height - baseline),
                        cv::Point(text_org.x + text_size.width, text_org.y + baseline),
                        cv::Scalar(0, 255, 0), cv::FILLED);
        cv::putText(vis, score_text, text_org, cv::FONT_HERSHEY_SIMPLEX, font_scale,
                    cv::Scalar(0, 0, 0), line_thickness, cv::LINE_AA);

        for (int k = 0; k < SCRFD_NUM_KPS; ++k)
        {
            const cv::Scalar color =
                (k == 0 || k == 3) ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
            cv::circle(vis, cv::Point(static_cast<int>(box.kps[k][0]),
                                      static_cast<int>(box.kps[k][1])),
                       kps_radius, color, -1, cv::LINE_AA);
            cv::circle(vis, cv::Point(static_cast<int>(box.kps[k][0]),
                                      static_cast<int>(box.kps[k][1])),
                       kps_radius + 1, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        }
    }
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <图片或文件夹> [输出目录]\n"
                  << "  自动识别图片/文件夹，文件夹会递归读取 jpg/png/bmp/webp\n"
                  << "  模型: models/face/det_500m-opt.param(.bin)\n"
                  << "  输出目录默认: result_face/\n";
        return 1;
    }

    const std::string input_path = argv[1];
    const std::string output_dir = (argc >= 3) ? argv[2] : "result_face";
    const std::string param_path = ALG_MODELS_DIR "/face/det_500m-opt.param";
    const std::string bin_path = ALG_MODELS_DIR "/face/det_500m-opt.bin";

    const double tick_freq = cv::getTickFrequency();

    const int64_t load_start = cv::getTickCount();
    FaceDetectScrfd detector;
    if (detector.loadModel(param_path.c_str(), bin_path.c_str()) != 0)
    {
        std::cerr << "FaceDetectScrfd::loadModel 失败，请检查模型路径\n";
        return 1;
    }
    const double load_ms = (cv::getTickCount() - load_start) * 1000.0 / tick_freq;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "det_500m 加载耗时: " << load_ms << " ms" << std::endl;

    std::vector<std::string> image_paths;
    InputKind input_kind = InputKind::NotFound;
    if (!collectImagePaths(input_path, image_paths, input_kind))
    {
        if (input_kind == InputKind::NotFound)
            std::cerr << "路径不存在或不可访问: " << input_path << std::endl;
        else
            std::cerr << "文件夹内未找到图片: " << input_path << std::endl;
        return 1;
    }

    const std::string input_root = normalizePath(input_path);
    if (input_kind == InputKind::ImageDir)
        std::cout << "输入类型: 文件夹，共 " << image_paths.size() << " 张图片" << std::endl;
    else
        std::cout << "输入类型: 单张图片" << std::endl;

    ensureDirectory(output_dir);
    const std::string run_dir = output_dir + "/run_" + makeRunTimestamp();
    ensureDirectory(run_dir);
    std::cout << "本次结果目录: " << run_dir << std::endl;

    for (const auto &image_path : image_paths)
    {
        cv::Mat warm = cv::imread(image_path);
        if (!warm.empty())
        {
            std::vector<ScrfdFaceBox> warm_boxes;
            const int64_t warm_start = cv::getTickCount();
            detector.detection(warm, warm_boxes);
            std::cout << "模型预热: " << demo_tick_ms(warm_start) << " ms（不计入统计）" << std::endl;
            break;
        }
    }

    int failed = 0;
    int processed = 0;
    double total_detect_ms = 0.0;
    double total_frame_ms = 0.0;
    DemoStatGate stat_gate;

    for (const auto &image_path : image_paths)
    {
        const int64_t frame_start = cv::getTickCount();

        const int64_t read_start = cv::getTickCount();
        cv::Mat frame = cv::imread(image_path);
        const double read_ms = (cv::getTickCount() - read_start) * 1000.0 / tick_freq;
        if (frame.empty())
        {
            std::cerr << "无法读取: " << image_path << std::endl;
            ++failed;
            continue;
        }

        const int64_t detect_start = cv::getTickCount();
        std::vector<ScrfdFaceBox> boxes;
        detector.detection(frame, boxes);
        const double detect_ms = (cv::getTickCount() - detect_start) * 1000.0 / tick_freq;
        ++processed;
        const bool count_stat = stat_gate.should_count();
        if (count_stat)
            total_detect_ms += detect_ms;

        const int64_t vis_start = cv::getTickCount();

        cv::Mat vis = frame.clone();
        drawFaceResults(vis, boxes);

        const std::string out_path =
            makeOutputPath(run_dir, input_root, input_kind, image_path);
        ensureParentDirs(out_path);
        const bool saved = cv::imwrite(out_path, vis);
        const double vis_ms = (cv::getTickCount() - vis_start) * 1000.0 / tick_freq;
        const double frame_ms = (cv::getTickCount() - frame_start) * 1000.0 / tick_freq;
        if (count_stat)
            total_frame_ms += frame_ms;

        std::cout << image_path << " -> " << boxes.size() << " 张人脸"
                  << " | read " << read_ms << " ms"
                  << ", detect " << detect_ms << " ms"
                  << ", vis+save " << vis_ms << " ms"
                  << ", total " << frame_ms << " ms" << demo_stat_tag(count_stat)
                  << " | save " << out_path << std::endl;

        if (!saved)
        {
            std::cerr << "保存失败: " << out_path << std::endl;
            ++failed;
        }
    }

    if (stat_gate.stat_count > 0)
    {
        std::cout << "检测平均耗时: " << (total_detect_ms / stat_gate.stat_count) << " ms/张"
                  << "，整帧平均: " << (total_frame_ms / stat_gate.stat_count)
                  << " ms/张（不含首帧）" << std::endl;
    }
    std::cout << "完成，结果目录: " << run_dir << std::endl;
    return failed > 0 ? 1 : 0;
}
