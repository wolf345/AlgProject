/**
 * @file robust_scene_change_main.cpp
 * @brief RobustSceneChange 离线评测 / 可视化 demo（PC 端）
 *
 * 功能：
 *   - 对数据集按子文件夹做相邻帧 1v1 相似度对比
 *   - 或指定两张图片直接对比
 *   - 输出 Prev/Curr/Diff/Mask 拼接图及 summary.txt 统计
 *
 * 输出结构：
 *   robust_scene_change_result/run_<文件夹名>_<YYYYMMDD>_<HHMMSS>/
 *     similar/<子文件夹>/   — similarity >= threshold
 *     different/<子文件夹>/ — 有变化
 *     summary.txt
 *
 * 编译：CMake target robust_scene_change_main
 * 运行：
 *   ./robust_scene_change_main <图片文件夹> [skip_threshold] [输出目录]
 *   ./robust_scene_change_main <图片1> <图片2> [skip_threshold] [输出目录]
 */

#include "robust_scene_change.h"

#include <algorithm>
#include <ctime>
#include <dirent.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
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

void ensureDirectory(const std::string &dir)
{
    if (dir.empty())
        return;

    std::string path;
    for (size_t i = 0; i < dir.size(); ++i)
    {
        path.push_back(dir[i]);
        if (dir[i] == '/' && path.size() > 1)
            mkdir(path.c_str(), 0755);
    }
    mkdir(dir.c_str(), 0755);
}

void collectImagesInDirOnly(const std::string &dir, std::vector<std::string> &paths)
{
    paths.clear();
    std::string prefix = dir;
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

void collectImmediateSubdirs(const std::string &root, std::vector<std::string> &subdirs)
{
    subdirs.clear();
    DIR *dir = opendir(root.c_str());
    if (!dir)
        return;

    const std::string sep = root.empty() || root.back() == '/' ? "" : "/";
    while (const dirent *entry = readdir(dir))
    {
        const char *name = entry->d_name;
        if (name[0] == '.' && (name[1] == '\0' || (name[1] == '.' && name[2] == '\0')))
            continue;

        const std::string path = root + sep + name;
        if (isDirectory(path))
            subdirs.push_back(path);
    }
    closedir(dir);

    std::sort(subdirs.begin(), subdirs.end());
    subdirs.erase(std::unique(subdirs.begin(), subdirs.end()), subdirs.end());
}

std::string subdirName(const std::string &subdir_path)
{
    const size_t slash = subdir_path.find_last_of("/\\");
    return (slash == std::string::npos) ? subdir_path : subdir_path.substr(slash + 1);
}

void collectImagePathsImpl(const std::string &dir, std::vector<std::string> &paths)
{
    std::string prefix = dir;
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

    std::vector<cv::String> subdirs;
    cv::glob(prefix + "*", subdirs, false);
    for (const auto &entry : subdirs)
    {
        const std::string sub = entry;
        if (isDirectory(sub))
            collectImagePathsImpl(sub, paths);
    }
}

void collectImagePaths(const std::string &input, std::vector<std::string> &paths)
{
    paths.clear();
    if (!isDirectory(input))
    {
        paths.push_back(input);
        return;
    }

    collectImagePathsImpl(input, paths);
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

std::string basenameWithExt(const std::string &path)
{
    const size_t slash = path.find_last_of("/\\");
    return (slash == std::string::npos) ? path : path.substr(slash + 1);
}

cv::Mat toBgr(const cv::Mat &img)
{
    if (img.empty())
        return cv::Mat();
    if (img.channels() == 1)
    {
        cv::Mat bgr;
        cv::cvtColor(img, bgr, cv::COLOR_GRAY2BGR);
        return bgr;
    }
    return img.clone();
}

cv::Mat resizeToHeight(const cv::Mat &img, int height)
{
    if (img.empty() || height <= 0)
        return img;
    const int width = std::max(1, img.cols * height / img.rows);
    cv::Mat out;
    cv::resize(img, out, cv::Size(width, height));
    return out;
}

cv::Size measureTextBlock(const std::string &text, double scale, int thickness, int line_gap)
{
    int max_w = 0;
    int total_h = 0;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line))
    {
        int baseline = 0;
        const cv::Size sz =
            cv::getTextSize(line, cv::FONT_HERSHEY_SIMPLEX, scale, thickness, &baseline);
        max_w = std::max(max_w, sz.width);
        total_h += sz.height + baseline + line_gap;
    }
    return cv::Size(max_w, std::max(0, total_h - line_gap));
}

void drawTextOutlined(cv::Mat &img, const std::string &text, cv::Point origin, double scale,
                      const cv::Scalar &color, int thickness = 2)
{
    cv::putText(img, text, origin, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0),
                thickness + 2, cv::LINE_AA);
    cv::putText(img, text, origin, cv::FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv::LINE_AA);
}

void drawTextBar(cv::Mat &img, const std::string &text, int bar_h, const cv::Scalar &fg,
                 const cv::Scalar &bar_bg, double scale = 0.85)
{
    if (img.empty())
        return;

    cv::Mat bar = img.clone();
    cv::rectangle(bar, cv::Point(0, 0), cv::Point(img.cols, bar_h), bar_bg, cv::FILLED);
    cv::addWeighted(bar, 0.82, img, 0.18, 0, img);
    drawTextOutlined(img, text, cv::Point(12, bar_h - 10), scale, fg, 2);
}

void drawCornerLabel(cv::Mat &img, const std::string &text)
{
    drawTextBar(img, text, 38, cv::Scalar(255, 255, 255), cv::Scalar(20, 20, 20), 0.9);
}

void drawMultilineText(cv::Mat &img, const std::string &text, cv::Point origin, double scale,
                       const cv::Scalar &color, int thickness = 2, int line_gap = 8)
{
    int y = origin.y;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line))
    {
        if (line.empty())
        {
            y += static_cast<int>(16 * scale);
            continue;
        }

        cv::Scalar line_color = color;
        if (line.rfind("VERDICT:", 0) == 0)
            line_color = cv::Scalar(100, 255, 255);
        else if (line.rfind("prev:", 0) == 0 || line.rfind("curr:", 0) == 0)
            line_color = cv::Scalar(120, 220, 255);
        else if (line.find("HIT") != std::string::npos)
            line_color = cv::Scalar(80, 160, 255);
        else if (line.rfind("[", 0) == 0)
            line_color = cv::Scalar(180, 255, 180);

        int baseline = 0;
        const cv::Size line_sz =
            cv::getTextSize(line, cv::FONT_HERSHEY_SIMPLEX, scale, thickness, &baseline);
        drawTextOutlined(img, line, cv::Point(origin.x, y), scale, line_color, thickness);
        y += line_sz.height + baseline + line_gap;
    }
}

void padToWidth(cv::Mat &img, int width)
{
    if (img.empty() || img.cols >= width)
        return;
    cv::Mat padded(img.rows, width, CV_8UC3, cv::Scalar(0, 0, 0));
    img.copyTo(padded(cv::Rect(0, 0, img.cols, img.rows)));
    img = padded;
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

/** run_<输入文件夹名>_<YYYYMMDD>_<HHMMSS>，如 run_20260518-20260529_20260529_171505 */
std::string makeRunDirName(const std::string &input_path, const std::string &input_path2 = "")
{
    const std::string stamp = makeRunTimestamp();
    if (!input_path2.empty())
        return "run_" + basenameNoExt(input_path) + "_vs_" + basenameNoExt(input_path2) + "_" + stamp;

    std::string folder = subdirName(input_path);
    while (!folder.empty() && folder.back() == '/')
        folder.pop_back();
    if (folder.empty())
        folder = "dataset";
    return "run_" + folder + "_" + stamp;
}

/** 单次 run 的输出目录（similar / different 分类） */
struct OutputDirs
{
    std::string root;
    std::string similar;
    std::string different;
};

/** 单个子文件夹的统计 */
struct SubfolderStats
{
    std::string name;
    int similar = 0;
    int different = 0;
    int pairs = 0;
    int save_fail = 0;
    float sim_min = 1.f;
    float sim_max = 0.f;
    float sim_sum = 0.f;
};

/** 整次 run 的汇总统计，写入 summary.txt */
struct RunStats
{
    int similar_total = 0;
    int different_total = 0;
    int pairs_total = 0;
    int save_fail_total = 0;
    float sim_min = 1.f;
    float sim_max = 0.f;
    float sim_sum = 0.f;
    std::vector<SubfolderStats> subfolders;

    void recordPair(const std::string &subdir_name, bool is_similar, float similarity, bool saved)
    {
        if (pairs_total == 0)
        {
            sim_min = similarity;
            sim_max = similarity;
        }
        else
        {
            sim_min = std::min(sim_min, similarity);
            sim_max = std::max(sim_max, similarity);
        }
        sim_sum += similarity;
        ++pairs_total;
        if (is_similar)
            ++similar_total;
        else
            ++different_total;
        if (!saved)
            ++save_fail_total;

        SubfolderStats *sf = nullptr;
        if (!subdir_name.empty())
        {
            for (auto &item : subfolders)
            {
                if (item.name == subdir_name)
                {
                    sf = &item;
                    break;
                }
            }
            if (!sf)
            {
                subfolders.push_back(SubfolderStats{subdir_name});
                sf = &subfolders.back();
            }
        }

        if (!sf)
            return;

        if (sf->pairs == 0)
        {
            sf->sim_min = similarity;
            sf->sim_max = similarity;
        }
        else
        {
            sf->sim_min = std::min(sf->sim_min, similarity);
            sf->sim_max = std::max(sf->sim_max, similarity);
        }
        sf->sim_sum += similarity;
        ++sf->pairs;
        if (is_similar)
            ++sf->similar;
        else
            ++sf->different;
        if (!saved)
            ++sf->save_fail;
    }

    float simMean() const
    {
        return pairs_total > 0 ? sim_sum / pairs_total : 0.f;
    }
};

std::string formatRunSummary(const RunStats &stats, const std::string &input_path,
                             float skip_threshold, const OutputDirs &dirs,
                             const RobustSceneChange &detector)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "========== RobustSceneChange Summary ==========\n"
        << "input:           " << input_path << "\n"
        << "output:          " << dirs.root << "\n"
        << "skip_threshold:  " << skip_threshold << "\n"
        << "downscale:       " << detector.getDownscaleWidth() << "\n"
        << "mean_ref:        " << detector.getMeanDiffRef() << "\n"
        << "ratio_ref:       " << detector.getMotionRatioRef() << "\n"
        << "edge_ref:        " << detector.getEdgeMeanDiffRef() << "\n"
        << "area_ref:        " << detector.getMaxRegionAreaRef() << "\n"
        << "\n"
        << "[Overall]\n"
        << "total_pairs:     " << stats.pairs_total << "\n"
        << "similar:         " << stats.similar_total;
    if (stats.pairs_total > 0)
        oss << "  (" << std::setprecision(2)
            << (100.f * stats.similar_total / stats.pairs_total) << "%)";
    oss << std::setprecision(4) << "\n"
        << "different:       " << stats.different_total;
    if (stats.pairs_total > 0)
        oss << "  (" << std::setprecision(2)
            << (100.f * stats.different_total / stats.pairs_total) << "%)";
    oss << std::setprecision(4) << "\n"
        << "similarity:      min=" << stats.sim_min << "  max=" << stats.sim_max
        << "  mean=" << stats.simMean() << "\n"
        << "save_fail:       " << stats.save_fail_total << "\n";

    if (!stats.subfolders.empty())
    {
        oss << "\n[Per Subfolder]\n";
        for (const auto &sf : stats.subfolders)
        {
            const float mean = sf.pairs > 0 ? sf.sim_sum / sf.pairs : 0.f;
            oss << sf.name << ": pairs=" << sf.pairs << "  similar=" << sf.similar
                << "  different=" << sf.different << "  sim[min/mean/max]=" << sf.sim_min << "/"
                << mean << "/" << sf.sim_max;
            if (sf.save_fail > 0)
                oss << "  save_fail=" << sf.save_fail;
            oss << "\n";
        }
    }

    oss << "\n[Output Paths]\n"
        << "similar:   " << dirs.similar << "\n"
        << "different: " << dirs.different << "\n"
        << "===============================================\n";
    return oss.str();
}

void saveRunSummary(const RunStats &stats, const std::string &input_path, float skip_threshold,
                    const OutputDirs &dirs, const RobustSceneChange &detector)
{
    const std::string text =
        formatRunSummary(stats, input_path, skip_threshold, dirs, detector);
    std::cout << "\n" << text;

    const std::string summary_path = dirs.root + "/summary.txt";
    std::ofstream ofs(summary_path);
    if (ofs)
    {
        ofs << text;
        std::cout << "统计已保存: " << summary_path << "\n";
    }
    else
    {
        std::cerr << "统计保存失败: " << summary_path << "\n";
    }
}

OutputDirs prepareOutputDirs(const std::string &output_root, const std::string &run_dir_name)
{
    std::string root = output_root;
    if (root.back() == '/')
        root.pop_back();

    OutputDirs dirs;
    dirs.root = root + "/" + run_dir_name;
    dirs.similar = dirs.root + "/similar";
    dirs.different = dirs.root + "/different";
    ensureDirectory(dirs.root.c_str());
    ensureDirectory(dirs.similar.c_str());
    ensureDirectory(dirs.different.c_str());
    return dirs;
}

std::string categoryDir(const OutputDirs &dirs, bool is_similar, const std::string &subdir_name = "")
{
    std::string base = is_similar ? dirs.similar : dirs.different;
    if (subdir_name.empty())
        return base;
    return base + "/" + subdir_name;
}

bool parseOptionalFloat(const std::string &s, float &value)
{
    try
    {
        size_t pos = 0;
        const float v = std::stof(s, &pos);
        if (pos != s.size())
            return false;
        value = v;
        return true;
    }
    catch (...)
    {
        return false;
    }
}

/** demo 默认参数，与售卖机门控推荐值一致 */
void configureDetector(RobustSceneChange &detector)
{
    detector.setDownscaleWidth(160);
    detector.setPixelThreshold(20);
    detector.setBlurSize(5);
    detector.setUseMorphology(true);
    detector.setUseEdgeDiff(true);
    detector.setMinArea(40);
    detector.setMeanDiffRef(12.f);
    detector.setMotionRatioRef(0.03f);
    detector.setEdgeMeanDiffRef(8.f);
    detector.setMaxRegionAreaRef(300.f);
}

std::string formatMetricsText(const RobustSceneChangeResult &result, const RobustSceneChange &detector,
                              float skip_threshold, bool is_similar)
{
    const auto hit = [](float value, float ref) {
        return value >= ref ? "HIT" : "ok";
    };

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "VERDICT: " << (is_similar ? "SIMILAR (skip detect)" : "DIFFERENT (run detect)") << "\n"
        << "similarity=" << result.similarity << "  skip_threshold=" << skip_threshold << "\n"
        << "\n"
        << "[Refs / Metrics]\n"
        << "mean_diff:      " << result.mean_diff << "  ref=" << detector.getMeanDiffRef()
        << "  " << hit(result.mean_diff, detector.getMeanDiffRef()) << "\n"
        << "motion_ratio:   " << result.motion_ratio << "  ref=" << detector.getMotionRatioRef()
        << "  " << hit(result.motion_ratio, detector.getMotionRatioRef()) << "\n"
        << "edge_mean_diff: " << result.edge_mean_diff << "  ref=" << detector.getEdgeMeanDiffRef()
        << "  " << hit(result.edge_mean_diff, detector.getEdgeMeanDiffRef()) << "\n"
        << "max_region:     " << result.max_region_area
        << "  ref=" << static_cast<int>(detector.getMaxRegionAreaRef()) << "  "
        << hit(static_cast<float>(result.max_region_area), detector.getMaxRegionAreaRef()) << "\n"
        << "\n"
        << "[Detector Config]\n"
        << "downscale_w=" << detector.getDownscaleWidth()
        << "  pixel_thr=" << detector.getPixelThreshold()
        << "  blur=" << detector.getBlurSize()
        << "  morph=" << (detector.getUseMorphology() ? "on" : "off")
        << "  edge=" << (detector.getUseEdgeDiff() ? "on" : "off")
        << "  min_area=" << detector.getMinArea()
        << "  motion_pixels=" << result.motion_pixel_count
        << "  boxes=" << result.change_boxes.size();
    return oss.str();
}

void drawVerdictBanner(cv::Mat &banner, bool is_similar, float similarity, float skip_threshold)
{
    const cv::Scalar bg = is_similar ? cv::Scalar(40, 130, 40) : cv::Scalar(40, 40, 170);
    const cv::Scalar fg = cv::Scalar(255, 255, 255);
    banner.setTo(bg);

    std::ostringstream title;
    title << std::fixed << std::setprecision(3);
    title << (is_similar ? "SIMILAR  |  skip detect" : "DIFFERENT  |  run detect")
          << "     sim=" << similarity << "     thr=" << skip_threshold;
    drawTextOutlined(banner, title.str(), cv::Point(16, banner.rows - 16), 0.95, fg, 2);
}

void drawGridBorder(cv::Mat &grid, bool is_similar, int thickness = 5)
{
    const cv::Scalar color = is_similar ? cv::Scalar(0, 230, 0) : cv::Scalar(0, 0, 255);
    cv::rectangle(grid, cv::Point(0, 0), cv::Point(grid.cols - 1, grid.rows - 1), color, thickness);
}

cv::Mat drawResult(const cv::Mat &frame, const RobustSceneChangeResult &result, bool is_similar)
{
    cv::Mat vis = frame.clone();
    if (vis.channels() == 1)
        cv::cvtColor(vis, vis, cv::COLOR_GRAY2BGR);

    for (const auto &box : result.change_boxes)
        cv::rectangle(vis, box, cv::Scalar(0, 255, 0), 2);

    std::ostringstream tag;
    tag << std::fixed << std::setprecision(3)
        << (is_similar ? "SIMILAR  sim=" : "DIFFERENT  sim=") << result.similarity;
    const cv::Scalar bar_bg = is_similar ? cv::Scalar(30, 110, 30) : cv::Scalar(30, 30, 120);
    drawTextBar(vis, tag.str(), 42, cv::Scalar(255, 255, 255), bar_bg, 0.95);
    return vis;
}

cv::Mat makeCompareComposite(const cv::Mat &prev, const cv::Mat &curr,
                             const RobustSceneChangeResult &result, const RobustSceneChange &detector,
                             float skip_threshold, bool is_similar, const std::string &prev_path,
                             const std::string &curr_path)
{
    const int cell_h = 280;

    cv::Mat prev_panel = resizeToHeight(toBgr(prev), cell_h);
    cv::Mat curr_panel = resizeToHeight(drawResult(curr, result, is_similar), cell_h);

    cv::Mat diff_gray = resizeToHeight(result.diff, cell_h);
    cv::Mat diff_panel;
    if (!diff_gray.empty())
        cv::applyColorMap(diff_gray, diff_panel, cv::COLORMAP_JET);
    else
        diff_panel = cv::Mat(cell_h, cell_h, CV_8UC3, cv::Scalar(0, 0, 0));

    cv::Mat mask_panel = resizeToHeight(toBgr(result.mask), cell_h);

    drawCornerLabel(prev_panel, "Prev");
    drawCornerLabel(curr_panel, "Curr + Boxes");
    drawCornerLabel(diff_panel, "Diff (downscaled)");
    drawCornerLabel(mask_panel, "Mask (adaptive)");

    const int max_w = std::max({prev_panel.cols, curr_panel.cols, diff_panel.cols, mask_panel.cols});
    padToWidth(prev_panel, max_w);
    padToWidth(curr_panel, max_w);
    padToWidth(diff_panel, max_w);
    padToWidth(mask_panel, max_w);

    cv::Mat top_row;
    cv::Mat bottom_row;
    cv::Mat grid;
    cv::hconcat(prev_panel, curr_panel, top_row);
    cv::hconcat(diff_panel, mask_panel, bottom_row);
    cv::vconcat(top_row, bottom_row, grid);
    drawGridBorder(grid, is_similar);

    std::ostringstream oss;
    oss << formatMetricsText(result, detector, skip_threshold, is_similar) << "\n"
        << "prev: " << basenameWithExt(prev_path) << "\n"
        << "curr: " << basenameWithExt(curr_path);

    const int verdict_h = 56;
    const double info_scale = 0.58;
    const int info_pad_x = 16;
    const int info_pad_y = 28;
    const cv::Size info_sz = measureTextBlock(oss.str(), info_scale, 2, 10);
    const int panel_h = std::max(260, info_sz.height + info_pad_y * 2);

    cv::Mat verdict_banner(verdict_h, grid.cols, CV_8UC3);
    drawVerdictBanner(verdict_banner, is_similar, result.similarity, skip_threshold);

    cv::Mat info_panel(panel_h, grid.cols, CV_8UC3, cv::Scalar(18, 18, 18));
    cv::rectangle(info_panel, cv::Point(0, 0), cv::Point(info_panel.cols - 1, info_panel.rows - 1),
                  cv::Scalar(70, 70, 70), 1);
    drawMultilineText(info_panel, oss.str(), cv::Point(info_pad_x, info_pad_y), info_scale,
                      cv::Scalar(235, 235, 235), 2, 10);

    cv::Mat body;
    cv::vconcat(verdict_banner, grid, body);

    cv::Mat composite;
    cv::vconcat(body, info_panel, composite);
    return composite;
}

bool saveCompareComposite(const std::string &out_path, const cv::Mat &prev, const cv::Mat &curr,
                          const RobustSceneChangeResult &result, const RobustSceneChange &detector,
                          float skip_threshold, bool is_similar, const std::string &prev_path,
                          const std::string &curr_path)
{
    const cv::Mat composite =
        makeCompareComposite(prev, curr, result, detector, skip_threshold, is_similar, prev_path,
                             curr_path);
    return !composite.empty() && cv::imwrite(out_path, composite);
}

void printUsage(const char *prog)
{
    std::cerr << "用法:\n"
              << "  " << prog << " <图片文件夹> [skip_threshold] [输出目录]\n"
              << "  " << prog << " <图片1> <图片2> [skip_threshold] [输出目录]\n"
              << "\n"
              << "  skip_threshold: 相似度门控阈值 [0,1]，默认 0.92\n"
              << "                  similarity >= threshold -> similar (skip detect)\n"
              << "  输出目录: <out>/run_<文件夹名>_<YYYYMMDD>_<HHMMSS>/\n"
              << "    例: run_20260518-20260529_20260529_171505/\n"
              << "    similar/<子文件夹>/  different/<子文件夹>/\n";
}

RunStats runOnImageList(RobustSceneChange &detector, const std::vector<std::string> &paths,
                        const OutputDirs &dirs, float skip_threshold,
                        const std::string &subdir_name = "")
{
    RunStats stats;
    if (paths.empty())
        return stats;

    cv::Mat prev_frame;
    std::string prev_path;

    const std::string prefix = subdir_name.empty() ? "" : ("[" + subdir_name + "] ");

    for (size_t i = 0; i < paths.size(); ++i)
    {
        cv::Mat frame = cv::imread(paths[i]);
        if (frame.empty())
        {
            std::cerr << prefix << "无法读取: " << paths[i] << std::endl;
            continue;
        }

        if (i == 0)
        {
            prev_frame = frame;
            prev_path = paths[i];
            std::cout << prefix << paths[i] << " [首帧] 仅缓存参考帧\n";
            continue;
        }

        float gate = skip_threshold;
        const bool is_similar = detector.compare(frame, prev_frame, gate);
        const float similarity = gate;
        RobustSceneChangeResult result = detector.analyze(frame, prev_frame);
        result.similarity = similarity;
        const std::string stem =
            basenameNoExt(prev_path) + "_vs_" + basenameNoExt(paths[i]) + "_" + std::to_string(i);
        const std::string out_dir = categoryDir(dirs, is_similar, subdir_name);
        ensureDirectory(out_dir);
        const std::string out_path = out_dir + "/" + stem + ".jpg";

        std::cout << prefix << prev_path << " vs " << paths[i] << " -> "
                  << (is_similar ? "similar" : "different") << " sim=" << result.similarity
                  << " mean_diff=" << result.mean_diff << " ratio=" << result.motion_ratio
                  << std::endl;

        const bool saved = saveCompareComposite(out_path, prev_frame, frame, result, detector,
                                                skip_threshold, is_similar, prev_path, paths[i]);
        if (!saved)
            std::cerr << prefix << "保存失败: " << out_path << std::endl;

        stats.recordPair(subdir_name, is_similar, similarity, saved);

        prev_frame = frame;
        prev_path = paths[i];
    }

    const size_t pairs = paths.size() > 0 ? paths.size() - 1 : 0;
    std::cout << prefix << "完成: similar=" << stats.similar_total
              << " different=" << stats.different_total << " / " << pairs << std::endl;
    return stats;
}

RunStats runOnRootFolder(RobustSceneChange &detector, const std::string &root,
                         const OutputDirs &dirs, float skip_threshold)
{
    RunStats total;
    std::vector<std::string> subdirs;
    collectImmediateSubdirs(root, subdirs);

    if (!subdirs.empty())
    {
        std::cout << "发现 " << subdirs.size() << " 个子文件夹，按子文件夹独立 1v1 比较\n";
        for (const auto &subdir : subdirs)
        {
            const std::string name = subdirName(subdir);
            std::vector<std::string> paths;
            collectImagesInDirOnly(subdir, paths);
            if (paths.empty())
            {
                std::cout << "[" << name << "] 无图片，跳过\n";
                continue;
            }

            std::cout << "\n=== 子文件夹: " << name << " (" << paths.size() << " 张) ===\n";
            const RunStats sub_stats = runOnImageList(detector, paths, dirs, skip_threshold, name);
            total.similar_total += sub_stats.similar_total;
            total.different_total += sub_stats.different_total;
            total.pairs_total += sub_stats.pairs_total;
            total.save_fail_total += sub_stats.save_fail_total;
            total.sim_sum += sub_stats.sim_sum;
            if (sub_stats.pairs_total > 0)
            {
                if (total.pairs_total == sub_stats.pairs_total)
                {
                    total.sim_min = sub_stats.sim_min;
                    total.sim_max = sub_stats.sim_max;
                }
                else
                {
                    total.sim_min = std::min(total.sim_min, sub_stats.sim_min);
                    total.sim_max = std::max(total.sim_max, sub_stats.sim_max);
                }
            }
            total.subfolders.insert(total.subfolders.end(), sub_stats.subfolders.begin(),
                                   sub_stats.subfolders.end());
        }
    }
    else
    {
        std::vector<std::string> paths;
        collectImagesInDirOnly(root, paths);
        if (paths.empty())
        {
            std::cerr << "文件夹内未找到图片: " << root << std::endl;
            return total;
        }

        std::cout << "无子文件夹，在根目录内 1v1 比较，共 " << paths.size() << " 张\n";
        total = runOnImageList(detector, paths, dirs, skip_threshold);
    }

    return total;
}

int runOnTwoImages(RobustSceneChange &detector, const std::string &img1, const std::string &img2,
                   const OutputDirs &dirs, float skip_threshold)
{
    cv::Mat frame1 = cv::imread(img1);
    cv::Mat frame2 = cv::imread(img2);
    if (frame1.empty() || frame2.empty())
    {
        std::cerr << "无法读取输入图片\n";
        return 1;
    }

    float gate = skip_threshold;
    const bool is_similar = detector.compare(frame2, frame1, gate);
    const float similarity = gate;
    RobustSceneChangeResult result = detector.analyze(frame2, frame1);
    result.similarity = similarity;
    const std::string stem = basenameNoExt(img1) + "_vs_" + basenameNoExt(img2);
    const std::string out_path = categoryDir(dirs, is_similar) + "/" + stem + ".jpg";

    std::cout << "两帧比较 -> " << (is_similar ? "similar" : "different")
              << " sim=" << result.similarity << std::endl;

    if (!saveCompareComposite(out_path, frame1, frame2, result, detector, skip_threshold,
                              is_similar, img1, img2))
    {
        std::cerr << "保存失败: " << out_path << std::endl;
        return 1;
    }

    RunStats stats;
    stats.recordPair("", is_similar, similarity, true);
    saveRunSummary(stats, img1 + " vs " + img2, skip_threshold, dirs, detector);
    std::cout << "对比图已保存: " << out_path << std::endl;
    return 0;
}

} // namespace

/**
 * 在 build 目录运行:
 *   ./robust_scene_change_main ../demo_dataset
 *   ./robust_scene_change_main ../demo_dataset 0.92
 *   ./robust_scene_change_main img_a.jpg img_b.jpg 0.90 out
 */
int main(int argc, char **argv)
{
    if (argc < 2)
    {
        printUsage(argv[0]);
        return 1;
    }

    float skip_threshold = 0.7f;
    std::string output_root = "robust_scene_change_result";

    RobustSceneChange detector;
    configureDetector(detector);

    if (argc >= 3 && !isDirectory(argv[1]))
    {
        cv::Mat probe = cv::imread(argv[2]);
        if (!probe.empty())
        {
            if (argc >= 4 && parseOptionalFloat(argv[3], skip_threshold))
            {
                if (argc >= 5)
                    output_root = argv[4];
            }
            else if (argc >= 4)
            {
                output_root = argv[3];
            }
            skip_threshold = std::max(0.f, std::min(1.f, skip_threshold));
            const OutputDirs dirs =
                prepareOutputDirs(output_root, makeRunDirName(argv[1], argv[2]));
            return runOnTwoImages(detector, argv[1], argv[2], dirs, skip_threshold);
        }
    }

    std::string input = argv[1];
    if (argc >= 3)
    {
        if (parseOptionalFloat(argv[2], skip_threshold))
        {
            skip_threshold = std::max(0.f, std::min(1.f, skip_threshold));
            if (argc >= 4)
                output_root = argv[3];
        }
        else
        {
            output_root = argv[2];
        }
    }

    const OutputDirs dirs = prepareOutputDirs(output_root, makeRunDirName(input));

    std::cout << "相似度门控: skip_threshold=" << skip_threshold << std::endl;
    std::cout << "检测器: downscale=" << detector.getDownscaleWidth()
              << " mean_ref=" << detector.getMeanDiffRef()
              << " ratio_ref=" << detector.getMotionRatioRef()
              << " edge_ref=" << detector.getEdgeMeanDiffRef()
              << " area_ref=" << detector.getMaxRegionAreaRef() << std::endl;
    std::cout << "输出目录: " << dirs.root << std::endl;

    if (!isDirectory(input))
    {
        std::cerr << "请输入图片文件夹路径（或两图模式: img1 img2）\n";
        return 1;
    }

    const RunStats stats = runOnRootFolder(detector, input, dirs, skip_threshold);
    if (stats.pairs_total == 0)
        return 1;

    saveRunSummary(stats, input, skip_threshold, dirs, detector);
    return 0;
}
