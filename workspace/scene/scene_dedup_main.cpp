/**
 * @file scene_dedup_main.cpp
 * @brief 按子文件夹（同一台机器）对相邻帧做场景相似度判断，未移动时只保留一帧
 *
 * 输入结构:
 *   <input_root>/<机器ID>/*.jpg
 *
 * 输出结构（与输入一致）:
 *   <output_root>/<机器ID>/*.jpg
 *
 * 算法:
 *   - 每个子文件夹内按文件名排序
 *   - 首帧始终复制
 *   - 后续帧与上一保留帧比较；similarity >= threshold 视为未移动，跳过
 *   - 否则复制该帧
 *
 * 编译: CMake target scene_dedup_main
 * 运行:
 *   ./scene_dedup_main [输入目录] [相似度阈值] [输出目录]
 *
 * 默认输入: /home/qz/project/1_dataset/5_detect_person/4-qn/20260610/originals
 * 默认输出: <输入目录>/../deduped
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

namespace {

constexpr const char *kDefaultInput =
    "/home/qz/project/1_dataset/5_detect_person/4-qn/20260610/originals";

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

std::string basenameWithExt(const std::string &path)
{
    const size_t slash = path.find_last_of("/\\");
    return (slash == std::string::npos) ? path : path.substr(slash + 1);
}

std::string parentDir(const std::string &path)
{
    const size_t slash = path.find_last_of("/\\");
    if (slash == std::string::npos)
        return ".";
    if (slash == 0)
        return "/";
    return path.substr(0, slash);
}

std::string joinPath(const std::string &a, const std::string &b)
{
    if (a.empty())
        return b;
    if (a.back() == '/')
        return a + b;
    return a + "/" + b;
}

bool copyFileBinary(const std::string &src, const std::string &dst)
{
    std::ifstream in(src, std::ios::binary);
    if (!in)
        return false;

    std::ofstream out(dst, std::ios::binary);
    if (!out)
        return false;

    out << in.rdbuf();
    return out.good();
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

struct SubfolderStats
{
    std::string name;
    int input_count = 0;
    int kept_count = 0;
    int skipped_count = 0;
    int read_fail = 0;
    int copy_fail = 0;
};

struct RunStats
{
    int subfolder_count = 0;
    int input_total = 0;
    int kept_total = 0;
    int skipped_total = 0;
    int read_fail_total = 0;
    int copy_fail_total = 0;
    std::vector<SubfolderStats> subfolders;
};

std::string formatSummary(const RunStats &stats, const std::string &input_root,
                          const std::string &output_root, float threshold)
{
    const float kept_pct =
        stats.input_total > 0 ? 100.f * stats.kept_total / stats.input_total : 0.f;
    const float skipped_pct =
        stats.input_total > 0 ? 100.f * stats.skipped_total / stats.input_total : 0.f;
    const float dedup_pct =
        stats.input_total > 0
            ? 100.f * (stats.input_total - stats.kept_total) / stats.input_total
            : 0.f;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "================ 场景去重统计汇总 =================\n"
        << "输入目录:        " << input_root << "\n"
        << "输出目录:        " << output_root << "\n"
        << "相似度阈值:      " << threshold
        << "  (similarity >= 阈值视为未移动，跳过当前帧)\n"
        << "\n"
        << "【总体统计】\n"
        << "  机器(子文件夹)数:  " << stats.subfolder_count << "\n"
        << "  实际处理机器数:    " << stats.subfolders.size() << "\n"
        << "  输入图片总数:      " << stats.input_total << "\n"
        << "  保留图片数:        " << stats.kept_total << "  ("
        << std::setprecision(2) << kept_pct << "%)\n"
        << "  跳过图片数:        " << stats.skipped_total << "  ("
        << skipped_pct << "%)\n"
        << "  去重压缩率:        " << dedup_pct << "%  (减少 "
        << (stats.input_total - stats.kept_total) << " 张)\n"
        << std::setprecision(4) << "  读取失败:          " << stats.read_fail_total << "\n"
        << "  复制失败:          " << stats.copy_fail_total << "\n";

    if (!stats.subfolders.empty())
    {
        oss << "\n【各机器明细】\n"
            << "  机器ID          输入    保留    跳过   去重率\n"
            << "  ------------------------------------------------\n";
        for (const auto &sf : stats.subfolders)
        {
            const float sub_dedup =
                sf.input_count > 0
                    ? 100.f * (sf.input_count - sf.kept_count) / sf.input_count
                    : 0.f;
            const std::string id = sf.name.empty() ? "(根目录)" : sf.name;
            oss << "  " << std::setw(14) << std::left << id << std::right << std::setw(6)
                << sf.input_count << std::setw(6) << sf.kept_count << std::setw(6)
                << sf.skipped_count << std::setw(7) << std::setprecision(1) << sub_dedup << "%";
            if (sf.read_fail > 0 || sf.copy_fail > 0)
                oss << "  (读失败=" << sf.read_fail << " 复制失败=" << sf.copy_fail << ")";
            oss << std::setprecision(4) << "\n";
        }
    }

    oss << "==================================================\n";
    return oss.str();
}

void printSummary(const RunStats &stats, const std::string &input_root,
                  const std::string &output_root, float threshold)
{
    const std::string text = formatSummary(stats, input_root, output_root, threshold);

    std::cout << "\n\n";
    std::cout << "##################################################\n";
    std::cout << "#                                                #\n";
    std::cout << "#            场景去重 — 统计汇总                 #\n";
    std::cout << "#                                                #\n";
    std::cout << "##################################################\n";
    std::cout << text;
    std::cout << "##################################################\n";
    std::cout << std::endl;
}

void saveSummary(const RunStats &stats, const std::string &input_root,
                 const std::string &output_root, float threshold)
{
    const std::string text = formatSummary(stats, input_root, output_root, threshold);
    printSummary(stats, input_root, output_root, threshold);

    const std::string summary_path = joinPath(output_root, "summary.txt");
    std::ofstream ofs(summary_path);
    if (ofs)
    {
        ofs << text;
        std::cout << "统计文件已保存: " << summary_path << "\n";
    }
    else
    {
        std::cerr << "统计文件保存失败: " << summary_path << "\n";
    }
}

bool copyImageToOutput(const std::string &src_path, const std::string &out_dir)
{
    ensureDirectory(out_dir);
    const std::string dst_path = joinPath(out_dir, basenameWithExt(src_path));
    return copyFileBinary(src_path, dst_path);
}

SubfolderStats dedupImageList(RobustSceneChange &detector, const std::vector<std::string> &paths,
                              const std::string &out_dir, float threshold,
                              const std::string &subdir_name = "")
{
    SubfolderStats stats;
    stats.name = subdir_name;
    stats.input_count = static_cast<int>(paths.size());

    if (paths.empty())
        return stats;

    const std::string prefix = subdir_name.empty() ? "" : ("[" + subdir_name + "] ");

    cv::Mat prev_frame;
    bool has_prev = false;

    for (size_t i = 0; i < paths.size(); ++i)
    {
        const cv::Mat frame = cv::imread(paths[i]);
        if (frame.empty())
        {
            std::cerr << prefix << "无法读取: " << paths[i] << std::endl;
            ++stats.read_fail;
            continue;
        }

        if (!has_prev)
        {
            if (copyImageToOutput(paths[i], out_dir))
                ++stats.kept_count;
            else
            {
                ++stats.copy_fail;
                std::cerr << prefix << "复制失败: " << paths[i] << std::endl;
            }
            prev_frame = frame;
            has_prev = true;
            continue;
        }

        const float similarity = detector.similarity(frame, prev_frame);
        const bool is_similar = similarity >= threshold;

        if (is_similar)
            ++stats.skipped_count;
        else
        {
            if (copyImageToOutput(paths[i], out_dir))
                ++stats.kept_count;
            else
            {
                ++stats.copy_fail;
                std::cerr << prefix << "复制失败: " << paths[i] << std::endl;
            }
            prev_frame = frame;
        }
    }

    const float dedup_pct =
        stats.input_count > 0
            ? 100.f * (stats.input_count - stats.kept_count) / stats.input_count
            : 0.f;
    std::cout << prefix << "本机完成: 输入=" << stats.input_count << " 保留=" << stats.kept_count
              << " 跳过=" << stats.skipped_count << " 去重率=" << std::fixed
              << std::setprecision(1) << dedup_pct << "%\n";
    return stats;
}

void mergeStats(RunStats &total, const SubfolderStats &sub)
{
    total.input_total += sub.input_count;
    total.kept_total += sub.kept_count;
    total.skipped_total += sub.skipped_count;
    total.read_fail_total += sub.read_fail;
    total.copy_fail_total += sub.copy_fail;
    total.subfolders.push_back(sub);
}

RunStats runOnRootFolder(RobustSceneChange &detector, const std::string &input_root,
                         const std::string &output_root, float threshold)
{
    RunStats total;
    ensureDirectory(output_root);

    std::vector<std::string> subdirs;
    collectImmediateSubdirs(input_root, subdirs);

    if (!subdirs.empty())
    {
        total.subfolder_count = static_cast<int>(subdirs.size());
        std::cout << "发现 " << subdirs.size() << " 个子文件夹（机器），按子文件夹独立去重\n";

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

            const std::string out_subdir = joinPath(output_root, name);
            std::cout << "\n=== 机器: " << name << " (" << paths.size() << " 张) ===\n";
            const SubfolderStats sub_stats =
                dedupImageList(detector, paths, out_subdir, threshold, name);
            mergeStats(total, sub_stats);
        }
        return total;
    }

    std::vector<std::string> paths;
    collectImagesInDirOnly(input_root, paths);
    if (paths.empty())
    {
        std::cerr << "文件夹内未找到图片: " << input_root << std::endl;
        return total;
    }

    std::cout << "无子文件夹，在根目录内去重，共 " << paths.size() << " 张\n";
    total.subfolder_count = 1;
    const SubfolderStats sub_stats = dedupImageList(detector, paths, output_root, threshold);
    mergeStats(total, sub_stats);
    return total;
}

void printUsage(const char *prog)
{
    std::cerr << "用法:\n"
              << "  " << prog << " [输入目录] [相似度阈值] [输出目录]\n"
              << "\n"
              << "  输入目录默认: " << kDefaultInput << "\n"
              << "  相似度阈值 [0,1]，默认 0.7；similarity >= 阈值视为未移动，跳过当前帧\n"
              << "  输出目录默认: <输入目录>/../deduped\n"
              << "\n"
              << "  输出结构与输入一致: <输出>/<机器ID>/<图片名>\n";
}

} // namespace

int main(int argc, char **argv)
{
    std::string input_root = kDefaultInput;
    std::string output_root;
    float threshold = 0.7f;

    if (argc >= 2)
    {
        if (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")
        {
            printUsage(argv[0]);
            return 0;
        }
        input_root = argv[1];
    }

    if (argc >= 3)
    {
        if (!parseOptionalFloat(argv[2], threshold))
        {
            std::cerr << "无效的相似度阈值: " << argv[2] << std::endl;
            return 1;
        }
    }

    if (argc >= 4)
        output_root = argv[3];
    else
        output_root = joinPath(parentDir(input_root), "deduped");

    if (argc > 4)
    {
        printUsage(argv[0]);
        return 1;
    }

    if (!isDirectory(input_root))
    {
        std::cerr << "输入目录不存在或不是文件夹: " << input_root << std::endl;
        return 1;
    }

    threshold = std::max(0.f, std::min(1.f, threshold));

    RobustSceneChange detector;

    std::cout << "输入目录: " << input_root << std::endl;
    std::cout << "输出目录: " << output_root << std::endl;
    std::cout << "相似度阈值: " << threshold << " (>= 阈值视为未移动，跳过)\n";

    const RunStats stats = runOnRootFolder(detector, input_root, output_root, threshold);
    if (stats.input_total == 0)
        return 1;

    saveSummary(stats, input_root, output_root, threshold);
    return 0;
}
