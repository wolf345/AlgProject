/**
 * @file scene_pairwise_main.cpp
 * @brief 两两比对去重：文件夹内全组合比对，相似图片聚类后只保留非重复图片
 *
 * 算法:
 *   1. 对文件夹内每张图片与其它每张做 C(n,2) 相似度比对
 *   2. similarity >= 阈值则视为重复，用并查集合并到同一组
 *   3. 每组只保留排序后第一张，复制到输出目录（结构与输入一致）
 *
 * 编译: CMake target scene_pairwise_main
 * 运行:
 *   ./scene_pairwise_main [输入目录] [相似度阈值] [输出目录]
 */

#include "robust_scene_change.h"

#include <algorithm>
#include <chrono>
#include <dirent.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr const char *kDefaultInput =
    "/home/qz/project/1_dataset/5_detect_person/4-qn/20260610/originals/02112551";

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

class UnionFind
{
public:
    explicit UnionFind(int n) : parent_(static_cast<size_t>(n))
    {
        for (int i = 0; i < n; ++i)
            parent_[static_cast<size_t>(i)] = i;
    }

    int find(int x)
    {
        int root = x;
        while (parent_[static_cast<size_t>(root)] != root)
            root = parent_[static_cast<size_t>(root)];

        int cur = x;
        while (parent_[static_cast<size_t>(cur)] != root)
        {
            const int next = parent_[static_cast<size_t>(cur)];
            parent_[static_cast<size_t>(cur)] = root;
            cur = next;
        }
        return root;
    }

    void unite(int a, int b)
    {
        const int ra = find(a);
        const int rb = find(b);
        if (ra != rb)
            parent_[static_cast<size_t>(rb)] = ra;
    }

private:
    std::vector<int> parent_;
};

struct SubfolderStats
{
    std::string name;
    int image_count = 0;
    int read_fail = 0;
    int copy_fail = 0;
    int kept_count = 0;
    int skipped_count = 0;
    int group_count = 0;
    long long pair_total = 0;
    long long similar_pairs = 0;
    float sim_min = 1.f;
    float sim_max = 0.f;
    double sim_sum = 0.0;
};

struct RunStats
{
    int subfolder_count = 0;
    int image_total = 0;
    int read_fail_total = 0;
    int copy_fail_total = 0;
    int kept_total = 0;
    int skipped_total = 0;
    int group_total = 0;
    long long pair_total = 0;
    long long similar_pairs_total = 0;
    float sim_min = 1.f;
    float sim_max = 0.f;
    double sim_sum = 0.0;
    std::vector<SubfolderStats> subfolders;
};

void recordPairSim(SubfolderStats &stats, float sim)
{
    if (stats.pair_total == 0)
    {
        stats.sim_min = sim;
        stats.sim_max = sim;
    }
    else
    {
        stats.sim_min = std::min(stats.sim_min, sim);
        stats.sim_max = std::max(stats.sim_max, sim);
    }
    stats.sim_sum += static_cast<double>(sim);
    ++stats.pair_total;
}

void mergeStats(RunStats &total, const SubfolderStats &sub)
{
    total.image_total += sub.image_count;
    total.read_fail_total += sub.read_fail;
    total.copy_fail_total += sub.copy_fail;
    total.kept_total += sub.kept_count;
    total.skipped_total += sub.skipped_count;
    total.group_total += sub.group_count;
    total.pair_total += sub.pair_total;
    total.similar_pairs_total += sub.similar_pairs;
    total.sim_sum += sub.sim_sum;

    if (sub.pair_total > 0)
    {
        if (total.pair_total == sub.pair_total)
        {
            total.sim_min = sub.sim_min;
            total.sim_max = sub.sim_max;
        }
        else
        {
            total.sim_min = std::min(total.sim_min, sub.sim_min);
            total.sim_max = std::max(total.sim_max, sub.sim_max);
        }
    }
    total.subfolders.push_back(sub);
}

std::string formatSummary(const RunStats &stats, const std::string &input_root,
                          const std::string &output_root, float threshold)
{
    const float kept_pct =
        stats.image_total > 0 ? 100.f * stats.kept_total / stats.image_total : 0.f;
    const float skipped_pct =
        stats.image_total > 0 ? 100.f * stats.skipped_total / stats.image_total : 0.f;
    const float dedup_pct =
        stats.image_total > 0
            ? 100.f * (stats.image_total - stats.kept_total) / stats.image_total
            : 0.f;
    const double sim_mean = stats.pair_total > 0 ? stats.sim_sum / stats.pair_total : 0.0;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "================ 两两比对去重统计汇总 =================\n"
        << "输入目录:        " << input_root << "\n"
        << "输出目录:        " << output_root << "\n"
        << "相似度阈值:      " << threshold
        << "  (similarity >= 阈值视为重复，同组只保留一张)\n"
        << "\n"
        << "【总体统计】\n"
        << "  机器(子文件夹)数:  " << stats.subfolder_count << "\n"
        << "  实际处理机器数:    " << stats.subfolders.size() << "\n"
        << "  输入图片总数:      " << stats.image_total << "\n"
        << "  保留(非重复):      " << stats.kept_total << "  ("
        << std::setprecision(2) << kept_pct << "%)\n"
        << "  跳过(重复):        " << stats.skipped_total << "  ("
        << skipped_pct << "%)\n"
        << "  去重压缩率:        " << dedup_pct << "%  (减少 "
        << (stats.image_total - stats.kept_total) << " 张)\n"
        << "  重复组数:          " << stats.group_total << "\n"
        << std::setprecision(4) << "  比对对数 C(n,2):   " << stats.pair_total << "\n"
        << "  判定重复的对数:    " << stats.similar_pairs_total << "\n"
        << "  相似度[min/mean/max]: " << stats.sim_min << " / " << sim_mean << " / "
        << stats.sim_max << "\n"
        << "  读取失败:          " << stats.read_fail_total << "\n"
        << "  复制失败:          " << stats.copy_fail_total << "\n";

    if (!stats.subfolders.empty())
    {
        oss << "\n【各机器明细】\n"
            << "  机器ID        输入  保留  跳过  组数  比对对数  重复对数\n"
            << "  --------------------------------------------------------------\n";
        for (const auto &sf : stats.subfolders)
        {
            const std::string id = sf.name.empty() ? "(根目录)" : sf.name;
            oss << "  " << std::setw(12) << std::left << id << std::right << std::setw(5)
                << sf.image_count << std::setw(5) << sf.kept_count << std::setw(5) << sf.skipped_count
                << std::setw(5) << sf.group_count << std::setw(8) << sf.pair_total << std::setw(8)
                << sf.similar_pairs;
            if (sf.read_fail > 0 || sf.copy_fail > 0)
                oss << "  读失败=" << sf.read_fail << " 复制失败=" << sf.copy_fail;
            oss << "\n";
        }
    }

    oss << "\n【输出说明】\n"
        << "  非重复图片已复制到输出目录（结构与输入一致）\n"
        << "  groups.txt:  各重复组明细（每组保留的第一张为 representative）\n"
        << "====================================================\n";
    return oss.str();
}

void printSummary(const RunStats &stats, const std::string &input_root,
                  const std::string &output_root, float threshold)
{
    const std::string text = formatSummary(stats, input_root, output_root, threshold);

    std::cout << "\n\n";
    std::cout << "##################################################\n";
    std::cout << "#                                                #\n";
    std::cout << "#        两两比对去重 — 统计汇总                 #\n";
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

void writeGroupsFile(const std::string &out_dir, const std::vector<std::string> &paths,
                     const std::vector<std::vector<int>> &groups,
                     const std::vector<int> &representatives)
{
    const std::string groups_path = joinPath(out_dir, "groups.txt");
    std::ofstream ofs(groups_path);
    if (!ofs)
        return;

    ofs << "# 每组第一张为保留图片 (representative)\n";
    for (size_t g = 0; g < groups.size(); ++g)
    {
        ofs << "group_" << g << " rep=" << basenameWithExt(paths[representatives[g]]) << "\n";
        for (int idx : groups[g])
        {
            const char *tag = idx == representatives[g] ? " [KEEP]" : " [SKIP]";
            ofs << "  " << basenameWithExt(paths[idx]) << tag << "\n";
        }
        ofs << "\n";
    }
}

SubfolderStats dedupByPairwise(RobustSceneChange &detector, const std::vector<std::string> &paths,
                               const std::string &out_dir, float threshold,
                               const std::string &subdir_name = "")
{
    SubfolderStats stats;
    stats.name = subdir_name;

    const int n = static_cast<int>(paths.size());
    stats.image_count = n;
    if (n == 0)
        return stats;

    const std::string prefix = subdir_name.empty() ? "" : ("[" + subdir_name + "] ");
    ensureDirectory(out_dir);

    std::vector<cv::Mat> frames(static_cast<size_t>(n));
    std::vector<bool> valid(static_cast<size_t>(n), false);

    for (int i = 0; i < n; ++i)
    {
        frames[i] = cv::imread(paths[i]);
        if (frames[i].empty())
        {
            std::cerr << prefix << "无法读取: " << paths[i] << std::endl;
            ++stats.read_fail;
        }
        else
            valid[i] = true;
    }

    if (n == 1 && valid[0])
    {
        if (copyImageToOutput(paths[0], out_dir))
        {
            ++stats.kept_count;
            stats.group_count = 1;
        }
        else
            ++stats.copy_fail;
        std::cout << prefix << "仅 1 张有效图片，直接保留\n";
        return stats;
    }

    UnionFind uf(n);
    const long long expected_pairs = static_cast<long long>(n) * (n - 1) / 2;
  std::cout << prefix << "加载完成，开始两两比对 " << expected_pairs << " 对并聚类去重\n";

    const auto start = std::chrono::steady_clock::now();
    long long done = 0;
    const int progress_step = std::max(1, static_cast<int>(expected_pairs / 100));
    long long last_reported_pct = -1;

#ifdef _OPENMP
    std::vector<SubfolderStats> thread_stats(omp_get_max_threads());

#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        RobustSceneChange local_detector;

#pragma omp for schedule(dynamic)
        for (int i = 0; i < n; ++i)
        {
            if (!valid[i])
                continue;

            for (int j = i + 1; j < n; ++j)
            {
                if (!valid[j])
                    continue;

                const float sim = local_detector.similarity(frames[j], frames[i]);
                recordPairSim(thread_stats[tid], sim);

                if (sim >= threshold)
                {
#pragma omp critical
                    uf.unite(i, j);
                    ++thread_stats[tid].similar_pairs;
                }

#pragma omp atomic
                ++done;

                if (done % progress_step == 0 || done == expected_pairs)
                {
#pragma omp critical
                    {
                        const long long pct = done * 100 / expected_pairs;
                        if (pct != last_reported_pct || done == expected_pairs)
                        {
                            last_reported_pct = pct;
                            const auto now = std::chrono::steady_clock::now();
                            const double elapsed =
                                std::chrono::duration<double>(now - start).count();
                            std::cout << prefix << "比对进度: " << pct << "% (" << done << "/"
                                      << expected_pairs << ") 耗时 " << std::fixed
                                      << std::setprecision(1) << elapsed << "s\n";
                        }
                    }
                }
            }
        }
    }

    for (const auto &ts : thread_stats)
    {
        stats.pair_total += ts.pair_total;
        stats.similar_pairs += ts.similar_pairs;
        stats.sim_sum += ts.sim_sum;
        if (ts.pair_total > 0)
        {
            if (stats.pair_total == ts.pair_total)
            {
                stats.sim_min = ts.sim_min;
                stats.sim_max = ts.sim_max;
            }
            else
            {
                stats.sim_min = std::min(stats.sim_min, ts.sim_min);
                stats.sim_max = std::max(stats.sim_max, ts.sim_max);
            }
        }
    }
#else
    for (int i = 0; i < n; ++i)
    {
        if (!valid[i])
            continue;

        for (int j = i + 1; j < n; ++j)
        {
            if (!valid[j])
                continue;

            const float sim = detector.similarity(frames[j], frames[i]);
            recordPairSim(stats, sim);

            if (sim >= threshold)
            {
                uf.unite(i, j);
                ++stats.similar_pairs;
            }

            ++done;
            if (done % progress_step == 0 || done == expected_pairs)
            {
                const long long pct = done * 100 / expected_pairs;
                if (pct != last_reported_pct || done == expected_pairs)
                {
                    last_reported_pct = pct;
                    const auto now = std::chrono::steady_clock::now();
                    const double elapsed = std::chrono::duration<double>(now - start).count();
                    std::cout << prefix << "比对进度: " << pct << "% (" << done << "/"
                              << expected_pairs << ") 耗时 " << std::fixed
                              << std::setprecision(1) << elapsed << "s\n";
                }
            }
        }
    }
#endif

    // 按并查集分组，每组保留排序后最小下标（文件名最小）
    std::vector<std::vector<int>> root_to_members(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
    {
        if (!valid[i])
            continue;
        root_to_members[static_cast<size_t>(uf.find(i))].push_back(i);
    }

    std::vector<std::vector<int>> groups;
    std::vector<int> representatives;
    for (int i = 0; i < n; ++i)
    {
        const auto &members = root_to_members[static_cast<size_t>(i)];
        if (members.empty())
            continue;

        int rep = members[0];
        for (int idx : members)
            rep = std::min(rep, idx);

        groups.push_back(members);
        representatives.push_back(rep);
    }

    stats.group_count = static_cast<int>(groups.size());

    std::cout << prefix << "聚类完成: " << stats.group_count << " 组，开始复制非重复图片\n";

    for (size_t g = 0; g < groups.size(); ++g)
    {
        const int rep = representatives[g];
        if (copyImageToOutput(paths[rep], out_dir))
        {
            ++stats.kept_count;
            stats.skipped_count += static_cast<int>(groups[g].size()) - 1;
        }
        else
        {
            ++stats.copy_fail;
            std::cerr << prefix << "复制失败: " << paths[rep] << std::endl;
        }
    }

    writeGroupsFile(out_dir, paths, groups, representatives);

    const auto end = std::chrono::steady_clock::now();
    const double total_sec = std::chrono::duration<double>(end - start).count();
    const float dedup_pct =
        stats.image_count > 0
            ? 100.f * (stats.image_count - stats.kept_count) / stats.image_count
            : 0.f;

    std::cout << prefix << "完成: 保留=" << stats.kept_count << " 跳过=" << stats.skipped_count
              << " 组数=" << stats.group_count << " 去重率=" << std::fixed
              << std::setprecision(1) << dedup_pct << "% 耗时=" << total_sec << "s\n";
    std::cout << prefix << "分组明细: " << joinPath(out_dir, "groups.txt") << "\n";

    return stats;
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
        std::cout << "发现 " << subdirs.size() << " 个子文件夹，各文件夹内两两比对去重\n";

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

            std::cout << "\n=== 机器: " << name << " (" << paths.size() << " 张) ===\n";
            const SubfolderStats sub_stats =
                dedupByPairwise(detector, paths, joinPath(output_root, name), threshold, name);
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

    std::cout << "单文件夹模式，共 " << paths.size() << " 张，两两比对去重\n";
    total.subfolder_count = 1;
    const SubfolderStats sub_stats = dedupByPairwise(detector, paths, output_root, threshold);
    mergeStats(total, sub_stats);
    return total;
}

void printUsage(const char *prog)
{
    std::cerr << "用法:\n"
              << "  " << prog << " [输入目录] [相似度阈值] [输出目录]\n"
              << "\n"
              << "  全组合两两比对 + 并查集聚类，每组只保留一张非重复图片\n"
              << "  输入目录默认: " << kDefaultInput << "\n"
              << "  相似度阈值 [0,1]，默认 0.7\n"
              << "  输出目录默认: <输入目录>/../pairwise_deduped\n"
              << "\n"
              << "  输出:\n"
              << "    <输出>/<机器ID>/*.jpg   非重复图片\n"
              << "    <输出>/<机器ID>/groups.txt  重复组明细\n"
              << "    <输出>/summary.txt      统计汇总\n";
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
        output_root = joinPath(parentDir(input_root), "pairwise_deduped");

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
    std::cout << "相似度阈值: " << threshold << " (>= 阈值视为重复)\n";

#ifdef _OPENMP
    std::cout << "并行: OpenMP " << omp_get_max_threads() << " 线程\n";
#else
    std::cout << "并行: 单线程\n";
#endif

    const RunStats stats = runOnRootFolder(detector, input_root, output_root, threshold);
    if (stats.image_total == 0)
        return 1;

    saveSummary(stats, input_root, output_root, threshold);
    return 0;
}
