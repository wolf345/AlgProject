/**
 * @file people_counting_main.cpp
 * @brief 人体检测批量标注 PC 端测试
 *
 * 功能：
 *   - 批量检测图片中的人体，输出 VOC 格式 XML 预标注
 *   - 支持 NanoDet（默认）和 YOLO-Fastest 两种后端
 *   - 支持 --resume 断点续跑
 *
 * 模型：
 *   nanodet（默认）: nanodet-plus-20261109-op
 *   yolofast: person_counting_fastest_coco
 *
 * 编译：make -j people_counting_main
 *
 * 用法：
 *   ./people_counting_main <图片或文件夹> [--resume] [yolofast|nanodet] [输出根目录]
 *
 * 输出（result/run_<时间戳>/，run_active 为符号链接）：
 *   with_target/xml/    — 有人的 VOC 标注
 *   without_target/xml/ — 无人的空标注
 *   processed.txt       — 断点续跑清单
 *
 * 快捷脚本：scripts/people_counting/test_people_counting.sh
 */

#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#include "people_counting.h"
#include "demo_benchmark.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <chrono>
#include <cctype>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

/**
 * 批量大数据集默认不写 vis：省磁盘 I/O，也避免 clone 图与其它分配交错导致 RSS 膨胀。
 * 需要可视化时改为 true。
 */
constexpr bool kSaveImages = true;

/** 无人图是否写空 VOC xml；仅导出有人结果时可关，大幅减少 I/O。 */
constexpr bool kSaveWithoutXml = false;

bool isDirectory(const std::string &path)
{
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool hasImageExtension(const std::string &filename)
{
    const size_t dot = filename.find_last_of('.');
    if (dot == std::string::npos)
        return false;

    std::string ext = filename.substr(dot);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".webp";
}

void collectImagesRecursive(const std::string &dir, std::vector<std::string> &paths)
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

bool collectImagePaths(const std::string &input, std::vector<std::string> &paths, bool &is_dir_input)
{
    paths.clear();
    is_dir_input = false;
    struct stat st{};
    if (stat(input.c_str(), &st) != 0)
        return false;

    if (S_ISDIR(st.st_mode))
    {
        is_dir_input = true;
        collectImagesRecursive(input, paths);
        std::sort(paths.begin(), paths.end());
        paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
        return !paths.empty();
    }

    if (S_ISREG(st.st_mode))
    {
        paths.push_back(input);
        return true;
    }
    return false;
}

std::string normalizePath(const std::string &path)
{
    std::string out = path;
    while (!out.empty() && (out.back() == '/' || out.back() == '\\'))
        out.pop_back();
    return out;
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

std::string replaceExtension(const std::string &path, const std::string &new_ext)
{
    const size_t slash = path.find_last_of("/\\");
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash))
        return path + new_ext;
    return path.substr(0, dot) + new_ext;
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

std::string basenameWithExt(const std::string &path)
{
    const size_t slash = path.find_last_of("/\\");
    return (slash == std::string::npos) ? path : path.substr(slash + 1);
}

std::string basenameNoExt(const std::string &path)
{
    std::string name = basenameWithExt(path);
    const size_t dot = name.find_last_of('.');
    if (dot != std::string::npos)
        name = name.substr(0, dot);
    return name;
}

void ensureDirectory(const std::string &dir)
{
    mkdir(dir.c_str(), 0755);
}

bool fileExists(const std::string &path)
{
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string runActiveLinkPath(const std::string &output_root)
{
    return output_root + "/run_active";
}

std::string processedListPath(const std::string &run_dir)
{
    return run_dir + "/processed.txt";
}

std::string statsSummaryPath(const std::string &run_dir)
{
    return run_dir + "/stats_summary.txt";
}

std::unordered_set<std::string> loadProcessedSet(const std::string &run_dir)
{
    std::unordered_set<std::string> done;
    std::ifstream ifs(processedListPath(run_dir));
    std::string line;
    while (std::getline(ifs, line))
    {
        if (!line.empty())
            done.insert(line);
    }
    return done;
}

void appendProcessed(const std::string &run_dir, const std::string &rel_path)
{
    std::ofstream ofs(processedListPath(run_dir), std::ios::app);
    if (ofs.is_open())
        ofs << rel_path << "\n";
}

std::string runDirBasename(const std::string &run_dir)
{
    const size_t slash = run_dir.find_last_of('/');
    return (slash == std::string::npos) ? run_dir : run_dir.substr(slash + 1);
}

std::string resolveRunDir(const std::string &run_dir)
{
    char resolved[PATH_MAX];
    if (realpath(run_dir.c_str(), resolved) != nullptr)
        return std::string(resolved);
    return run_dir;
}

bool updateRunActiveLink(const std::string &output_root, const std::string &run_dir)
{
    const std::string link_path = runActiveLinkPath(output_root);
    std::remove(link_path.c_str());
    // 链接目标必须是相对 output_root 的目录名，否则 run_active 会指向错误路径
    const std::string target = runDirBasename(run_dir);
    return ::symlink(target.c_str(), link_path.c_str()) == 0;
}

std::string findLatestRunDir(const std::string &output_root)
{
    DIR *dp = opendir(output_root.c_str());
    if (!dp)
        return "";

    std::string latest;
    std::time_t latest_mtime = 0;
    while (const dirent *entry = readdir(dp))
    {
        if (std::strncmp(entry->d_name, "run_", 4) != 0)
            continue;
        const std::string path = output_root + "/" + entry->d_name;
        struct stat st{};
        if (stat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
            continue;
        if (latest.empty() || st.st_mtime >= latest_mtime)
        {
            latest = path;
            latest_mtime = st.st_mtime;
        }
    }
    closedir(dp);
    return latest;
}

size_t countUniqueSubdirs(const std::vector<std::string> &image_paths, const std::string &input_root,
                          bool is_dir_input)
{
    if (!is_dir_input)
        return 0;
    std::set<std::string> subdirs;
    for (const auto &path : image_paths)
    {
        const std::string rel = relativeImagePath(input_root, path);
        const size_t slash = rel.find_last_of('/');
        if (slash != std::string::npos)
            subdirs.insert(rel.substr(0, slash));
    }
    return subdirs.size();
}

struct RunStats
{
    size_t total = 0;
    int skipped = 0;
    int failed = 0;
    int processed = 0;
    int count_with = 0;
    int count_without = 0;
    int total_persons = 0;
    double read_ms = 0.0;
    double infer_ms = 0.0;
    double save_ms = 0.0;
    int stat_count = 0;
};

std::string formatEta(double eta_sec)
{
    const int sec = static_cast<int>(eta_sec + 0.5);
    if (sec < 60)
        return std::to_string(sec) + "s";
    if (sec < 3600)
        return std::to_string(sec / 60) + "m" + std::to_string(sec % 60) + "s";
    return std::to_string(sec / 3600) + "h" + std::to_string((sec % 3600) / 60) + "m";
}

std::string formatProgressLine(size_t done, size_t total, double elapsed_sec, const RunStats &stats)
{
    const int bar_width = 40;
    const double pct = (total > 0) ? (100.0 * static_cast<double>(done) / static_cast<double>(total)) : 0.0;
    int filled = (total > 0) ? static_cast<int>(bar_width * done / total) : 0;
    filled = std::min(filled, bar_width);

    std::ostringstream oss;
    oss << "[";
    for (int i = 0; i < bar_width; ++i)
    {
        if (i < filled)
            oss << '=';
        else if (i == filled)
            oss << '>';
        else
            oss << ' ';
    }
    oss << "] " << std::fixed << std::setprecision(1) << pct << "% "
        << done << "/" << total;
    if (done > 0 && elapsed_sec > 0.0)
    {
        const double eta = elapsed_sec / static_cast<double>(done) *
                           static_cast<double>(total - done);
        oss << " | ETA " << formatEta(eta);
    }
    oss << " | ok " << stats.processed << " skip " << stats.skipped << " fail " << stats.failed
        << " | person+ " << stats.count_with << " person- " << stats.count_without;
    return oss.str();
}

/** 限频刷新进度条：TTY 下同行覆盖，非 TTY 下按间隔换行 */
class ProgressReporter
{
public:
    explicit ProgressReporter(size_t total) : total_(total) {}

    void update(size_t done, double elapsed_sec, const RunStats &stats, bool force = false)
    {
        const bool is_last = (done >= total_);
        if (!force && !is_last && !shouldPrint(done))
            return;

        last_done_ = done;
        last_print_ = std::chrono::steady_clock::now();

        const std::string line = formatProgressLine(done, total_, elapsed_sec, stats);
        if (isatty(STDOUT_FILENO))
        {
            std::cout << "\r\033[K" << line << std::flush;
            active_ = true;
        }
        else
        {
            const auto now = std::chrono::steady_clock::now();
            const double since_nl = std::chrono::duration<double>(now - last_nl_print_).count();
            if (is_last || done == 1 || since_nl >= 30.0)
            {
                std::cout << line << '\n' << std::flush;
                last_nl_print_ = now;
            }
        }
    }

    void finish()
    {
        if (active_ && isatty(STDOUT_FILENO))
            std::cout << '\n' << std::flush;
        active_ = false;
    }

private:
    size_t total_;
    size_t last_done_ = 0;
    std::chrono::steady_clock::time_point last_print_{};
    std::chrono::steady_clock::time_point last_nl_print_{};
    bool active_ = false;

    bool shouldPrint(size_t done) const
    {
        const auto now = std::chrono::steady_clock::now();
        const double since = std::chrono::duration<double>(now - last_print_).count();
        const size_t min_step = std::max<size_t>(1, total_ / 2000);
        return since >= 1.0 || (done - last_done_) >= min_step;
    }
};

void printScanSummary(const std::string &input_path, bool is_dir_input, size_t total_images,
                      size_t subdir_count, bool resume_mode, const std::string &run_dir,
                      size_t already_done, size_t pending)
{
    std::cout << "======== 扫描统计 ========\n"
              << "输入: " << input_path << "\n"
              << "图片总数: " << total_images << "\n";
    if (is_dir_input)
        std::cout << "子目录数: " << subdir_count << "\n";
    std::cout << "续跑模式: " << (resume_mode ? "是" : "否") << "\n"
              << "结果目录: " << run_dir << "\n"
              << "已处理(将跳过): " << already_done << "\n"
              << "待处理: " << pending << "\n"
              << "========================\n";
}

void writeStatsSummary(const std::string &run_dir, const RunStats &stats, double total_sec,
                       const char *backend_name)
{
    std::ofstream ofs(statsSummaryPath(run_dir));
    if (!ofs.is_open())
        return;

    ofs << std::fixed << std::setprecision(2);
    ofs << "backend=" << backend_name << "\n";
    ofs << "total=" << stats.total << "\n";
    ofs << "processed=" << stats.processed << "\n";
    ofs << "skipped=" << stats.skipped << "\n";
    ofs << "failed=" << stats.failed << "\n";
    ofs << "with_target=" << stats.count_with << "\n";
    ofs << "without_target=" << stats.count_without << "\n";
    ofs << "total_persons=" << stats.total_persons << "\n";
    ofs << "total_sec=" << total_sec << "\n";
    if (stats.stat_count > 0)
    {
        ofs << "avg_read_ms=" << (stats.read_ms / stats.stat_count) << "\n";
        ofs << "avg_infer_ms=" << (stats.infer_ms / stats.stat_count) << "\n";
        ofs << "avg_save_ms=" << (stats.save_ms / stats.stat_count) << "\n";
        const double avg_total_ms =
            (stats.read_ms + stats.infer_ms + stats.save_ms) / stats.stat_count;
        ofs << "avg_total_ms=" << avg_total_ms << "\n";
    }
}

void printFinalSummary(const RunStats &stats, double total_sec, const std::string &run_dir,
                       const char *backend_name)
{
    std::cout << "\n======== 处理统计 ========\n"
              << "模型: " << backend_name << "\n"
              << "总数: " << stats.total << "\n"
              << "本次处理: " << stats.processed << "\n"
              << "跳过(续跑): " << stats.skipped << "\n"
              << "失败: " << stats.failed << "\n"
              << "有目标物: " << stats.count_with << "\n"
              << "无目标物: " << stats.count_without << "\n"
              << "检出人数累计: " << stats.total_persons << "\n"
              << std::fixed << std::setprecision(2)
              << "总耗时: " << total_sec << " s\n";
    if (stats.stat_count > 0)
    {
        const double avg_total_ms =
            (stats.read_ms + stats.infer_ms + stats.save_ms) / stats.stat_count;
        std::cout << "平均 read: " << (stats.read_ms / stats.stat_count) << " ms/张\n"
                  << "平均 infer: " << (stats.infer_ms / stats.stat_count) << " ms/张\n"
                  << "平均 save: " << (stats.save_ms / stats.stat_count) << " ms/张\n"
                  << "平均 total: " << avg_total_ms << " ms/张（不含首帧）\n";
    }
    std::cout << "结果目录: " << run_dir << "\n"
              << "续跑清单: " << processedListPath(run_dir) << "\n"
              << "统计文件: " << statsSummaryPath(run_dir) << "\n"
              << "========================\n";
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

int clampCoord(int v, int min_v, int max_v)
{
    return std::max(min_v, std::min(v, max_v));
}

bool writeVocXmlHeader(std::ofstream &ofs, const std::string &folder_name,
                       const std::string &image_filename, const std::string &image_path,
                       int width, int height, int depth)
{
    ofs << "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n";
    ofs << "<annotation>\n";
    ofs << "  <folder>" << folder_name << "</folder>\n";
    ofs << "  <filename>" << image_filename << "</filename>\n";
    ofs << "  <path>" << image_path << "</path>\n";
    ofs << "  <source>\n";
    ofs << "    <database>Unknown</database>\n";
    ofs << "  </source>\n";
    ofs << "  <size>\n";
    ofs << "    <width>" << width << "</width>\n";
    ofs << "    <height>" << height << "</height>\n";
    ofs << "    <depth>" << depth << "</depth>\n";
    ofs << "  </size>\n";
    ofs << "  <segmented>0</segmented>\n";
    return ofs.good();
}

void writeVocObjects(std::ofstream &ofs, int width, int height,
                     const std::vector<PeopleCountingResult> &results)
{
    const int max_x = std::max(0, width - 1);
    const int max_y = std::max(0, height - 1);
    for (const auto &result : results)
    {
        const int xmin = clampCoord(result.xmin, 0, max_x);
        const int ymin = clampCoord(result.ymin, 0, max_y);
        const int xmax = clampCoord(result.xmax, 0, max_x);
        const int ymax = clampCoord(result.ymax, 0, max_y);

        ofs << "  <object>\n";
        ofs << "    <name>person</name>\n";
        ofs << "    <pose>Unspecified</pose>\n";
        ofs << "    <truncated>0</truncated>\n";
        ofs << "    <difficult>0</difficult>\n";
        ofs << "    <bndbox>\n";
        ofs << "      <xmin>" << xmin << "</xmin>\n";
        ofs << "      <ymin>" << ymin << "</ymin>\n";
        ofs << "      <xmax>" << xmax << "</xmax>\n";
        ofs << "      <ymax>" << ymax << "</ymax>\n";
        ofs << "    </bndbox>\n";
        ofs << "  </object>\n";
    }
}

/** 有目标物：写入带 person 框的 VOC 预标注 */
bool writeVocXmlWithObjects(const std::string &xml_path, const std::string &folder_name,
                            const std::string &image_filename, const std::string &image_path,
                            int width, int height, int depth,
                            const std::vector<PeopleCountingResult> &results)
{
    std::ofstream ofs(xml_path);
    if (!ofs.is_open())
        return false;

    if (!writeVocXmlHeader(ofs, folder_name, image_filename, image_path, width, height, depth))
        return false;
    writeVocObjects(ofs, width, height, results);
    ofs << "</annotation>\n";
    return ofs.good();
}

/** 无目标物：写入空 object 的 VOC，训练负样本仍需与图片一一对应的 xml */
bool writeEmptyVocXml(const std::string &xml_path, const std::string &image_filename,
                      const std::string &image_path, int width, int height, int depth)
{
    std::ofstream ofs(xml_path);
    if (!ofs.is_open())
        return false;

    if (!writeVocXmlHeader(ofs, "without_target", image_filename, image_path, width, height, depth))
        return false;
    // 无 <object> 节点，仅保留图像尺寸等元信息
    ofs << "</annotation>\n";
    return ofs.good();
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <输入图片或文件夹> [--resume] [yolofast|nanodet] [输出根目录]\n"
                  << "  文件夹会递归扫描子目录中的 jpg/png/bmp/webp\n"
                  << "  --resume  断点续跑：跳过 processed.txt 中已处理项\n"
                  << "  nanodet  模型（默认）: models/people_counting/nanodet-plus-20261109-op.param(.bin)，单类 person\n"
                  << "  yolofast 模型: models/people_counting/person_counting_fastest_coco.param(.bin)\n"
                  << "  每次新任务在输出根目录下创建 run_时间戳/，run_active 为指向它的链接\n"
                  << "    with_target/xml/    有目标物 VOC 预标注\n"
                  << "    without_target/xml/ 无目标物空 object VOC\n"
                  << "    processed.txt       断点续跑清单\n"
                  << "  输出根目录默认: result/\n";
        return 1;
    }

    PeopleCountingBackend backend = PeopleCountingBackend::NanoDet;
    std::string output_root = "result";
    bool resume_mode = false;
    for (int i = 2; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--resume")
            resume_mode = true;
        else if (arg == "yolofast")
            backend = PeopleCountingBackend::YoloFast;
        else if (arg == "nanodet")
            backend = PeopleCountingBackend::NanoDet;
        else
            output_root = arg;
    }

    const std::string model_dir = std::string(ALG_MODELS_DIR) + "/people_counting/";
    std::string param_path;
    std::string bin_path;
    if (backend == PeopleCountingBackend::NanoDet)
    {
        param_path = model_dir + "nanodet-plus-20261109-op.param";
        bin_path = model_dir + "nanodet-plus-20261109-op.bin";
    }
    else
    {
        param_path = model_dir + "person_counting_fastest_coco.param";
        bin_path = model_dir + "person_counting_fastest_coco.bin";
    }

    PeopleCounting counting;
    if (!counting.init(param_path.c_str(), bin_path.c_str(), backend))
    {
        std::cerr << "PeopleCounting::init 失败，请检查模型路径与 .bin 是否存在\n";
        return 1;
    }

    const std::string input_path = argv[1];
    bool is_dir_input = false;
    std::vector<std::string> image_paths;
    if (!collectImagePaths(input_path, image_paths, is_dir_input))
    {
        std::cerr << "未找到图片: " << input_path << std::endl;
        return 1;
    }

    if (output_root.back() == '/')
        output_root.pop_back();

    ensureDirectory(output_root.c_str());

    std::string run_dir;
    if (resume_mode)
    {
        const std::string active = runActiveLinkPath(output_root);
        struct stat st{};
        if (lstat(active.c_str(), &st) == 0)
            run_dir = resolveRunDir(active);
        else
            run_dir = findLatestRunDir(output_root);
        if (run_dir.empty())
        {
            std::cerr << "续跑失败：未找到 run_active 或 run_* 目录，请先完整跑一轮或去掉 --resume\n";
            return 1;
        }
    }
    else
    {
        run_dir = output_root + "/run_" + makeRunTimestamp();
        ensureDirectory(run_dir.c_str());
        updateRunActiveLink(output_root, run_dir);
        run_dir = resolveRunDir(run_dir);
    }

    const std::string dir_with_target = run_dir + "/with_target";
    const std::string dir_without_target = run_dir + "/without_target";
    const std::string dir_with_xml = dir_with_target + "/xml";
    const std::string dir_without_xml = dir_without_target + "/xml";
    ensureDirectory(run_dir.c_str());
    ensureDirectory(dir_with_target.c_str());
    ensureDirectory(dir_without_target.c_str());
    ensureDirectory(dir_with_xml.c_str());
    ensureDirectory(dir_without_xml.c_str());

    std::unordered_set<std::string> processed_set = loadProcessedSet(run_dir);
    const size_t already_done = processed_set.size();

    const size_t subdir_count = countUniqueSubdirs(image_paths, input_path, is_dir_input);
    printScanSummary(input_path, is_dir_input, image_paths.size(), subdir_count, resume_mode, run_dir,
                     already_done, image_paths.size() - already_done);

    for (const auto &image_path : image_paths)
    {
        cv::Mat warm = cv::imread(image_path);
        if (!warm.empty())
        {
            const int64_t warm_start = cv::getTickCount();
            counting.analyze(warm);
            std::cout << "模型预热: " << demo_tick_ms(warm_start) << " ms（不计入统计）" << std::endl;
            break;
        }
    }

    const char *backend_name = (backend == PeopleCountingBackend::NanoDet) ? "NanoDet" : "YoloFast";
    const double tick_freq = cv::getTickFrequency();
    RunStats stats;
    stats.total = image_paths.size();
    DemoStatGate stat_gate;

    const auto batch_start = std::chrono::steady_clock::now();
    size_t loop_idx = 0;
    ProgressReporter progress(image_paths.size());

    for (const auto &image_path : image_paths)
    {
        ++loop_idx;
        const std::string rel_path =
            is_dir_input ? relativeImagePath(input_path, image_path) : basenameWithExt(image_path);
        const std::string rel_stem = replaceExtension(rel_path, "");

        if (processed_set.count(rel_path) > 0)
        {
            ++stats.skipped;
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - batch_start).count();
            progress.update(loop_idx, elapsed, stats);
            continue;
        }

        const int64_t frame_start = cv::getTickCount();

        const int64_t read_start = cv::getTickCount();
        cv::Mat frame = cv::imread(image_path);
        const double read_ms = (cv::getTickCount() - read_start) * 1000.0 / tick_freq;
        if (frame.empty())
        {
            std::cerr << "\n无法读取图像: " << image_path << std::endl;
            ++stats.failed;
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - batch_start).count();
            progress.update(loop_idx, elapsed, stats);
            continue;
        }

        const int64_t infer_start = cv::getTickCount();
        const std::vector<PeopleCountingResult> results = counting.analyze(frame);
        const double infer_ms = (cv::getTickCount() - infer_start) * 1000.0 / tick_freq;
        const bool has_target = !results.empty();
        const std::string image_filename = basenameWithExt(rel_path);
        const int depth = frame.channels();

        const int64_t save_start = cv::getTickCount();
        bool ok = false;
        if (has_target)
        {
            const std::string out_xml_path = dir_with_xml + "/" + rel_stem + ".xml";
            ensureParentDirs(out_xml_path);

            ok = true;
            if (kSaveImages)
            {
                const std::string out_vis_path = dir_with_target + "/vis/" + rel_stem + "_vis.jpg";
                ensureParentDirs(out_vis_path);
                cv::Mat vis = frame.clone();
                for (const auto &result : results)
                {
                    cv::rectangle(vis, cv::Point(result.xmin, result.ymin),
                                  cv::Point(result.xmax, result.ymax), cv::Scalar(0, 255, 0), 2);
                    cv::putText(vis, std::to_string(result.score), cv::Point(result.xmin, result.ymin),
                                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);
                }
                ok = cv::imwrite(out_vis_path, vis);
            }
            ok = ok && writeVocXmlWithObjects(out_xml_path, "with_target", image_filename, image_path,
                                              frame.cols, frame.rows, depth, results);
            if (!ok)
                std::cerr << "\n保存失败: " << out_xml_path << std::endl;
        }
        else
        {
            // 无目标物：仅写 xml，引用原图路径，避免再复制一份图片（30 万张时磁盘 I/O 极大）
            if (kSaveWithoutXml)
            {
                const std::string out_xml_path = dir_without_xml + "/" + rel_stem + ".xml";
                ensureParentDirs(out_xml_path);
                ok = writeEmptyVocXml(out_xml_path, image_filename, image_path, frame.cols, frame.rows,
                                      depth);
                if (!ok)
                    std::cerr << "\n保存失败: " << out_xml_path << std::endl;
            }
            else
            {
                ok = true;
            }
        }
        const double save_ms = (cv::getTickCount() - save_start) * 1000.0 / tick_freq;
        (void)frame_start;

        if (!ok)
        {
            ++stats.failed;
        }
        else
        {
            // 只追加 processed.txt，不在热循环里 insert set。
            // image_paths 已 sort+unique；续跑依赖启动时 loadProcessedSet。
            // 热循环 insert 会与检测缓冲交错分配，RSS 可涨到十余 GB 被 OOM kill。
            appendProcessed(run_dir, rel_path);
            ++stats.processed;
            const bool count_stat = stat_gate.should_count();
            if (count_stat)
            {
                stats.read_ms += read_ms;
                stats.infer_ms += infer_ms;
                stats.save_ms += save_ms;
                ++stats.stat_count;
            }
            stats.total_persons += static_cast<int>(results.size());
            if (has_target)
                ++stats.count_with;
            else
                ++stats.count_without;
        }

        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - batch_start).count();
        progress.update(loop_idx, elapsed, stats);
    }

    const double total_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - batch_start).count();
    progress.update(image_paths.size(), total_sec, stats, true);
    progress.finish();
    writeStatsSummary(run_dir, stats, total_sec, backend_name);
    printFinalSummary(stats, total_sec, run_dir, backend_name);
    return stats.failed > 0 ? 1 : 0;
}
