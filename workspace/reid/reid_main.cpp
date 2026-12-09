/**
 * @file reid_main.cpp
 * @brief YOLO26m-reid PC 端 demo：NanoDet 人体框 ROI + 512 维特征 / 双图相似度
 *
 * Pipeline: nanodet-plus-260529-op 检测 person -> 最大框 ROI -> yolo26m-reid
 *
 * 编译：make -j reid_main
 * 用法：
 *   ./reid_main [--model m|n] <图片> [输出目录]
 *   ./reid_main [--model m|n] <文件夹> [输出目录]
 *
 * 每张图仅做 orig ROI vs jitter ROI 自比对，不跨图对比。
 *
 * 输出：<输出目录>/run_<YYYYMMDD_HHMMSS>/（pairs.csv + 拼接 jpg）
 *
 * 模型：
 *   检测 models/people_counting/nanodet-plus-260529-op.param/.bin
 *   ReID  models/reid/yolo26{m,n}-reid-opt.param/.bin  （--model m|n）
 */

#include "person_reid_api.h"
#include "reid_api.h"
#include "demo_benchmark.h"

#include <algorithm>
#include <cerrno>
#include <ctime>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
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

bool isRegularFile(const std::string &path)
{
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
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
    if (dir.empty())
        return false;
    if (isDirectory(dir))
        return true;
    if (mkdir(dir.c_str(), 0755) == 0)
        return true;
    return errno == EEXIST && isDirectory(dir);
}

std::string makeRunTimestamp()
{
    std::time_t now = std::time(nullptr);
    std::tm tm_buf{};
    localtime_r(&now, &tm_buf);
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
}

std::string makeRunDir(const std::string &output_dir, const char *model_name)
{
    const std::string run_dir = output_dir + "/run_" + makeRunTimestamp() + "_" + model_name;
    return run_dir;
}

bool parseReidModelVariant(const std::string &text, ReidModelVariant &variant)
{
    if (text == "n" || text == "N")
    {
        variant = ReidModelVariant::N;
        return true;
    }
    if (text == "m" || text == "M")
    {
        variant = ReidModelVariant::M;
        return true;
    }
    return false;
}

bool parsePositiveInt(const std::string &text, int &value)
{
    char *end = nullptr;
    errno = 0;
    const long parsed = std::strtol(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0' || parsed <= 0 ||
        parsed > std::numeric_limits<int>::max())
        return false;
    value = static_cast<int>(parsed);
    return true;
}

struct ReidDemoArgs
{
    ReidModelVariant model = ReidModelVariant::N;
    int jitter_trials = 5;
    std::vector<std::string> positional;
};

bool parseDemoArgs(int argc, char **argv, ReidDemoArgs &args)
{
    args = ReidDemoArgs{};
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--model")
        {
            if (i + 1 >= argc)
            {
                std::cerr << "--model 需要参数 m 或 n\n";
                return false;
            }
            if (!parseReidModelVariant(argv[++i], args.model))
            {
                std::cerr << "--model 仅支持 m 或 n\n";
                return false;
            }
            continue;
        }
        if (arg == "--jitter-trials")
        {
            if (i + 1 >= argc)
            {
                std::cerr << "--jitter-trials 需要正整数\n";
                return false;
            }
            if (!parsePositiveInt(argv[++i], args.jitter_trials))
            {
                std::cerr << "--jitter-trials 需要正整数\n";
                return false;
            }
            continue;
        }
        if (!arg.empty() && arg[0] == '-')
        {
            std::cerr << "未知参数: " << arg << "\n";
            return false;
        }
        args.positional.push_back(arg);
    }
    if (args.positional.empty())
        return false;
    if (args.positional.size() > 2)
    {
        std::cerr << "位置参数过多\n";
        return false;
    }
    return true;
}

struct JitterTrial
{
    PersonReidResult jitter;
    float sim = 0.f;
};

int drawTextLine(cv::Mat &canvas, const std::string &text, int x, int y, double font_scale, int thickness,
                 const cv::Scalar &color)
{
    int baseline = 0;
    const cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, font_scale, thickness, &baseline);
    cv::putText(canvas, text, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX, font_scale, color, thickness,
                cv::LINE_AA);
    return ts.height + baseline;
}

cv::Mat labelCropPanel(const cv::Mat &crop_bgr, const std::string &label)
{
    if (crop_bgr.empty())
        return crop_bgr;

    const double font_scale = 0.55;
    const int thickness = 2;
    int baseline = 0;
    const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, font_scale, thickness, &baseline);
    const int bar_h = std::max(34, ts.height + baseline + 14);

    cv::Mat panel(bar_h + crop_bgr.rows, crop_bgr.cols, CV_8UC3, cv::Scalar(24, 24, 24));
    cv::rectangle(panel, cv::Rect(0, 0, panel.cols, bar_h), cv::Scalar(32, 32, 32), cv::FILLED);
    cv::putText(panel, label, cv::Point(8, 8 + ts.height), cv::FONT_HERSHEY_SIMPLEX, font_scale,
                cv::Scalar(0, 255, 255), thickness, cv::LINE_AA);
    crop_bgr.copyTo(panel(cv::Rect(0, bar_h, crop_bgr.cols, crop_bgr.rows)));
    return panel;
}

cv::Mat resizeKeepHeight(const cv::Mat &src, int target_h)
{
    if (src.empty())
        return cv::Mat(target_h, target_h, CV_8UC3, cv::Scalar(32, 32, 32));
    const double scale = static_cast<double>(target_h) / src.rows;
    cv::Mat out;
    cv::resize(src, out, cv::Size(std::max(1, static_cast<int>(src.cols * scale)), target_h));
    return out;
}

cv::Mat buildSelfCropMosaic(const PersonReidResult &orig, const std::vector<JitterTrial> &trials,
                            const char *model_name, double ms, int jitter_trials)
{
    const int panel_h = 300;
    cv::Mat left = resizeKeepHeight(labelCropPanel(orig.crop_bgr, "orig ROI"), panel_h);

    const int cols = std::min<int>(3, std::max<size_t>(1, trials.size()));
    const int rows = static_cast<int>((trials.size() + cols - 1) / cols);
    const int gap = 8;

    std::vector<cv::Mat> cells;
    cells.reserve(trials.size());
    for (size_t k = 0; k < trials.size(); ++k)
    {
        char label[64];
        snprintf(label, sizeof(label), "j%zu scale=%.2f sim=%.3f", k + 1, trials[k].jitter.roi_scale,
                 trials[k].sim);
        cells.push_back(resizeKeepHeight(labelCropPanel(trials[k].jitter.crop_bgr, label), panel_h));
    }

    int grid_w = 0;
    int grid_h = 0;
    std::vector<int> row_widths(rows, 0);
    std::vector<int> row_heights(rows, 0);
    std::vector<cv::Point> cell_origins(cells.size());
    for (size_t k = 0; k < cells.size(); ++k)
    {
        const int r = static_cast<int>(k / cols);
        const int c = static_cast<int>(k % cols);
        if (c > 0)
            row_widths[r] += gap;
        cell_origins[k].x = row_widths[r];
        row_widths[r] += cells[k].cols;
        row_heights[r] = std::max(row_heights[r], cells[k].rows);
        grid_w = std::max(grid_w, row_widths[r]);
    }
    for (int r = 0; r < rows; ++r)
        grid_h += row_heights[r] + (r > 0 ? gap : 0);
    int y = 0;
    for (int r = 0; r < rows; ++r)
    {
        for (int c = 0; c < cols; ++c)
        {
            const size_t idx = static_cast<size_t>(r * cols + c);
            if (idx >= cell_origins.size())
                break;
            cell_origins[idx].y = y;
        }
        y += row_heights[r] + gap;
    }

    cv::Mat grid(std::max(grid_h, panel_h), std::max(grid_w, 1), CV_8UC3, cv::Scalar(32, 32, 32));
    for (size_t k = 0; k < cells.size(); ++k)
    {
        const cv::Point &origin = cell_origins[k];
        cells[k].copyTo(grid(cv::Rect(origin.x, origin.y, cells[k].cols, cells[k].rows)));
    }

    const int split_gap = 12;
    const int image_h = std::max(left.rows, grid.rows);
    cv::Mat images(image_h, left.cols + grid.cols + split_gap, CV_8UC3, cv::Scalar(32, 32, 32));
    left.copyTo(images(cv::Rect(0, 0, left.cols, left.rows)));
    grid.copyTo(images(cv::Rect(left.cols + split_gap, 0, grid.cols, grid.rows)));

    char line1[160];
    char line2[160];
    float sim_min = 1.f;
    float sim_max = 0.f;
    double sim_sum = 0.0;
    for (const auto &t : trials)
    {
        sim_min = std::min(sim_min, t.sim);
        sim_max = std::max(sim_max, t.sim);
        sim_sum += t.sim;
    }
    if (trials.empty())
        sim_min = sim_max = 0.f;
    const float sim_avg = trials.empty() ? 0.f : static_cast<float>(sim_sum / trials.size());
    snprintf(line1, sizeof(line1), "%s | trials=%d | sim avg=%.3f min=%.3f max=%.3f | %.1f ms", model_name,
             jitter_trials, sim_avg, sim_min, sim_max, ms);
    snprintf(line2, sizeof(line2), "orig ROI vs jitter ROI x%d", jitter_trials);

    const int banner_h = 96;
    cv::Mat canvas(images.rows + banner_h, images.cols, CV_8UC3, cv::Scalar(20, 20, 20));
    images.copyTo(canvas(cv::Rect(0, 0, images.cols, images.rows)));
    const int y0 = images.rows;
    drawTextLine(canvas, line1, 12, y0 + 34, 0.62, 2, cv::Scalar(0, 255, 0));
    drawTextLine(canvas, line2, 12, y0 + 68, 0.52, 1, cv::Scalar(180, 180, 180));
    return canvas;
}

struct ImageReidCache
{
    std::string path;
    cv::Mat image;
    cv::Rect det_box;
    float det_score = 0.f;
    bool valid = false;
    double detect_ms = 0.0;
};

bool buildImageCache(const std::string &path, PersonReidAPI &api, ImageReidCache &cache, const double tick_freq)
{
    cache = ImageReidCache{};
    cache.path = path;

    const int64_t start = cv::getTickCount();
    cache.image = cv::imread(path);
    if (cache.image.empty())
        return false;

    if (api.detect(cache.image, cache.det_box, cache.det_score) != 0)
        return false;

    cache.valid = true;
    cache.detect_ms = (cv::getTickCount() - start) * 1000.0 / tick_freq;
    return true;
}

bool runSelfCropTrials(PersonReidAPI &api, const ImageReidCache &cache, PersonReidResult &result_orig,
                       std::vector<JitterTrial> &trials, int jitter_trials)
{
    trials.clear();
    if (api.extractReid(cache.image, cache.det_box, cache.det_score, result_orig, false) != 0)
        return false;

    trials.reserve(static_cast<size_t>(jitter_trials));
    for (int t = 0; t < jitter_trials; ++t)
    {
        JitterTrial trial;
        if (api.extractReid(cache.image, cache.det_box, cache.det_score, trial.jitter, true) != 0)
            return false;
        trial.sim = PersonReidAPI::cosineSimilarity(result_orig.embedding, trial.jitter.embedding);
        trials.push_back(std::move(trial));
    }
    return true;
}

int saveSelfCropReport(PersonReidAPI &api, const ImageReidCache &cache, const std::string &run_dir,
                       const std::string &name, int jitter_trials, const double tick_freq, bool count_stat,
                       const char *progress_prefix, std::ofstream *csv, double *out_ms)
{
    PersonReidResult result_orig;
    std::vector<JitterTrial> trials;
    const int64_t start = cv::getTickCount();
    if (!runSelfCropTrials(api, cache, result_orig, trials, jitter_trials))
        return -1;

    const double ms = (cv::getTickCount() - start) * 1000.0 / tick_freq;
    if (out_ms)
        *out_ms = ms;

    const cv::Mat canvas = buildSelfCropMosaic(result_orig, trials, api.reid_model_name(), ms, jitter_trials);
    const std::string out_path = run_dir + "/" + name + "_orig_vs_jitter_x" + std::to_string(jitter_trials) + "_reid.jpg";
    if (canvas.empty() || !cv::imwrite(out_path, canvas))
        return -2;

    if (csv)
    {
        for (size_t k = 0; k < trials.size(); ++k)
            *csv << name << "," << (k + 1) << "," << trials[k].sim << "," << trials[k].jitter.roi_scale << ","
                 << ms << "\n";
    }

    float sim_min = 1.f;
    float sim_max = 0.f;
    double sim_sum = 0.0;
    for (const auto &trial : trials)
    {
        sim_min = std::min(sim_min, trial.sim);
        sim_max = std::max(sim_max, trial.sim);
        sim_sum += trial.sim;
    }
    if (trials.empty())
        sim_min = sim_max = 0.f;
    const float sim_avg = trials.empty() ? 0.f : static_cast<float>(sim_sum / trials.size());

    if (progress_prefix != nullptr && progress_prefix[0] != '\0')
        std::cout << progress_prefix;
    std::cout << name << " | trials=" << jitter_trials << " sim avg/min/max=" << std::fixed << std::setprecision(4)
              << sim_avg << "/" << sim_min << "/" << sim_max << std::setprecision(2) << " | " << ms << " ms"
              << demo_stat_tag(count_stat) << std::endl;
    std::cout << "save " << out_path << std::endl;
    return 0;
}

int runSelfCropCompare(PersonReidAPI &api, const std::string &image_path, const std::string &output_dir,
                       const double tick_freq, int jitter_trials, const std::string &run_dir_in = "")
{
    ImageReidCache cache;
    if (!buildImageCache(image_path, api, cache, tick_freq))
    {
        std::cerr << "跳过（未检测到人体或读取失败）: " << image_path << std::endl;
        return 1;
    }

    if (run_dir_in.empty())
    {
        if (!ensureDirectory(output_dir))
        {
            std::cerr << "创建输出目录失败: " << output_dir << std::endl;
            return 1;
        }
    }
    const std::string run_dir = run_dir_in.empty() ? makeRunDir(output_dir, api.reid_model_name()) : run_dir_in;
    if (run_dir_in.empty())
    {
        if (!ensureDirectory(run_dir))
        {
            std::cerr << "创建运行目录失败: " << run_dir << std::endl;
            return 1;
        }
        std::cout << "本次结果目录: " << run_dir << std::endl;
    }

    const std::string name = basenameNoExt(image_path);
    if (saveSelfCropReport(api, cache, run_dir, name, jitter_trials, tick_freq, true, nullptr, nullptr, nullptr) !=
        0)
    {
        std::cerr << "ReID 特征提取失败: " << image_path << std::endl;
        return 1;
    }
    return 0;
}

int runFolderSelfCrop(PersonReidAPI &api, const std::vector<std::string> &image_paths,
                      const std::string &output_dir, const double tick_freq, int jitter_trials)
{
    std::cout << "Pipeline: orig ROI vs jitter ROI x" << jitter_trials << " -> " << api.reid_model_name()
              << std::endl;
    std::cout << "输入类型: 文件夹，共 " << image_paths.size() << " 张图片" << std::endl;

    const int64_t cache_start = cv::getTickCount();
    std::vector<ImageReidCache> caches;
    caches.reserve(image_paths.size());

    int read_failed = 0;
    for (const auto &path : image_paths)
    {
        ImageReidCache cache;
        if (!buildImageCache(path, api, cache, tick_freq))
        {
            std::cerr << "跳过（未检测到人体或读取失败）: " << path << std::endl;
            ++read_failed;
            continue;
        }
        std::cout << path << " -> det=" << cache.det_box.width << "x" << cache.det_box.height
                  << " score=" << cache.det_score << " | detect " << cache.detect_ms << " ms" << std::endl;
        caches.push_back(std::move(cache));
    }
    const double cache_ms = (cv::getTickCount() - cache_start) * 1000.0 / tick_freq;

    if (caches.empty())
    {
        std::cerr << "无有效样本（全部未检测到人体）" << std::endl;
        return 1;
    }

    if (!ensureDirectory(output_dir))
    {
        std::cerr << "创建输出目录失败: " << output_dir << std::endl;
        return 1;
    }
    const std::string run_dir = makeRunDir(output_dir, api.reid_model_name());
    if (!ensureDirectory(run_dir))
    {
        std::cerr << "创建运行目录失败: " << run_dir << std::endl;
        return 1;
    }
    const std::string csv_path = run_dir + "/self_crop.csv";
    std::ofstream csv(csv_path);
    if (!csv.is_open())
    {
        std::cerr << "创建 CSV 失败: " << csv_path << std::endl;
        return 1;
    }
    csv << "# reid_model=" << api.reid_model_name() << ", jitter_trials=" << jitter_trials << "\n";
    csv << "image,trial,similarity,jitter_scale,ms\n";
    std::cout << "ReID 模型: " << api.reid_model_name() << std::endl;
    std::cout << "本次结果目录: " << run_dir << std::endl;
    std::cout << "缓存检测 " << caches.size() << " 张，耗时 " << cache_ms << " ms" << std::endl;

    const size_t n = caches.size();
    size_t idx = 0;
    int saved = 0;
    double total_ms = 0.0;
    DemoStatGate stat_gate;

    for (size_t i = 0; i < n; ++i)
    {
        ++idx;
        const std::string name = basenameNoExt(caches[i].path);
        const bool count_stat = stat_gate.should_count();
        double ms = 0.0;
        char progress[32];
        snprintf(progress, sizeof(progress), "[%zu/%zu] ", idx, n);
        if (saveSelfCropReport(api, caches[i], run_dir, name, jitter_trials, tick_freq, count_stat, progress, &csv,
                               &ms) != 0)
            continue;
        if (count_stat)
            total_ms += ms;
        ++saved;
    }

    csv.close();
    std::cout << "比对完成: 有效 " << caches.size() << " 张, 跳过 " << read_failed << " 张, 保存 " << saved
              << " 张\n";
    if (stat_gate.stat_count > 0)
        std::cout << "单张平均耗时: " << (total_ms / stat_gate.stat_count) << " ms（不含首帧）" << std::endl;
    std::cout << "self_crop.csv: " << csv_path << std::endl;
    std::cout << "完成，结果目录: " << run_dir << std::endl;
    return 0;
}

int runSingleImage(PersonReidAPI &api, const std::string &image_path, const std::string &output_dir,
                   const double tick_freq, int jitter_trials)
{
    std::cout << "ReID 模型: " << api.reid_model_name() << " | jitter_trials=" << jitter_trials << std::endl;
    if (runSelfCropCompare(api, image_path, output_dir, tick_freq, jitter_trials) != 0)
        return 1;
    std::cout << "完成" << std::endl;
    return 0;
}

} // namespace

int main(int argc, char **argv)
{
    ReidDemoArgs args;
    if (!parseDemoArgs(argc, argv, args))
    {
        std::cerr << "用法: " << argv[0]
                  << " [--model m|n] [--jitter-trials N] <图片> [输出目录] | <文件夹> [输出目录]\n"
                  << "  每张图 orig ROI vs N 次随机 jitter ROI（默认 N=5）\n"
                  << "  --model m  yolo26m-reid\n"
                  << "  --model n  yolo26n-reid（默认）\n";
        return 1;
    }

    const double tick_freq = cv::getTickFrequency();
    PersonReidAPI api;
    api.set_num_threads(4);

    const int64_t load_start = cv::getTickCount();
    if (!api.load(args.model, false))
    {
        std::cerr << "模型加载失败，请检查:\n"
                  << "  models/people_counting/nanodet-plus-260529-op.param/.bin\n"
                  << "  models/reid/" << reidModelVariantName(args.model) << "-opt.param/.bin\n";
        return 1;
    }
    std::cout << "ReID 模型: " << api.reid_model_name() << std::endl;
    std::cout << "person reid 加载耗时: " << demo_tick_ms(load_start) << " ms" << std::endl;

    std::cout << "jitter_trials: " << args.jitter_trials << std::endl;

    const std::string default_output = "result_reid";
    const std::vector<std::string> &pos = args.positional;

    if (pos.size() >= 2 && isRegularFile(pos[1]))
    {
        std::cerr << "不支持跨图对比，请传入单张图片或文件夹\n";
        return 1;
    }

    std::vector<std::string> image_paths;
    collectImagePaths(pos[0], image_paths);
    if (image_paths.empty())
    {
        std::cerr << "未找到图片: " << pos[0] << std::endl;
        return 1;
    }

    for (const auto &image_path : image_paths)
    {
        cv::Mat warm = cv::imread(image_path);
        if (!warm.empty())
        {
            PersonReidResult warm_result;
            const int64_t warm_start = cv::getTickCount();
            api.extract(warm, warm_result);
            std::cout << "模型预热: " << demo_tick_ms(warm_start) << " ms（不计入统计）" << std::endl;
            break;
        }
    }

    if (image_paths.size() == 1 && !isDirectory(pos[0]))
    {
        const std::string output_dir = (pos.size() >= 2) ? pos[1] : default_output;
        return runSingleImage(api, image_paths[0], output_dir, tick_freq, args.jitter_trials);
    }

    const std::string output_dir = (pos.size() >= 2) ? pos[1] : default_output;
    return runFolderSelfCrop(api, image_paths, output_dir, tick_freq, args.jitter_trials);
}
