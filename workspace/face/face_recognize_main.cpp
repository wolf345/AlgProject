/**
 * @file face_recognize_main.cpp
 * @brief 人脸特征提取 / 1:1 比对 PC 端测试
 *
 * 功能：
 *   - 单图：检测最大人脸，打印 512 维特征向量
 *   - 双图：1:1 余弦相似度比对，保存拼接对比图
 *   - 文件夹：所有图片两两比对，输出 pairs.csv + 拼接图
 *
 * 模型：det_500m-opt（含 5 点对齐） + w600k_mbf-opt 或 w600k_r50-opt
 * 比对阈值：余弦相似度 ≥ 0.4 判定 SAME
 * mbf 与 r50 的特征不能交叉比对。
 *
 * 编译：make -j face_recognize_main
 *
 * 用法：
 *   ./face_recognize_main [--model mbf|r50] <图片>
 *   ./face_recognize_main [--model mbf|r50] <图片1> <图片2> [输出目录]
 *   ./face_recognize_main [--model mbf|r50] <文件夹> [输出目录]
 *
 * 输出：result_face_recognize/run_<时间戳>/（pairs.csv + 拼接 jpg）
 *
 * 快捷脚本：scripts/face/test_face_recognize.sh
 */

#include "face_detect_scrfd.h"
#include "face_recognize_mbf.h"
#include "demo_benchmark.h"

#include <algorithm>
#include <ctime>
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

constexpr float kMatchThreshold = 0.4f;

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

struct RecognizeCli
{
    FaceRecognizeVariant model = FaceRecognizeVariant::Mbf;
    std::vector<std::string> args;
};

bool parseRecognizeCli(int argc, char **argv, RecognizeCli &cli)
{
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--model")
        {
            if (i + 1 >= argc)
            {
                std::cerr << "--model 需要参数 mbf 或 r50\n";
                return false;
            }
            const std::string value = argv[++i];
            if (value == "mbf" || value == "w600k_mbf")
                cli.model = FaceRecognizeVariant::Mbf;
            else if (value == "r50" || value == "w600k_r50")
                cli.model = FaceRecognizeVariant::R50;
            else
            {
                std::cerr << "--model 仅支持 mbf 或 r50\n";
                return false;
            }
        }
        else if (arg == "--help" || arg == "-h")
        {
            return false;
        }
        else
        {
            cli.args.push_back(arg);
        }
    }
    return !cli.args.empty();
}

std::string recognizeModelPath(FaceRecognizeVariant variant, const char *ext)
{
    std::string path = std::string(ALG_MODELS_DIR) + "/face/" + faceRecognizeModelStem(variant) + ext;
    return path;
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

void ensureDirectory(const std::string &dir)
{
    mkdir(dir.c_str(), 0755);
}

const ScrfdFaceBox *largestFace(const std::vector<ScrfdFaceBox> &boxes)
{
    if (boxes.empty())
        return nullptr;
    const ScrfdFaceBox *best = &boxes[0];
    float best_area = 0.f;
    for (const auto &box : boxes)
    {
        const float area = (box.x2 - box.x1) * (box.y2 - box.y1);
        if (area > best_area)
        {
            best_area = area;
            best = &box;
        }
    }
    return best;
}

void drawDetKps(cv::Mat &vis, const ScrfdFaceBox &box, int kps_radius)
{
    for (int k = 0; k < SCRFD_NUM_KPS; ++k)
    {
        const cv::Scalar color =
            (k == 0 || k == 3) ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
        const cv::Point pt(static_cast<int>(box.kps[k][0]), static_cast<int>(box.kps[k][1]));
        cv::circle(vis, pt, kps_radius, color, -1, cv::LINE_AA);
        cv::circle(vis, pt, kps_radius + 1, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
}

void drawRecognizeFaces(cv::Mat &vis, const std::vector<ScrfdFaceBox> &boxes,
                        const ScrfdFaceBox *selected)
{
    const int min_side = std::min(vis.cols, vis.rows);
    const int line_thin = std::max(1, min_side / 120);
    const int line_thick = std::max(2, min_side / 60);
    const int kps_radius = std::max(2, min_side / 100);
    const double font_scale = std::max(0.35, min_side / 500.0);

    for (const auto &box : boxes)
    {
        const bool is_selected = (selected != nullptr && &box == selected);
        const cv::Scalar box_color = is_selected ? cv::Scalar(0, 255, 0) : cv::Scalar(180, 180, 180);
        const int thickness = is_selected ? line_thick : line_thin;

        const cv::Point p1(static_cast<int>(box.x1), static_cast<int>(box.y1));
        const cv::Point p2(static_cast<int>(box.x2), static_cast<int>(box.y2));
        cv::rectangle(vis, p1, p2, box_color, thickness);
        drawDetKps(vis, box, kps_radius);

        if (is_selected)
        {
            std::ostringstream score_ss;
            score_ss << std::fixed << std::setprecision(2) << box.score;
            const std::string score_text = score_ss.str();
            int baseline = 0;
            cv::Size text_size = cv::getTextSize(score_text, cv::FONT_HERSHEY_SIMPLEX, font_scale,
                                                 thickness, &baseline);
            cv::Point text_org(p1.x, std::max(text_size.height, p1.y));
            cv::rectangle(vis, cv::Point(text_org.x, text_org.y - text_size.height - baseline),
                          cv::Point(text_org.x + text_size.width, text_org.y + baseline),
                          cv::Scalar(0, 255, 0), cv::FILLED);
            cv::putText(vis, score_text, text_org, cv::FONT_HERSHEY_SIMPLEX, font_scale,
                        cv::Scalar(0, 0, 0), thickness, cv::LINE_AA);
        }
    }
}

cv::Mat resizeToHeight(const cv::Mat &img, int target_h)
{
    if (img.empty() || target_h <= 0)
        return img;
    const double scale = static_cast<double>(target_h) / img.rows;
    const int new_w = std::max(1, static_cast<int>(img.cols * scale));
    cv::Mat out;
    cv::resize(img, out, cv::Size(new_w, target_h));
    return out;
}

void drawTextBlock(cv::Mat &img, const std::vector<std::string> &lines, int y_start)
{
    const int min_side = std::min(img.cols, img.rows);
    const double font_scale = std::max(0.45, min_side / 900.0);
    const int thickness = std::max(1, min_side / 400);
    int y = y_start;
    for (const auto &line : lines)
    {
        int baseline = 0;
        cv::Size text_size =
            cv::getTextSize(line, cv::FONT_HERSHEY_SIMPLEX, font_scale, thickness, &baseline);
        cv::rectangle(img, cv::Point(8, y - text_size.height - 4),
                      cv::Point(8 + text_size.width + 12, y + baseline + 4), cv::Scalar(0, 0, 0),
                      cv::FILLED);
        cv::putText(img, line, cv::Point(12, y), cv::FONT_HERSHEY_SIMPLEX, font_scale,
                    cv::Scalar(255, 255, 255), thickness, cv::LINE_AA);
        y += text_size.height + baseline + 10;
    }
}

cv::Mat buildCompareCanvas(const cv::Mat &vis1, const cv::Mat &vis2, const std::string &label1,
                           const std::string &label2, float similarity, int faces1, int faces2,
                           float score1, float score2, double pipeline_ms)
{
    const int target_h = 480;
    cv::Mat left = resizeToHeight(vis1, target_h);
    cv::Mat right = resizeToHeight(vis2, target_h);

    const int gap = 8;
    const int banner_h = 120;
    cv::Mat canvas(left.rows + banner_h, left.cols + right.cols + gap, CV_8UC3, cv::Scalar(32, 32, 32));
    left.copyTo(canvas(cv::Rect(0, 0, left.cols, left.rows)));
    right.copyTo(canvas(cv::Rect(left.cols + gap, 0, right.cols, right.rows)));

    const int split_x = left.cols + gap / 2;
    cv::line(canvas, cv::Point(split_x, 0), cv::Point(split_x, left.rows), cv::Scalar(80, 80, 80), 2);

    std::ostringstream sim_ss;
    sim_ss << std::fixed << std::setprecision(4) << similarity;
    const bool is_match = similarity >= kMatchThreshold;

    std::ostringstream score1_ss;
    score1_ss << std::fixed << std::setprecision(2) << score1;
    std::ostringstream score2_ss;
    score2_ss << std::fixed << std::setprecision(2) << score2;

    const std::vector<std::string> left_lines = {
        "IMG1: " + label1,
        "faces=" + std::to_string(faces1) + "  det=" + score1_ss.str(),
    };
    const std::vector<std::string> right_lines = {
        "IMG2: " + label2,
        "faces=" + std::to_string(faces2) + "  det=" + score2_ss.str(),
    };
    cv::Mat left_roi = canvas(cv::Rect(0, 0, left.cols, left.rows));
    cv::Mat right_roi = canvas(cv::Rect(left.cols + gap, 0, right.cols, right.rows));
    drawTextBlock(left_roi, left_lines, 28);
    drawTextBlock(right_roi, right_lines, 28);

    std::ostringstream banner1;
    banner1 << "cosine sim = " << sim_ss.str() << "  threshold=" << kMatchThreshold;
    std::ostringstream banner2;
    banner2 << "result: " << (is_match ? "SAME PERSON" : "DIFFERENT") << "  |  pipeline "
            << std::fixed << std::setprecision(1) << pipeline_ms << " ms";

    const cv::Scalar match_color = is_match ? cv::Scalar(0, 200, 0) : cv::Scalar(0, 80, 255);
    cv::rectangle(canvas, cv::Rect(0, left.rows, canvas.cols, banner_h), cv::Scalar(20, 20, 20),
                  cv::FILLED);
    cv::putText(canvas, banner1.str(), cv::Point(16, left.rows + 36), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
    cv::putText(canvas, banner2.str(), cv::Point(16, left.rows + 80), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                match_color, 2, cv::LINE_AA);

    return canvas;
}

struct PairRecognizeResult
{
    std::vector<ScrfdFaceBox> boxes1;
    std::vector<ScrfdFaceBox> boxes2;
    const ScrfdFaceBox *selected1 = nullptr;
    const ScrfdFaceBox *selected2 = nullptr;
    std::vector<float> feat1;
    std::vector<float> feat2;
    bool ok1 = false;
    bool ok2 = false;
};

bool runPairRecognize(const cv::Mat &img1, const cv::Mat &img2, FaceDetectScrfd &detector,
                      FaceRecognizeMbf &recognizer, PairRecognizeResult &result)
{
    result = PairRecognizeResult{};
    if (detector.detection(img1, result.boxes1) != 0)
        return false;
    if (detector.detection(img2, result.boxes2) != 0)
        return false;

    result.selected1 = largestFace(result.boxes1);
    result.selected2 = largestFace(result.boxes2);
    if (result.selected1 == nullptr || result.selected2 == nullptr)
        return false;

    result.ok1 = recognizer.extract(img1, *result.selected1, result.feat1) == 0;
    result.ok2 = recognizer.extract(img2, *result.selected2, result.feat2) == 0;
    return result.ok1 && result.ok2;
}

struct ImageRecognizeCache
{
    std::string path;
    cv::Mat image;
    cv::Mat vis;
    std::vector<ScrfdFaceBox> boxes;
    ScrfdFaceBox selected{};
    bool valid = false;
    std::vector<float> embedding;
    double preprocess_ms = 0.0;
};

bool buildImageCache(const std::string &path, FaceDetectScrfd &detector, FaceRecognizeMbf &recognizer,
                     ImageRecognizeCache &cache, const double tick_freq)
{
    cache = ImageRecognizeCache{};
    cache.path = path;

    const int64_t start = cv::getTickCount();
    cache.image = cv::imread(path);
    if (cache.image.empty())
        return false;

    if (detector.detection(cache.image, cache.boxes) != 0)
        return false;

    const ScrfdFaceBox *best = largestFace(cache.boxes);
    if (best == nullptr)
        return false;

    cache.selected = *best;
    if (recognizer.extract(cache.image, cache.selected, cache.embedding) != 0)
        return false;

    cache.vis = cache.image.clone();
    drawRecognizeFaces(cache.vis, cache.boxes, best);
    cache.valid = true;
    cache.preprocess_ms = (cv::getTickCount() - start) * 1000.0 / tick_freq;
    return true;
}

int runFolderPairwise(const std::vector<std::string> &image_paths, FaceDetectScrfd &detector,
                      FaceRecognizeMbf &recognizer, const std::string &output_dir,
                      const double tick_freq)
{
    std::cout << "输入类型: 文件夹，共 " << image_paths.size() << " 张图片" << std::endl;
    std::cout << "比对模式: 两两组合（含自身）" << std::endl;

    const int64_t cache_start = cv::getTickCount();
    std::vector<ImageRecognizeCache> caches;
    caches.reserve(image_paths.size());

    int read_failed = 0;
    for (const auto &path : image_paths)
    {
        ImageRecognizeCache cache;
        if (!buildImageCache(path, detector, recognizer, cache, tick_freq))
        {
            std::cerr << "跳过（未检测到人脸或读取失败）: " << path << std::endl;
            ++read_failed;
            continue;
        }
        std::cout << path << " -> " << cache.boxes.size() << " 张人脸, 特征 1 张"
                  << " | preprocess " << cache.preprocess_ms << " ms" << std::endl;
        caches.push_back(std::move(cache));
    }
    const double cache_ms = (cv::getTickCount() - cache_start) * 1000.0 / tick_freq;

    if (caches.empty())
    {
        std::cerr << "没有可用于比对的图片\n";
        return 1;
    }

    ensureDirectory(output_dir);
    const std::string run_dir = output_dir + "/run_" + makeRunTimestamp();
    ensureDirectory(run_dir);

    const std::string csv_path = run_dir + "/pairs.csv";
    std::ofstream csv(csv_path);
    csv << "img1,img2,cosine_sim,result,detect1,detect2,compare_ms,save_path\n";

    const int n = static_cast<int>(caches.size());
    const int total_pairs = n * (n + 1) / 2;
    std::cout << "有效图片: " << n << " 张，待比对: " << total_pairs << " 对" << std::endl;
    std::cout << "预处理总耗时: " << cache_ms << " ms" << std::endl;
    std::cout << "本次结果目录: " << run_dir << std::endl;

    int saved = 0;
    int failed = 0;
    int pair_idx = 0;
    double total_compare_ms = 0.0;
    DemoStatGate stat_gate;

    for (int i = 0; i < n; ++i)
    {
        for (int j = i; j < n; ++j)
        {
            ++pair_idx;
            const int64_t pair_start = cv::getTickCount();
            const ImageRecognizeCache &a = caches[static_cast<size_t>(i)];
            const ImageRecognizeCache &b = caches[static_cast<size_t>(j)];

            const float sim = FaceRecognizeMbf::cosineSimilarity(a.embedding, b.embedding);
            const bool is_match = sim >= kMatchThreshold;
            const double pair_ms = (cv::getTickCount() - pair_start) * 1000.0 / tick_freq;
            const bool count_stat = stat_gate.should_count();
            if (count_stat)
                total_compare_ms += pair_ms;

            const std::string name1 = basenameNoExt(a.path);
            const std::string name2 = basenameNoExt(b.path);
            const std::string out_path =
                run_dir + "/" + name1 + "_vs_" + name2 + "_recognize.jpg";

            const cv::Mat canvas = buildCompareCanvas(
                a.vis, b.vis, name1, name2, sim, static_cast<int>(a.boxes.size()),
                static_cast<int>(b.boxes.size()), a.selected.score, b.selected.score, pair_ms);

            if (!cv::imwrite(out_path, canvas))
            {
                std::cerr << "保存失败: " << out_path << std::endl;
                ++failed;
                continue;
            }
            ++saved;

            std::cout << "[" << pair_idx << "/" << total_pairs << "] "
                      << name1 << " vs " << name2 << " | sim=" << std::setprecision(4) << sim
                      << " " << (is_match ? "SAME" : "DIFF") << std::setprecision(2)
                      << " | compare " << pair_ms << " ms" << demo_stat_tag(count_stat)
                      << " | save " << out_path << std::endl;

            csv << name1 << "," << name2 << "," << std::fixed << std::setprecision(4) << sim << ","
                << (is_match ? "SAME" : "DIFF") << "," << std::setprecision(2) << a.selected.score
                << "," << b.selected.score << "," << pair_ms << "," << out_path << "\n";
        }
    }

    csv.close();
    std::cout << "比对完成: 保存 " << saved << " 张，失败 " << failed << " 张，读取跳过 "
              << read_failed << " 张" << std::endl;
    if (stat_gate.stat_count > 0)
        std::cout << "单对平均耗时: " << (total_compare_ms / stat_gate.stat_count)
                  << " ms（不含首帧）" << std::endl;
    std::cout << "pairs.csv: " << csv_path << std::endl;
    std::cout << "完成，结果目录: " << run_dir << std::endl;
    return (failed > 0 || read_failed > 0) ? 1 : 0;
}

} // namespace

int main(int argc, char **argv)
{
    RecognizeCli cli;
    if (!parseRecognizeCli(argc, argv, cli))
    {
        std::cerr << "用法: " << argv[0] << " [--model mbf|r50] <图片或文件夹> [图片2] [输出目录]\n"
                  << "  检测模型: models/face/det_500m-opt.param(.bin)（含 5 点对齐点）\n"
                  << "  识别模型: --model mbf  models/face/w600k_mbf-opt.param(.bin)（默认）\n"
                  << "            --model r50  models/face/w600k_r50-opt.param(.bin)\n"
                  << "  mbf 与 r50 特征不能交叉比对，demo 阈值仍为 0.4\n"
                  << "  单图: 打印最大人脸特征\n"
                  << "  文件夹: 两两比对（含自身），保存拼接图 + pairs.csv\n"
                  << "  双图: 1:1 比对 + 拼接结果图（默认 result_face_recognize/）\n";
        return 1;
    }

    const std::string &input1 = cli.args[0];
    const bool has_second = cli.args.size() >= 2;
    const std::string input2 = has_second ? cli.args[1] : std::string();
    const std::string input3 = cli.args.size() >= 3 ? cli.args[2] : std::string();
    const char *model_name = faceRecognizeVariantName(cli.model);
    const std::string rec_param = recognizeModelPath(cli.model, ".param");
    const std::string rec_bin = recognizeModelPath(cli.model, ".bin");

    const double tick_freq = cv::getTickFrequency();

    const int64_t det_load_start = cv::getTickCount();
    FaceDetectScrfd detector;
    if (detector.loadModel(ALG_MODELS_DIR "/face/det_500m-opt.param", ALG_MODELS_DIR "/face/det_500m-opt.bin") != 0)
    {
        std::cerr << "加载 det_500m 失败\n";
        return 1;
    }
    const double det_load_ms = (cv::getTickCount() - det_load_start) * 1000.0 / tick_freq;

    const int64_t rec_load_start = cv::getTickCount();
    FaceRecognizeMbf recognizer;
    if (recognizer.loadModel(rec_param.c_str(), rec_bin.c_str()) != 0)
    {
        std::cerr << "加载 " << model_name << " 失败: " << rec_param << "\n";
        return 1;
    }
    const double rec_load_ms = (cv::getTickCount() - rec_load_start) * 1000.0 / tick_freq;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "识别模型: " << model_name << std::endl;
    std::cout << "det_500m 加载耗时: " << det_load_ms << " ms" << std::endl;
    std::cout << model_name << " 加载耗时: " << rec_load_ms << " ms" << std::endl;

    const auto runWarmup = [&](const std::string &image_path) {
        cv::Mat warm = cv::imread(image_path);
        if (warm.empty())
            return;
        std::vector<ScrfdFaceBox> warm_boxes;
        const int64_t warm_start = cv::getTickCount();
        detector.detection(warm, warm_boxes);
        if (!warm_boxes.empty())
        {
            std::vector<float> warm_emb;
            const ScrfdFaceBox *box = largestFace(warm_boxes);
            if (box != nullptr)
                recognizer.extract(warm, *box, warm_emb);
        }
        std::cout << "模型预热: " << demo_tick_ms(warm_start) << " ms（不计入统计）" << std::endl;
    };

    const std::string default_output = "result_face_recognize";

    if (has_second && isRegularFile(input2))
    {
        runWarmup(input1);
        const int64_t pair_start = cv::getTickCount();
        cv::Mat img1 = cv::imread(input1);
        cv::Mat img2 = cv::imread(input2);
        if (img1.empty() || img2.empty())
        {
            std::cerr << "无法读取输入图片\n";
            return 1;
        }

        PairRecognizeResult result;
        if (!runPairRecognize(img1, img2, detector, recognizer, result))
        {
            std::cerr << "双图比对失败，请确认两张图均检测到人脸\n";
            return 1;
        }

        const float sim = FaceRecognizeMbf::cosineSimilarity(result.feat1, result.feat2);
        const double pair_ms = (cv::getTickCount() - pair_start) * 1000.0 / tick_freq;

        std::cout << input1 << " -> " << result.boxes1.size() << " 张人脸" << std::endl;
        std::cout << input2 << " -> " << result.boxes2.size() << " 张人脸" << std::endl;
        std::cout << "余弦相似度: " << std::setprecision(4) << sim << " | total " << std::setprecision(2)
                  << pair_ms << " ms" << std::endl;

        cv::Mat vis1 = img1.clone();
        cv::Mat vis2 = img2.clone();
        drawRecognizeFaces(vis1, result.boxes1, result.selected1);
        drawRecognizeFaces(vis2, result.boxes2, result.selected2);

        const cv::Mat canvas = buildCompareCanvas(
            vis1, vis2, basenameNoExt(input1), basenameNoExt(input2), sim,
            static_cast<int>(result.boxes1.size()), static_cast<int>(result.boxes2.size()),
            result.selected1->score, result.selected2->score, pair_ms);

        const std::string output_dir = input3.empty() ? default_output : input3;
        ensureDirectory(output_dir);
        const std::string run_dir = output_dir + "/run_" + makeRunTimestamp();
        ensureDirectory(run_dir);
        const std::string out_path = run_dir + "/" + basenameNoExt(input1) + "_vs_" +
                                     basenameNoExt(input2) + "_recognize.jpg";
        if (!cv::imwrite(out_path, canvas))
        {
            std::cerr << "保存失败: " << out_path << std::endl;
            return 1;
        }
        std::cout << "完成，结果目录: " << run_dir << std::endl;
        std::cout << "save " << out_path << std::endl;
        return 0;
    }

    std::vector<std::string> image_paths;
    collectImagePaths(input1, image_paths);
    if (image_paths.empty())
    {
        std::cerr << "未找到图片: " << input1 << std::endl;
        return 1;
    }

    if (isDirectory(input1))
    {
        for (const auto &image_path : image_paths)
        {
            cv::Mat warm = cv::imread(image_path);
            if (!warm.empty())
            {
                runWarmup(image_path);
                break;
            }
        }
        const std::string output_dir = input2.empty() ? default_output : input2;
        return runFolderPairwise(image_paths, detector, recognizer, output_dir, tick_freq);
    }

    for (const auto &image_path : image_paths)
    {
        cv::Mat warm = cv::imread(image_path);
        if (!warm.empty())
        {
            runWarmup(image_path);
            break;
        }
    }

    std::cout << "输入类型: 单张图片" << std::endl;

    int failed = 0;
    int processed = 0;
    double total_detect_ms = 0.0;
    double total_recognize_ms = 0.0;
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

        const int64_t rec_start = cv::getTickCount();
        int rec_faces = 0;
        std::vector<float> embedding;
        const ScrfdFaceBox *box = largestFace(boxes);
        if (box != nullptr && recognizer.extract(frame, *box, embedding) == 0)
            rec_faces = 1;
        const double recognize_ms = (cv::getTickCount() - rec_start) * 1000.0 / tick_freq;

        const double frame_ms = (cv::getTickCount() - frame_start) * 1000.0 / tick_freq;
        ++processed;
        const bool count_stat = stat_gate.should_count();
        if (count_stat)
        {
            total_detect_ms += detect_ms;
            total_recognize_ms += recognize_ms;
            total_frame_ms += frame_ms;
        }

        std::cout << image_path << " -> " << boxes.size() << " 张人脸, 特征 " << rec_faces
                  << " 张"
                  << " | read " << read_ms << " ms"
                  << ", detect " << detect_ms << " ms"
                  << ", recognize " << recognize_ms << " ms"
                  << ", total " << frame_ms << " ms" << demo_stat_tag(count_stat);
        if (!embedding.empty())
            std::cout << " | feat[0]=" << embedding[0];
        std::cout << std::endl;
    }

    if (stat_gate.stat_count > 0)
    {
        std::cout << "检测平均耗时: " << (total_detect_ms / stat_gate.stat_count) << " ms/张"
                  << "，识别平均: " << (total_recognize_ms / stat_gate.stat_count) << " ms/张"
                  << "，整帧平均: " << (total_frame_ms / stat_gate.stat_count)
                  << " ms/张（不含首帧）" << std::endl;
    }
    return failed > 0 ? 1 : 0;
}
