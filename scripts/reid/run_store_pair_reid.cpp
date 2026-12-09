/**
 * 门店相邻帧 ReID 比对：左右拼接两帧 person crop，图上标注是否同人。
 *
 * 用法：
 *   run_store_pair_reid <图片目录> <VOC xml目录> <输出目录> [阈值=0.55] [reid_n|reid_m]
 */
#include "reid_api.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sys/stat.h>

namespace {

bool ensureDir(const std::string &dir)
{
    if (dir.empty())
        return false;
    struct stat st{};
    if (stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode))
        return true;
    return mkdir(dir.c_str(), 0755) == 0 || (errno == EEXIST);
}

void ensureParent(const std::string &file_path)
{
    for (size_t i = 1; i < file_path.size(); ++i)
    {
        if (file_path[i] != '/')
            continue;
        ensureDir(file_path.substr(0, i));
    }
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

struct Box
{
    int xmin = 0, ymin = 0, xmax = 0, ymax = 0;
    int area() const { return std::max(0, xmax - xmin) * std::max(0, ymax - ymin); }
};

bool parseLargestPersonBox(const std::string &xml_path, Box &out)
{
    std::ifstream ifs(xml_path);
    if (!ifs)
        return false;
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    Box best{};
    int best_area = -1;
    size_t pos = 0;
    while (true)
    {
        const size_t obj = content.find("<object>", pos);
        if (obj == std::string::npos)
            break;
        const size_t obj_end = content.find("</object>", obj);
        if (obj_end == std::string::npos)
            break;
        const std::string block = content.substr(obj, obj_end - obj);
        auto read_tag = [&](const char *tag, int &v) -> bool {
            const std::string open = std::string("<") + tag + ">";
            const std::string close = std::string("</") + tag + ">";
            const size_t a = block.find(open);
            const size_t b = block.find(close);
            if (a == std::string::npos || b == std::string::npos || b <= a)
                return false;
            v = std::atoi(block.substr(a + open.size(), b - a - open.size()).c_str());
            return true;
        };
        Box box{};
        if (read_tag("xmin", box.xmin) && read_tag("ymin", box.ymin) && read_tag("xmax", box.xmax) &&
            read_tag("ymax", box.ymax))
        {
            const int a = box.area();
            if (a > best_area)
            {
                best_area = a;
                best = box;
            }
        }
        pos = obj_end + 1;
    }
    if (best_area < 0)
        return false;
    out = best;
    return true;
}

cv::Rect clampBox(const Box &b, int w, int h)
{
    int x1 = std::max(0, std::min(b.xmin, w - 1));
    int y1 = std::max(0, std::min(b.ymin, h - 1));
    int x2 = std::max(0, std::min(b.xmax, w - 1));
    int y2 = std::max(0, std::min(b.ymax, h - 1));
    if (x2 <= x1 || y2 <= y1)
        return {};
    return cv::Rect(x1, y1, x2 - x1, y2 - y1);
}

cv::Mat resizeKeepHeight(const cv::Mat &src, int target_h)
{
    if (src.empty())
        return cv::Mat(target_h, target_h / 2, CV_8UC3, cv::Scalar(40, 40, 40));
    const double scale = static_cast<double>(target_h) / src.rows;
    cv::Mat out;
    cv::resize(src, out, cv::Size(std::max(1, static_cast<int>(src.cols * scale)), target_h));
    return out;
}

cv::Mat buildPairCanvas(const cv::Mat &left_full, const cv::Rect &left_box, const cv::Mat &right_full,
                        const cv::Rect &right_box, float sim, float threshold, const std::string &left_name,
                        const std::string &right_name)
{
    const bool same = sim >= threshold;
    cv::Mat L = left_full.clone();
    cv::Mat R = right_full.clone();
    if (!left_box.empty())
        cv::rectangle(L, left_box, cv::Scalar(0, 255, 0), 2);
    if (!right_box.empty())
        cv::rectangle(R, right_box, cv::Scalar(0, 255, 0), 2);

    const int panel_h = 480;
    cv::Mat left_panel = resizeKeepHeight(L, panel_h);
    cv::Mat right_panel = resizeKeepHeight(R, panel_h);
    const int gap = 16;
    const int banner_h = 110;
    const int w = left_panel.cols + right_panel.cols + gap;
    const int h = panel_h + banner_h;
    cv::Mat canvas(h, w, CV_8UC3, cv::Scalar(24, 24, 24));
    left_panel.copyTo(canvas(cv::Rect(0, 0, left_panel.cols, left_panel.rows)));
    right_panel.copyTo(canvas(cv::Rect(left_panel.cols + gap, 0, right_panel.cols, right_panel.rows)));

    const cv::Scalar verdict_color = same ? cv::Scalar(0, 220, 0) : cv::Scalar(0, 80, 255);
    const std::string verdict = same ? "SAME person" : "DIFFERENT person";
    char line1[256];
    snprintf(line1, sizeof(line1), "%s | sim=%.4f | thr=%.2f", verdict.c_str(), sim, threshold);
    cv::putText(canvas, line1, cv::Point(16, panel_h + 36), cv::FONT_HERSHEY_SIMPLEX, 0.9, verdict_color, 2,
                cv::LINE_AA);
    cv::putText(canvas, "L: " + left_name, cv::Point(16, panel_h + 68), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(200, 200, 200), 1, cv::LINE_AA);
    cv::putText(canvas, "R: " + right_name, cv::Point(16, panel_h + 94), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(200, 200, 200), 1, cv::LINE_AA);
    return canvas;
}

struct Sample
{
    std::string path;
    std::string name;
    cv::Mat image;
    cv::Rect box;
    std::vector<float> embedding;
    bool ok = false;
};

} // namespace

int main(int argc, char **argv)
{
    if (argc < 4)
    {
        std::cerr << "用法: " << argv[0]
                  << " <图片目录> <VOC xml目录> <输出目录> [阈值=0.55] [n|m]\n";
        return 1;
    }
    const std::string img_dir = argv[1];
    const std::string xml_dir = argv[2];
    const std::string out_dir = argv[3];
    const float threshold = (argc >= 5) ? static_cast<float>(std::atof(argv[4])) : 0.55f;
    ReidModelVariant variant = ReidModelVariant::N;
    if (argc >= 6)
    {
        const std::string m = argv[5];
        if (m == "m" || m == "M")
            variant = ReidModelVariant::M;
    }

    ensureDir(out_dir);
    const std::string pair_dir = out_dir + "/pairs";
    ensureDir(pair_dir);

    std::vector<cv::String> found;
    cv::glob(img_dir + "/*.jpg", found, false);
    std::vector<cv::String> found2;
    cv::glob(img_dir + "/*.JPG", found2, false);
    found.insert(found.end(), found2.begin(), found2.end());
    std::sort(found.begin(), found.end());
    found.erase(std::unique(found.begin(), found.end()), found.end());
    if (found.empty())
    {
        std::cerr << "未找到图片: " << img_dir << std::endl;
        return 1;
    }

    ReidAPI reid;
    reid.set_num_threads(4);
    if (!reid.load(variant, false))
    {
        std::cerr << "ReID 模型加载失败\n";
        return 1;
    }
    std::cout << "model=" << reidModelVariantName(variant) << " images=" << found.size()
              << " threshold=" << threshold << std::endl;

    std::vector<Sample> samples;
    samples.reserve(found.size());
    int extract_fail = 0;
    for (size_t i = 0; i < found.size(); ++i)
    {
        Sample s;
        s.path = found[i];
        s.name = basenameNoExt(s.path);
        s.image = cv::imread(s.path);
        if (s.image.empty())
        {
            ++extract_fail;
            samples.push_back(std::move(s));
            continue;
        }
        const std::string xml_path = xml_dir + "/" + s.name + ".xml";
        Box box{};
        if (!parseLargestPersonBox(xml_path, box))
        {
            ++extract_fail;
            samples.push_back(std::move(s));
            continue;
        }
        s.box = clampBox(box, s.image.cols, s.image.rows);
        if (s.box.empty() || reid.extract(s.image, s.box, s.embedding) != 0)
        {
            ++extract_fail;
            samples.push_back(std::move(s));
            continue;
        }
        s.ok = true;
        samples.push_back(std::move(s));
        if ((i + 1) % 200 == 0 || i + 1 == found.size())
            std::cout << "extract [" << (i + 1) << "/" << found.size() << "] fail=" << extract_fail << std::endl;
    }

    const std::string csv_path = out_dir + "/pair_reid.csv";
    std::ofstream csv(csv_path);
    csv << "left,right,similarity,threshold,same,out_path\n";

    int pair_ok = 0;
    int same_n = 0;
    int diff_n = 0;
    for (size_t i = 0; i + 1 < samples.size(); ++i)
    {
        const Sample &a = samples[i];
        const Sample &b = samples[i + 1];
        if (!a.ok || !b.ok)
            continue;
        const float sim = ReidAPI::cosineSimilarity(a.embedding, b.embedding);
        const bool same = sim >= threshold;
        if (same)
            ++same_n;
        else
            ++diff_n;

        cv::Mat canvas =
            buildPairCanvas(a.image, a.box, b.image, b.box, sim, threshold, a.name, b.name);
        const std::string out_name =
            a.name + "__vs__" + b.name + (same ? "_SAME" : "_DIFF") + ".jpg";
        const std::string out_path = pair_dir + "/" + out_name;
        ensureParent(out_path);
        if (!cv::imwrite(out_path, canvas))
            continue;
        csv << a.name << "," << b.name << "," << std::fixed << std::setprecision(6) << sim << "," << threshold
            << "," << (same ? 1 : 0) << "," << out_path << "\n";
        ++pair_ok;
        if (pair_ok % 200 == 0)
            std::cout << "pairs saved " << pair_ok << " (same=" << same_n << " diff=" << diff_n << ")\n";
    }
    csv.close();

    std::ofstream summary(out_dir + "/summary.txt");
    summary << "store_images=" << found.size() << "\n"
            << "extract_fail=" << extract_fail << "\n"
            << "pairs=" << pair_ok << "\n"
            << "same=" << same_n << "\n"
            << "diff=" << diff_n << "\n"
            << "threshold=" << threshold << "\n"
            << "model=" << reidModelVariantName(variant) << "\n"
            << "pair_dir=" << pair_dir << "\n"
            << "csv=" << csv_path << "\n";
    summary.close();

    std::cout << "完成 pairs=" << pair_ok << " same=" << same_n << " diff=" << diff_n << "\n"
              << "输出: " << pair_dir << "\n"
              << "CSV: " << csv_path << "\n";
    return pair_ok > 0 ? 0 : 1;
}
