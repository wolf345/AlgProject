/**
 * @file person_attr_main.cpp
 * @brief NanoDet 人体检测 + person-attributes-recognition-crossroad-0230
 *
 * 用法：
 *   ./person_attr_main <图片或文件夹> [输出目录]
 */

#include "demo_benchmark.h"
#include "person_attr.h"
#include "person_detect_nanodet.h"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

const char *kAttrEn[PERSON_ATTR_NUM] = {
    "male", "bag", "backpack", "hat", "longsleeve", "longpants", "longhair", "coat",
};
const char *kAttrZh[PERSON_ATTR_NUM] = {
    "男", "手提包", "背包", "帽子", "长袖", "长裤", "长发", "外套",
};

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
        "*.jpg", "*.jpeg", "*.JPG", "*.JPEG", "*.png", "*.PNG", "*.bmp", "*.BMP", "*.webp", "*.WEBP",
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

cv::Rect clipBox(const NanoDetBox &box, const cv::Mat &frame)
{
    int x1 = static_cast<int>(std::round(box.x1));
    int y1 = static_cast<int>(std::round(box.y1));
    int x2 = static_cast<int>(std::round(box.x2));
    int y2 = static_cast<int>(std::round(box.y2));
    x1 = std::max(0, std::min(x1, frame.cols - 1));
    y1 = std::max(0, std::min(y1, frame.rows - 1));
    x2 = std::max(0, std::min(x2, frame.cols));
    y2 = std::max(0, std::min(y2, frame.rows));
    if (x2 <= x1 || y2 <= y1)
        return cv::Rect();
    return cv::Rect(x1, y1, x2 - x1, y2 - y1);
}

std::string attrLine(const PersonAttrResult &attr)
{
    std::ostringstream ss;
    ss << (attr.isMale() ? "M" : "F");
    for (int i = 1; i < PERSON_ATTR_NUM; ++i)
    {
        if (attr.present(i))
            ss << " " << kAttrEn[i];
    }
    return ss.str();
}

void drawColorChip(cv::Mat &vis, cv::Point origin, const cv::Vec3b &bgr, int size)
{
    cv::rectangle(vis, origin, cv::Point(origin.x + size, origin.y + size),
                  cv::Scalar(bgr[0], bgr[1], bgr[2]), cv::FILLED);
    cv::rectangle(vis, origin, cv::Point(origin.x + size, origin.y + size), cv::Scalar(255, 255, 255), 1);
}

void drawResults(cv::Mat &vis, const std::vector<NanoDetBox> &boxes, const std::vector<cv::Rect> &rois,
                 const std::vector<PersonAttrResult> &attrs)
{
    const int min_side = std::min(vis.cols, vis.rows);
    const int thickness = std::max(2, min_side / 180);
    const double font = std::max(0.45, min_side / 700.0);
    for (size_t i = 0; i < boxes.size(); ++i)
    {
        const cv::Rect &roi = rois[i];
        if (roi.area() <= 0)
            continue;
        cv::rectangle(vis, roi, cv::Scalar(0, 220, 0), thickness);
        if (i >= attrs.size() || !attrs[i].valid)
            continue;

        const std::string label = attrLine(attrs[i]);
        int baseline = 0;
        const cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, font, thickness, &baseline);
        int text_x = roi.x;
        if (text_x + text_size.width > vis.cols)
            text_x = std::max(0, vis.cols - text_size.width);
        const cv::Point org(text_x, std::max(text_size.height + 2, roi.y));
        cv::rectangle(vis, cv::Point(org.x, org.y - text_size.height - baseline),
                      cv::Point(std::min(vis.cols - 1, org.x + text_size.width), org.y + baseline),
                      cv::Scalar(0, 220, 0), cv::FILLED);
        cv::putText(vis, label, org, cv::FONT_HERSHEY_SIMPLEX, font, cv::Scalar(0, 0, 0), thickness, cv::LINE_AA);

        const int chip = std::max(12, min_side / 40);
        int chip_x = std::min(vis.cols - chip - 2, roi.x + roi.width + 4);
        int chip_y = std::max(0, roi.y);
        if (attrs[i].has_top_color)
            drawColorChip(vis, cv::Point(chip_x, chip_y), attrs[i].top_color, chip);
        if (attrs[i].has_bottom_color)
            drawColorChip(vis, cv::Point(chip_x, std::min(vis.rows - chip - 1, chip_y + chip + 4)), attrs[i].bottom_color,
                          chip);

        auto drawPoint = [&](float nx, float ny, const cv::Scalar &color) {
            const int px = roi.x + static_cast<int>(nx * roi.width);
            const int py = roi.y + static_cast<int>(ny * roi.height);
            cv::circle(vis, cv::Point(std::max(0, std::min(vis.cols - 1, px)), std::max(0, std::min(vis.rows - 1, py))),
                       std::max(2, thickness), color, cv::FILLED, cv::LINE_AA);
        };
        drawPoint(attrs[i].top_x, attrs[i].top_y, cv::Scalar(0, 255, 255));
        drawPoint(attrs[i].bottom_x, attrs[i].bottom_y, cv::Scalar(255, 128, 0));
    }
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <输入图片或文件夹> [输出目录]\n"
                  << "  检测: models/people_counting/nanodet-plus-260529-op\n"
                  << "  属性: models/person_attr/person-attr-crossroad-0230-opt（阈值 0.5）\n"
                  << "  输出目录默认: result_person_attr/\n";
        return 1;
    }

    const std::string output_dir = (argc >= 3) ? argv[2] : "result_person_attr";
    const double tick_freq = cv::getTickFrequency();

    PersonDetectNanodet detector;
    if (detector.loadModel(ALG_MODELS_DIR "/people_counting/nanodet-plus-260529-op.param",
                           ALG_MODELS_DIR "/people_counting/nanodet-plus-260529-op.bin") != 0)
    {
        std::cerr << "加载 nanodet 失败\n";
        return 1;
    }
    PersonAttr attrib;
    if (attrib.loadModel(ALG_MODELS_DIR "/person_attr/person-attr-crossroad-0230-opt.param",
                         ALG_MODELS_DIR "/person_attr/person-attr-crossroad-0230-opt.bin") != 0)
    {
        std::cerr << "加载 person-attr-crossroad-0230 失败\n";
        return 1;
    }

    std::vector<std::string> image_paths;
    collectImagePaths(argv[1], image_paths);
    if (image_paths.empty())
    {
        std::cerr << "未找到图片: " << argv[1] << std::endl;
        return 1;
    }
    mkdir(output_dir.c_str(), 0755);
    std::cout << std::fixed << std::setprecision(2);

    int failed = 0;
    DemoStatGate stat_gate;
    double total_ms = 0.0;
    for (const auto &image_path : image_paths)
    {
        const int64_t frame_start = cv::getTickCount();
        cv::Mat frame = cv::imread(image_path);
        if (frame.empty())
        {
            std::cerr << "无法读取: " << image_path << std::endl;
            ++failed;
            continue;
        }

        std::vector<NanoDetBox> boxes;
        detector.detection(frame, boxes);
        std::vector<cv::Rect> rois(boxes.size());
        std::vector<PersonAttrResult> attrs(boxes.size());
        for (size_t i = 0; i < boxes.size(); ++i)
        {
            rois[i] = clipBox(boxes[i], frame);
            if (rois[i].area() <= 0)
                continue;
            attrib.predict(frame(rois[i]), attrs[i]);
        }

        cv::Mat vis = frame.clone();
        drawResults(vis, boxes, rois, attrs);
        const std::string out_path = output_dir + "/" + basenameNoExt(image_path) + "_attr.jpg";
        if (!cv::imwrite(out_path, vis))
        {
            std::cerr << "保存失败: " << out_path << std::endl;
            ++failed;
        }

        const double frame_ms = (cv::getTickCount() - frame_start) * 1000.0 / tick_freq;
        const bool count_stat = stat_gate.should_count();
        if (count_stat)
            total_ms += frame_ms;

        std::cout << image_path << " -> " << boxes.size() << " 人"
                  << " | total " << frame_ms << " ms" << demo_stat_tag(count_stat);
        for (size_t i = 0; i < boxes.size(); ++i)
        {
            std::cout << " | p" << i;
            if (!attrs[i].valid)
            {
                std::cout << "=无效";
                continue;
            }
            std::cout << "=" << (attrs[i].isMale() ? "男" : "女");
            for (int k = 1; k < PERSON_ATTR_NUM; ++k)
            {
                if (attrs[i].present(k))
                    std::cout << "/" << kAttrZh[k];
            }
            std::cout << std::setprecision(3);
            for (int k = 0; k < PERSON_ATTR_NUM; ++k)
                std::cout << " " << kAttrEn[k] << "=" << attrs[i].prob[k];
            if (attrs[i].has_top_color)
                std::cout << " topBGR=" << (int)attrs[i].top_color[0] << "," << (int)attrs[i].top_color[1] << ","
                          << (int)attrs[i].top_color[2];
            if (attrs[i].has_bottom_color)
                std::cout << " botBGR=" << (int)attrs[i].bottom_color[0] << "," << (int)attrs[i].bottom_color[1] << ","
                          << (int)attrs[i].bottom_color[2];
            std::cout << std::setprecision(2);
        }
        std::cout << " | save " << out_path << std::endl;
    }

    if (stat_gate.stat_count > 0)
        std::cout << "整帧平均: " << (total_ms / stat_gate.stat_count) << " ms/张（不含首帧）" << std::endl;
    std::cout << "完成，结果目录: " << output_dir << std::endl;
    return failed > 0 ? 1 : 0;
}
