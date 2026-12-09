/**
 * @file paddle_person_attr_main.cpp
 * @brief NanoDet 人体检测 + PP-Human 行人属性（PP-LCNet / PP-HGNet）
 *
 * 用法：
 *   ./paddle_person_attr_main <图片或文件夹> [输出目录] [lcnet|hgnet]
 */

#include "demo_benchmark.h"
#include "paddle_person_attr.h"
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

const char *kUpperEn[4] = {"UpperStride", "UpperLogo", "UpperPlaid", "UpperSplice"};
const char *kLowerEn[6] = {"LowerStripe", "LowerPattern", "LongCoat", "Trousers", "Shorts", "Skirt"};
const char *kBagEn[3] = {"HandBag", "ShoulderBag", "Backpack"};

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

std::string attrLine(const PaddlePersonAttrResult &attr)
{
    std::ostringstream ss;
    ss << (attr.isFemale() ? "Female" : "Male");
    ss << " " << PADDLE_PERSON_ATTR_NAMES[attr.ageIndex()];
    ss << " " << PADDLE_PERSON_ATTR_NAMES[attr.directionIndex()];
    ss << " " << (attr.longSleeve() ? "LongSleeve" : "ShortSleeve");
    if (attr.hasHat())
        ss << " Hat";
    if (attr.hasGlasses())
        ss << " Glasses";
    if (attr.hasHoldObject())
        ss << " Hold";
    if (attr.hasBoots())
        ss << " Boots";
    if (attr.upperStyleIndex() >= 0)
        ss << " " << kUpperEn[attr.upperStyleIndex() - 4];
    bool has_lower = false;
    for (int i = 0; i < 6; ++i)
    {
        if (attr.above(8 + i, PADDLE_PERSON_ATTR_THRESHOLD))
        {
            ss << " " << kLowerEn[i];
            has_lower = true;
        }
    }
    if (!has_lower)
        ss << " " << kLowerEn[attr.argmax(8, 14) - 8];
    const int bag = attr.bagIndex();
    if (bag >= 0)
        ss << " " << kBagEn[bag];
    return ss.str();
}

void drawResults(cv::Mat &vis, const std::vector<NanoDetBox> &boxes, const std::vector<cv::Rect> &rois,
                 const std::vector<PaddlePersonAttrResult> &attrs)
{
    const int min_side = std::min(vis.cols, vis.rows);
    const int thickness = std::max(2, min_side / 180);
    const double font = std::max(0.45, min_side / 900.0);
    for (size_t i = 0; i < boxes.size(); ++i)
    {
        const cv::Rect &roi = rois[i];
        if (roi.area() <= 0)
            continue;
        cv::rectangle(vis, roi, cv::Scalar(0, 180, 255), thickness);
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
                      cv::Scalar(0, 180, 255), cv::FILLED);
        cv::putText(vis, label, org, cv::FONT_HERSHEY_SIMPLEX, font, cv::Scalar(0, 0, 0), std::max(1, thickness - 1),
                    cv::LINE_AA);
    }
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <输入图片或文件夹> [输出目录] [lcnet|hgnet]\n"
                  << "  检测: models/people_counting/nanodet-plus-260529-op\n"
                  << "  lcnet: models/person_attr/pplcnet-person-attr-945-opt（默认，轻量）\n"
                  << "  hgnet: models/person_attr/pphgnet-person-attr-954-opt（高精度）\n"
                  << "  输出目录默认: result_paddle_person_attr/\n";
        return 1;
    }

    const std::string output_dir = (argc >= 3) ? argv[2] : "result_paddle_person_attr";
    std::string which = (argc >= 4) ? argv[3] : "lcnet";
    for (char &ch : which)
    {
        if (ch >= 'A' && ch <= 'Z')
            ch = static_cast<char>(ch - 'A' + 'a');
    }
    const bool use_hgnet = which == "hgnet" || which == "pphgnet" || which == "high";
    const char *param = use_hgnet ? ALG_MODELS_DIR "/person_attr/pphgnet-person-attr-954-opt.param"
                                  : ALG_MODELS_DIR "/person_attr/pplcnet-person-attr-945-opt.param";
    const char *bin = use_hgnet ? ALG_MODELS_DIR "/person_attr/pphgnet-person-attr-954-opt.bin"
                                : ALG_MODELS_DIR "/person_attr/pplcnet-person-attr-945-opt.bin";
    const char *model_name = use_hgnet ? "PPHGNet_small" : "PPLCNet_x1_0";

    const double tick_freq = cv::getTickFrequency();

    PersonDetectNanodet detector;
    if (detector.loadModel(ALG_MODELS_DIR "/people_counting/nanodet-plus-260529-op.param",
                           ALG_MODELS_DIR "/people_counting/nanodet-plus-260529-op.bin") != 0)
    {
        std::cerr << "加载 nanodet 失败\n";
        return 1;
    }
    PaddlePersonAttr attrib;
    if (attrib.loadModel(param, bin) != 0)
    {
        std::cerr << "加载 " << model_name << " 失败: " << param << std::endl;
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
    std::cout << "属性模型: " << model_name << std::endl;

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
        std::vector<PaddlePersonAttrResult> attrs(boxes.size());
        for (size_t i = 0; i < boxes.size(); ++i)
        {
            rois[i] = clipBox(boxes[i], frame);
            if (rois[i].area() <= 0)
                continue;
            attrib.predict(frame(rois[i]), attrs[i]);
        }

        cv::Mat vis = frame.clone();
        drawResults(vis, boxes, rois, attrs);
        const std::string out_path = output_dir + "/" + basenameNoExt(image_path) + "_pattr.jpg";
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
            std::cout << "=" << (attrs[i].isFemale() ? "女" : "男") << "/" << PADDLE_PERSON_ATTR_NAMES_ZH[attrs[i].ageIndex()]
                      << "/" << PADDLE_PERSON_ATTR_NAMES_ZH[attrs[i].directionIndex()] << "/"
                      << (attrs[i].longSleeve() ? "长袖" : "短袖");
            if (attrs[i].hasHat())
                std::cout << "/帽子";
            if (attrs[i].hasGlasses())
                std::cout << "/眼镜";
            if (attrs[i].hasHoldObject())
                std::cout << "/正面持物";
            if (attrs[i].hasBoots())
                std::cout << "/靴子";
            if (attrs[i].upperStyleIndex() >= 0)
                std::cout << "/" << PADDLE_PERSON_ATTR_NAMES_ZH[attrs[i].upperStyleIndex()];
            bool has_lower = false;
            for (int k = 8; k < 14; ++k)
            {
                if (attrs[i].above(k, PADDLE_PERSON_ATTR_THRESHOLD))
                {
                    std::cout << "/" << PADDLE_PERSON_ATTR_NAMES_ZH[k];
                    has_lower = true;
                }
            }
            if (!has_lower)
                std::cout << "/" << PADDLE_PERSON_ATTR_NAMES_ZH[attrs[i].argmax(8, 14)];
            const int bag = attrs[i].bagIndex();
            if (bag >= 0)
                std::cout << "/" << PADDLE_PERSON_ATTR_NAMES_ZH[15 + bag];

            std::cout << std::setprecision(3);
            for (int k = 0; k < PADDLE_PERSON_ATTR_NUM; ++k)
                std::cout << " " << PADDLE_PERSON_ATTR_NAMES[k] << "=" << attrs[i].prob[k];
            std::cout << std::setprecision(2);
        }
        std::cout << " | save " << out_path << std::endl;
    }

    if (stat_gate.stat_count > 0)
        std::cout << "整帧平均: " << (total_ms / stat_gate.stat_count) << " ms/张（不含首帧）" << std::endl;
    std::cout << "完成，结果目录: " << output_dir << std::endl;
    return failed > 0 ? 1 : 0;
}
