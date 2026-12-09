/**
 * @file face_fastface_main.cpp
 * @brief 人脸检测 + FastFace 性别年龄
 *
 * 模型：det_500m-opt + fastface-large-128 / small-112 / teacher-v2s-128
 *
 * 用法：
 *   ./face_fastface_main [--model large|small|teacher] <图片或文件夹> [输出目录]
 */

#include "face_detect_scrfd.h"
#include "face_fastface.h"
#include "demo_benchmark.h"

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

void drawDetKps(cv::Mat &vis, const ScrfdFaceBox &box)
{
    const int min_side = std::min(vis.cols, vis.rows);
    const int kps_radius = std::max(2, min_side / 100);
    for (int k = 0; k < SCRFD_NUM_KPS; ++k)
    {
        const cv::Scalar color =
            (k == 0 || k == 3) ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
        const cv::Point pt(static_cast<int>(box.kps[k][0]), static_cast<int>(box.kps[k][1]));
        cv::circle(vis, pt, kps_radius, color, -1, cv::LINE_AA);
        cv::circle(vis, pt, kps_radius + 1, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
}

void drawResults(cv::Mat &vis, const std::vector<ScrfdFaceBox> &boxes,
                 const std::vector<FaceFastfaceResult> &attrs)
{
    const int min_side = std::min(vis.cols, vis.rows);
    const int line_thickness = std::max(2, min_side / 80);
    const double font_scale = std::max(0.45, min_side / 500.0);
    const size_t n = std::min(boxes.size(), attrs.size());
    for (size_t i = 0; i < n; ++i)
    {
        if (!attrs[i].valid)
            continue;
        const auto &box = boxes[i];
        const cv::Point p1(static_cast<int>(box.x1), static_cast<int>(box.y1));
        const cv::Point p2(static_cast<int>(box.x2), static_cast<int>(box.y2));
        cv::rectangle(vis, p1, p2, cv::Scalar(0, 255, 0), line_thickness);
        drawDetKps(vis, box);

        std::ostringstream label_ss;
        label_ss << (attrs[i].gender == 1 ? "M" : "F") << " " << attrs[i].age;
        const std::string label = label_ss.str();
        int baseline = 0;
        cv::Size text_size =
            cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, font_scale, line_thickness, &baseline);
        cv::Point text_org(p1.x, std::max(text_size.height, p1.y));
        cv::rectangle(vis, cv::Point(text_org.x, text_org.y - text_size.height - baseline),
                      cv::Point(text_org.x + text_size.width, text_org.y + baseline),
                      cv::Scalar(0, 255, 0), cv::FILLED);
        cv::putText(vis, label, text_org, cv::FONT_HERSHEY_SIMPLEX, font_scale, cv::Scalar(0, 0, 0),
                    line_thickness, cv::LINE_AA);
    }
}

bool parseVariant(const std::string &name, FaceFastfaceVariant &variant)
{
    if (name == "large" || name == "large128")
        variant = FaceFastfaceVariant::Large128;
    else if (name == "small" || name == "small112")
        variant = FaceFastfaceVariant::Small112;
    else if (name == "teacher" || name == "v2s")
        variant = FaceFastfaceVariant::TeacherV2s;
    else
        return false;
    return true;
}

} // namespace

int main(int argc, char **argv)
{
    FaceFastfaceVariant variant = FaceFastfaceVariant::Large128;
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc)
        {
            if (!parseVariant(argv[++i], variant))
            {
                std::cerr << "未知模型: " << argv[i] << "\n";
                return 1;
            }
        }
        else
        {
            args.push_back(arg);
        }
    }

    if (args.empty())
    {
        std::cerr << "用法: " << argv[0] << " [--model large|small|teacher] <输入图片或文件夹> [输出目录]\n"
                  << "  检测模型: models/face/det_500m-opt.param(.bin)\n"
                  << "  属性模型: models/face/" << faceFastfaceModelStem(variant) << ".param(.bin)\n"
                  << "  large=MobileNetV3-Large 128，small=MobileNetV3-Small 112，teacher=EfficientNetV2-S 128\n"
                  << "  输出目录默认: result_face_fastface/\n";
        return 1;
    }

    const std::string output_dir = args.size() >= 2 ? args[1] : "result_face_fastface";
    const std::string stem = faceFastfaceModelStem(variant);
    const std::string param = std::string(ALG_MODELS_DIR) + "/face/" + stem + ".param";
    const std::string bin = std::string(ALG_MODELS_DIR) + "/face/" + stem + ".bin";
    const double tick_freq = cv::getTickFrequency();

    FaceDetectScrfd detector;
    if (detector.loadModel(ALG_MODELS_DIR "/face/det_500m-opt.param",
                           ALG_MODELS_DIR "/face/det_500m-opt.bin") != 0)
    {
        std::cerr << "加载 det_500m 失败\n";
        return 1;
    }

    FaceFastface attr(variant);
    if (attr.loadModel(param.c_str(), bin.c_str()) != 0)
    {
        std::cerr << "加载 " << stem << " 失败\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "FastFace 模型: " << faceFastfaceVariantName(variant) << std::endl;

    std::vector<std::string> image_paths;
    collectImagePaths(args[0], image_paths);
    if (image_paths.empty())
    {
        std::cerr << "未找到图片: " << args[0] << std::endl;
        return 1;
    }
    if (image_paths.size() > 1)
        std::cout << "输入类型: 文件夹，共 " << image_paths.size() << " 张图片" << std::endl;
    else
        std::cout << "输入类型: 单张图片" << std::endl;

    mkdir(output_dir.c_str(), 0755);

    for (const auto &image_path : image_paths)
    {
        cv::Mat warm = cv::imread(image_path);
        if (warm.empty())
            continue;
        std::vector<ScrfdFaceBox> warm_boxes;
        const int64_t warm_start = cv::getTickCount();
        detector.detection(warm, warm_boxes);
        if (!warm_boxes.empty())
        {
            FaceFastfaceResult warm_attr;
            attr.predict(warm, warm_boxes[0], warm_attr);
        }
        std::cout << "模型预热: " << demo_tick_ms(warm_start) << " ms（不计入统计）" << std::endl;
        break;
    }

    int failed = 0;
    double total_detect_ms = 0.0;
    double total_attr_ms = 0.0;
    double total_frame_ms = 0.0;
    DemoStatGate stat_gate;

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

        const int64_t detect_start = cv::getTickCount();
        std::vector<ScrfdFaceBox> boxes;
        detector.detection(frame, boxes);
        const double detect_ms = (cv::getTickCount() - detect_start) * 1000.0 / tick_freq;

        const int64_t attr_start = cv::getTickCount();
        std::vector<FaceFastfaceResult> attrs(boxes.size());
        int attr_faces = 0;
        for (size_t i = 0; i < boxes.size(); ++i)
        {
            if (attr.predict(frame, boxes[i], attrs[i]) == 0)
                ++attr_faces;
        }
        const double attr_ms = (cv::getTickCount() - attr_start) * 1000.0 / tick_freq;

        cv::Mat vis = frame.clone();
        if (!boxes.empty() && attr_faces > 0)
            drawResults(vis, boxes, attrs);

        const std::string out_path = output_dir + "/" + basenameNoExt(image_path) + "_fastface.jpg";
        const bool saved = cv::imwrite(out_path, vis);
        const double frame_ms = (cv::getTickCount() - frame_start) * 1000.0 / tick_freq;

        const bool count_stat = stat_gate.should_count();
        if (count_stat)
        {
            total_detect_ms += detect_ms;
            total_attr_ms += attr_ms;
            total_frame_ms += frame_ms;
        }

        std::cout << image_path << " -> " << boxes.size() << " 张人脸, 属性 " << attr_faces << " 张"
                  << " | detect " << detect_ms << " ms, attr " << attr_ms << " ms, total " << frame_ms
                  << " ms" << demo_stat_tag(count_stat);
        for (size_t i = 0; i < attrs.size(); ++i)
        {
            if (!attrs[i].valid)
                continue;
            std::cout << " | face" << i << "=" << (attrs[i].gender == 1 ? "M" : "F") << "/" << attrs[i].age
                      << " pF=" << attrs[i].female_prob << " pM=" << attrs[i].male_prob;
        }
        std::cout << " | save " << out_path << std::endl;
        if (!saved)
        {
            std::cerr << "保存失败: " << out_path << std::endl;
            ++failed;
        }
    }

    if (stat_gate.stat_count > 0)
    {
        std::cout << "检测平均: " << (total_detect_ms / stat_gate.stat_count) << " ms/张"
                  << "，属性平均: " << (total_attr_ms / stat_gate.stat_count) << " ms/张"
                  << "，整帧平均: " << (total_frame_ms / stat_gate.stat_count) << " ms/张（不含首帧）"
                  << std::endl;
    }
    std::cout << "完成，结果目录: " << output_dir << std::endl;
    return failed > 0 ? 1 : 0;
}
