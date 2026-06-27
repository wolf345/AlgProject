/**
 * @file face_genderage_main.cpp
 * @brief 人脸检测 + 性别年龄估计 PC 端测试
 *
 * 功能：
 *   - SCRFD 检测人脸，对每张脸预测性别（M/F）和年龄
 *   - 在图上标注结果并保存
 *
 * 模型：det_500m-opt + genderage-opt
 *
 * 编译：make -j face_genderage_main
 *
 * 用法：
 *   ./face_genderage_main <图片或文件夹> [输出目录]
 *
 * 输出：<输出目录>/<文件名>_genderage.jpg，默认 result_face_genderage/
 *
 * 快捷脚本：scripts/face/test_face_genderage.sh
 */

#include "face_detect_scrfd.h"
#include "face_genderage.h"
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

void drawGenderAgeResults(cv::Mat &vis, const std::vector<ScrfdFaceBox> &boxes,
                          const std::vector<FaceGenderAgeResult> &attrs)
{
    const int min_side = std::min(vis.cols, vis.rows);
    const int line_thickness = std::max(2, min_side / 80);
    const double font_scale = std::max(0.45, min_side / 500.0);

    const size_t n = std::min(boxes.size(), attrs.size());
    for (size_t i = 0; i < n; ++i)
    {
        const auto &box = boxes[i];
        const auto &attr = attrs[i];
        if (!attr.valid)
            continue;

        const cv::Point p1(static_cast<int>(box.x1), static_cast<int>(box.y1));
        const cv::Point p2(static_cast<int>(box.x2), static_cast<int>(box.y2));
        cv::rectangle(vis, p1, p2, cv::Scalar(0, 255, 0), line_thickness);
        drawDetKps(vis, box);

        std::ostringstream label_ss;
        label_ss << (attr.gender == 1 ? "M" : "F") << " " << attr.age;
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

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <输入图片或文件夹> [输出目录]\n"
                  << "  检测模型: models/face/det_500m-opt.param(.bin)\n"
                  << "  属性模型: models/face/genderage-opt.param(.bin)\n"
                  << "  输出目录默认: result_face_genderage/\n";
        return 1;
    }

    const std::string output_dir = (argc >= 3) ? argv[2] : "result_face_genderage";
    const double tick_freq = cv::getTickFrequency();

    const int64_t det_load_start = cv::getTickCount();
    FaceDetectScrfd detector;
    if (detector.loadModel(ALG_MODELS_DIR "/face/det_500m-opt.param", ALG_MODELS_DIR "/face/det_500m-opt.bin") != 0)
    {
        std::cerr << "加载 det_500m 失败\n";
        return 1;
    }
    const double det_load_ms = (cv::getTickCount() - det_load_start) * 1000.0 / tick_freq;

    const int64_t ga_load_start = cv::getTickCount();
    FaceGenderAge genderage;
    if (genderage.loadModel(ALG_MODELS_DIR "/face/genderage-opt.param",
                            ALG_MODELS_DIR "/face/genderage-opt.bin") != 0)
    {
        std::cerr << "加载 genderage 失败\n";
        return 1;
    }
    const double ga_load_ms = (cv::getTickCount() - ga_load_start) * 1000.0 / tick_freq;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "det_500m 加载耗时: " << det_load_ms << " ms" << std::endl;
    std::cout << "genderage 加载耗时: " << ga_load_ms << " ms" << std::endl;

    std::vector<std::string> image_paths;
    collectImagePaths(argv[1], image_paths);
    if (image_paths.empty())
    {
        std::cerr << "未找到图片: " << argv[1] << std::endl;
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
            FaceGenderAgeResult warm_attr;
            genderage.predict(warm, warm_boxes[0], warm_attr);
        }
        std::cout << "模型预热: " << demo_tick_ms(warm_start) << " ms（不计入统计）" << std::endl;
        break;
    }

    int failed = 0;
    int processed = 0;
    double total_detect_ms = 0.0;
    double total_genderage_ms = 0.0;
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

        const int64_t ga_start = cv::getTickCount();
        std::vector<FaceGenderAgeResult> attrs(boxes.size());
        int attr_faces = 0;
        for (size_t i = 0; i < boxes.size(); ++i)
        {
            if (genderage.predict(frame, boxes[i], attrs[i]) == 0)
                ++attr_faces;
        }
        const double genderage_ms = (cv::getTickCount() - ga_start) * 1000.0 / tick_freq;

        cv::Mat vis = frame.clone();
        if (!boxes.empty() && attr_faces > 0)
            drawGenderAgeResults(vis, boxes, attrs);

        const int64_t vis_start = cv::getTickCount();
        const std::string out_path = output_dir + "/" + basenameNoExt(image_path) + "_genderage.jpg";
        const bool saved = cv::imwrite(out_path, vis);
        const double vis_ms = (cv::getTickCount() - vis_start) * 1000.0 / tick_freq;
        const double frame_ms = (cv::getTickCount() - frame_start) * 1000.0 / tick_freq;

        ++processed;
        const bool count_stat = stat_gate.should_count();
        if (count_stat)
        {
            total_detect_ms += detect_ms;
            total_genderage_ms += genderage_ms;
            total_frame_ms += frame_ms;
        }

        std::cout << image_path << " -> " << boxes.size() << " 张人脸, 属性 " << attr_faces << " 张"
                  << " | read " << read_ms << " ms"
                  << ", detect " << detect_ms << " ms"
                  << ", genderage " << genderage_ms << " ms"
                  << ", vis+save " << vis_ms << " ms"
                  << ", total " << frame_ms << " ms" << demo_stat_tag(count_stat);
        for (size_t i = 0; i < boxes.size(); ++i)
        {
            if (i >= attrs.size() || !attrs[i].valid)
                continue;
            std::cout << " | face" << i << "=" << (attrs[i].gender == 1 ? "M" : "F") << "/"
                      << attrs[i].age;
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
        std::cout << "检测平均耗时: " << (total_detect_ms / stat_gate.stat_count) << " ms/张"
                  << "，属性平均: " << (total_genderage_ms / stat_gate.stat_count) << " ms/张"
                  << "，整帧平均: " << (total_frame_ms / stat_gate.stat_count)
                  << " ms/张（不含首帧）" << std::endl;
    }
    std::cout << "完成，结果目录: " << output_dir << std::endl;
    return failed > 0 ? 1 : 0;
}
