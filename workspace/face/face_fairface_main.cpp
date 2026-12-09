/**
 * @file face_fairface_main.cpp
 * @brief SCRFD 人脸检测 + FairFace ResNet34（人种、性别、年龄段）+ 1k3d68 头部姿态
 *
 * 用法：
 *   ./face_fairface_main <图片或文件夹> [输出目录]
 */

#include "demo_benchmark.h"
#include "face_detect_scrfd.h"
#include "face_fairface.h"
#include "face_landmark_3d68.h"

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

std::string attrLine(const FaceFairfaceResult &attr)
{
    std::ostringstream ss;
    ss << (attr.gender == 0 ? "M" : "F") << " " << FACE_FAIRFACE_AGE[attr.age] << " "
       << FACE_FAIRFACE_RACE_EN[attr.race];
    return ss.str();
}

std::string poseLine(const FaceHeadPose &pose)
{
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(0) << "P" << pose.pitch << " Y" << pose.yaw << " R" << pose.roll;
    return ss.str();
}

void drawLabel(cv::Mat &vis, const std::string &label, cv::Point org, double font, int thickness, const cv::Scalar &bg)
{
    int baseline = 0;
    const cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, font, thickness, &baseline);
    int text_x = std::max(0, org.x);
    if (text_x + text_size.width > vis.cols)
        text_x = std::max(0, vis.cols - text_size.width);
    org.x = text_x;
    org.y = std::max(text_size.height + 2, std::min(org.y, vis.rows - 2));
    cv::rectangle(vis, cv::Point(org.x, org.y - text_size.height - baseline),
                  cv::Point(std::min(vis.cols - 1, org.x + text_size.width), std::min(vis.rows - 1, org.y + baseline)),
                  bg, cv::FILLED);
    cv::putText(vis, label, org, cv::FONT_HERSHEY_SIMPLEX, font, cv::Scalar(0, 0, 0), std::max(1, thickness - 1),
                cv::LINE_AA);
}

void drawResults(cv::Mat &vis, const std::vector<ScrfdFaceBox> &boxes, const std::vector<FaceFairfaceResult> &attrs,
                 const std::vector<FaceHeadPose> &poses, const std::vector<char> &pose_ok)
{
    const int min_side = std::min(vis.cols, vis.rows);
    const int thickness = std::max(2, min_side / 180);
    const double font = std::max(0.45, min_side / 700.0);
    const size_t n = std::min(boxes.size(), attrs.size());
    for (size_t i = 0; i < n; ++i)
    {
        if (!attrs[i].valid)
            continue;
        const cv::Rect roi(static_cast<int>(boxes[i].x1), static_cast<int>(boxes[i].y1),
                           static_cast<int>(boxes[i].x2 - boxes[i].x1), static_cast<int>(boxes[i].y2 - boxes[i].y1));
        cv::rectangle(vis, roi, cv::Scalar(0, 200, 255), thickness);
        int baseline = 0;
        const int line_h =
            cv::getTextSize("Ag", cv::FONT_HERSHEY_SIMPLEX, font, thickness, &baseline).height + baseline + 4;
        const cv::Point org(std::max(0, roi.x), std::max(line_h, roi.y));
        drawLabel(vis, attrLine(attrs[i]), org, font, thickness, cv::Scalar(0, 200, 255));
        if (i < pose_ok.size() && pose_ok[i])
            drawLabel(vis, poseLine(poses[i]), cv::Point(org.x, org.y + line_h), font, thickness, cv::Scalar(0, 255, 255));
    }
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <输入图片或文件夹> [输出目录]\n"
                  << "  检测: models/face/det_500m-opt\n"
                  << "  属性: models/face/fairface-resnet34-opt\n"
                  << "  姿态: models/face/1k3d68-opt（pitch/yaw/roll）\n"
                  << "  输出目录默认: result_face_fairface/\n";
        return 1;
    }

    const std::string output_dir = (argc >= 3) ? argv[2] : "result_face_fairface";
    const double tick_freq = cv::getTickFrequency();

    FaceDetectScrfd detector;
    if (detector.loadModel(ALG_MODELS_DIR "/face/det_500m-opt.param", ALG_MODELS_DIR "/face/det_500m-opt.bin") != 0)
    {
        std::cerr << "加载 det_500m 失败\n";
        return 1;
    }
    FaceFairface fairface;
    if (fairface.loadModel(ALG_MODELS_DIR "/face/fairface-resnet34-opt.param",
                           ALG_MODELS_DIR "/face/fairface-resnet34-opt.bin") != 0)
    {
        std::cerr << "加载 fairface-resnet34 失败\n";
        return 1;
    }
    FaceLandmark3d68 landmark;
    if (landmark.loadModel(ALG_MODELS_DIR "/face/1k3d68-opt.param", ALG_MODELS_DIR "/face/1k3d68-opt.bin") != 0)
    {
        std::cerr << "加载 1k3d68 失败\n";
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

        std::vector<ScrfdFaceBox> boxes;
        detector.detection(frame, boxes);
        std::vector<FaceFairfaceResult> attrs(boxes.size());
        std::vector<FaceHeadPose> poses(boxes.size());
        std::vector<char> pose_ok(boxes.size(), 0);
        for (size_t i = 0; i < boxes.size(); ++i)
        {
            fairface.predict(frame, boxes[i], attrs[i]);
            std::vector<FaceLandmark3d68Point> points;
            pose_ok[i] = landmark.detect(frame, boxes[i], points, &poses[i]) == 0;
        }

        cv::Mat vis = frame.clone();
        drawResults(vis, boxes, attrs, poses, pose_ok);
        const std::string out_path = output_dir + "/" + basenameNoExt(image_path) + "_fairface.jpg";
        if (!cv::imwrite(out_path, vis))
        {
            std::cerr << "保存失败: " << out_path << std::endl;
            ++failed;
        }

        const double frame_ms = (cv::getTickCount() - frame_start) * 1000.0 / tick_freq;
        const bool count_stat = stat_gate.should_count();
        if (count_stat)
            total_ms += frame_ms;

        std::cout << image_path << " -> " << boxes.size() << " 张人脸"
                  << " | total " << frame_ms << " ms" << demo_stat_tag(count_stat);
        for (size_t i = 0; i < boxes.size(); ++i)
        {
            std::cout << " | f" << i;
            if (!attrs[i].valid)
            {
                std::cout << "=无效";
                continue;
            }
            std::cout << "=" << FACE_FAIRFACE_GENDER_ZH[attrs[i].gender] << "/" << FACE_FAIRFACE_AGE[attrs[i].age] << "/"
                      << FACE_FAIRFACE_RACE_ZH[attrs[i].race];
            std::cout << std::setprecision(3) << " g=" << attrs[i].gender_prob[attrs[i].gender]
                      << " a=" << attrs[i].age_prob[attrs[i].age] << " r=" << attrs[i].race_prob[attrs[i].race];
            if (pose_ok[i])
            {
                std::cout << std::setprecision(1) << " P=" << poses[i].pitch << " Y=" << poses[i].yaw
                          << " R=" << poses[i].roll;
            }
            std::cout << std::setprecision(2);
        }
        std::cout << " | save " << out_path << std::endl;
    }

    if (stat_gate.stat_count > 0)
        std::cout << "整帧平均: " << (total_ms / stat_gate.stat_count) << " ms/张（不含首帧）" << std::endl;
    std::cout << "完成，结果目录: " << output_dir << std::endl;
    return failed > 0 ? 1 : 0;
}
