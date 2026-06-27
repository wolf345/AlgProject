/**
 * @file face_landmark_3d68_main.cpp
 * @brief 人脸检测 + 68 点 3D 关键点 / 姿态 PC 端测试
 *
 * 功能：检测人脸，预测 68 点 3D 关键点及 pitch/yaw/roll，保存可视化图
 *
 * 模型：det_500m-opt + 1k3d68-opt
 *
 * 编译：make -j face_landmark_3d68_main
 *
 * 用法：
 *   ./face_landmark_3d68_main <图片或文件夹> [输出目录]
 *
 * 输出：<输出目录>/run_<时间戳>/ 下保存 jpg，默认 result_face_3d68/
 *
 * 快捷脚本：scripts/face/test_face_landmark_3d68.sh
 */

#include "face_detect_scrfd.h"
#include "face_landmark_3d68.h"
#include "demo_benchmark.h"

#include <algorithm>
#include <ctime>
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

std::string makeRunTimestamp()
{
    std::time_t now = std::time(nullptr);
    std::tm tm_buf{};
    localtime_r(&now, &tm_buf);
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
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

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <输入图片或文件夹> [输出目录]\n"
                  << "  检测模型: models/face/det_500m-opt.param(.bin)\n"
                  << "  3D关键点: models/face/1k3d68-opt.param(.bin)\n"
                  << "  输出目录默认: result_face_3d68/\n";
        return 1;
    }

    const std::string output_dir = (argc >= 3) ? argv[2] : "result_face_3d68";
    const double tick_freq = cv::getTickFrequency();

    const int64_t det_load_start = cv::getTickCount();
    FaceDetectScrfd detector;
    if (detector.loadModel(ALG_MODELS_DIR "/face/det_500m-opt.param", ALG_MODELS_DIR "/face/det_500m-opt.bin") != 0)
    {
        std::cerr << "加载 det_500m 失败\n";
        return 1;
    }
    const double det_load_ms = (cv::getTickCount() - det_load_start) * 1000.0 / tick_freq;

    const int64_t lmk_load_start = cv::getTickCount();
    FaceLandmark3d68 landmark;
    if (landmark.loadModel(ALG_MODELS_DIR "/face/1k3d68-opt.param", ALG_MODELS_DIR "/face/1k3d68-opt.bin") != 0)
    {
        std::cerr << "加载 1k3d68 失败\n";
        return 1;
    }
    const double lmk_load_ms = (cv::getTickCount() - lmk_load_start) * 1000.0 / tick_freq;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "det_500m 加载耗时: " << det_load_ms << " ms" << std::endl;
    std::cout << "1k3d68 加载耗时: " << lmk_load_ms << " ms" << std::endl;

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
    const std::string run_dir = output_dir + "/run_" + makeRunTimestamp();
    mkdir(run_dir.c_str(), 0755);
    std::cout << "本次结果目录: " << run_dir << std::endl;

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
            std::vector<FaceLandmark3d68Point> warm_pts;
            landmark.detect(warm, warm_boxes[0], warm_pts);
        }
        std::cout << "模型预热: " << demo_tick_ms(warm_start) << " ms（不计入统计）" << std::endl;
        break;
    }

    int failed = 0;
    int processed = 0;
    double total_detect_ms = 0.0;
    double total_landmark_ms = 0.0;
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

        const int64_t lmk_start = cv::getTickCount();
        cv::Mat vis = frame.clone();
        int landmark_faces = 0;
        for (const auto &box : boxes)
        {
            cv::rectangle(vis, cv::Point(static_cast<int>(box.x1), static_cast<int>(box.y1)),
                          cv::Point(static_cast<int>(box.x2), static_cast<int>(box.y2)),
                          cv::Scalar(0, 255, 0), 1);

            std::vector<FaceLandmark3d68Point> points;
            FaceHeadPose pose{};
            if (landmark.detect(frame, box, points, &pose) != 0)
                continue;
            ++landmark_faces;

            for (const auto &pt : points)
            {
                cv::circle(vis, cv::Point(static_cast<int>(pt.x), static_cast<int>(pt.y)), 1,
                           cv::Scalar(255, 0, 0), -1);
            }

            std::ostringstream pose_ss;
            pose_ss << std::fixed << std::setprecision(1) << "P" << pose.pitch << " Y" << pose.yaw
                    << " R" << pose.roll;
            cv::putText(vis, pose_ss.str(),
                        cv::Point(static_cast<int>(box.x1), std::max(12, static_cast<int>(box.y1) - 4)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(0, 255, 255), 1);
        }
        const double landmark_ms = (cv::getTickCount() - lmk_start) * 1000.0 / tick_freq;

        const int64_t vis_start = cv::getTickCount();
        const std::string out_path = run_dir + "/" + basenameNoExt(image_path) + "_3d68.jpg";
        const bool saved = cv::imwrite(out_path, vis);
        const double vis_ms = (cv::getTickCount() - vis_start) * 1000.0 / tick_freq;
        const double frame_ms = (cv::getTickCount() - frame_start) * 1000.0 / tick_freq;

        ++processed;
        const bool count_stat = stat_gate.should_count();
        if (count_stat)
        {
            total_detect_ms += detect_ms;
            total_landmark_ms += landmark_ms;
            total_frame_ms += frame_ms;
        }

        std::cout << image_path << " -> " << boxes.size() << " 张人脸, 3d68 " << landmark_faces
                  << " 张"
                  << " | read " << read_ms << " ms"
                  << ", detect " << detect_ms << " ms"
                  << ", landmark " << landmark_ms << " ms"
                  << ", vis+save " << vis_ms << " ms"
                  << ", total " << frame_ms << " ms" << demo_stat_tag(count_stat)
                  << " | save " << out_path << std::endl;

        if (!saved)
        {
            std::cerr << "保存失败: " << out_path << std::endl;
            ++failed;
        }
    }

    if (stat_gate.stat_count > 0)
    {
        std::cout << "检测平均耗时: " << (total_detect_ms / stat_gate.stat_count) << " ms/张"
                  << "，3d68平均: " << (total_landmark_ms / stat_gate.stat_count) << " ms/张"
                  << "，整帧平均: " << (total_frame_ms / stat_gate.stat_count)
                  << " ms/张（不含首帧）" << std::endl;
    }
    std::cout << "完成，结果目录: " << run_dir << std::endl;
    return failed > 0 ? 1 : 0;
}
