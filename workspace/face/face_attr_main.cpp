/**
 * @file face_attr_main.cpp
 * @brief 人脸检测 + 表情 + 眼镜/口罩
 *
 * 模型：det_500m-opt + emotion8-opt + face_attrib-opt
 *
 * 用法：
 *   ./face_attr_main <图片或文件夹> [输出目录]
 */

#include "face_attrib.h"
#include "face_detect_scrfd.h"
#include "face_emotion.h"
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

const char *emotionTextEn(int label)
{
    static const char *kNames[FACE_EMOTION_NUM_CLASS] = {
        "angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise",
    };
    if (label < 0 || label >= FACE_EMOTION_NUM_CLASS)
        return "unknown";
    return kNames[label];
}

const char *glassesTextEn(const FaceAttribResult &attr)
{
    if (!attr.valid)
        return "glass?";
    if (attr.hasSunglasses() && attr.sunglasses >= attr.eyeglasses)
        return "sunglasses";
    if (attr.hasEyeglasses())
        return "glasses";
    return "no-glasses";
}

void drawResults(cv::Mat &vis, const std::vector<ScrfdFaceBox> &boxes,
                 const std::vector<FaceEmotionResult> &emotions, const std::vector<FaceAttribResult> &attrs)
{
    const int min_side = std::min(vis.cols, vis.rows);
    const int line_thickness = std::max(2, min_side / 120);
    const double font_scale = std::max(0.45, min_side / 550.0);
    const size_t n = boxes.size();
    for (size_t i = 0; i < n; ++i)
    {
        const auto &box = boxes[i];
        const cv::Point p1(static_cast<int>(box.x1), static_cast<int>(box.y1));
        const cv::Point p2(static_cast<int>(box.x2), static_cast<int>(box.y2));
        cv::rectangle(vis, p1, p2, cv::Scalar(0, 220, 0), line_thickness);

        std::ostringstream ss;
        if (i < emotions.size() && emotions[i].valid)
            ss << emotionTextEn(emotions[i].label) << " " << std::fixed << std::setprecision(2) << emotions[i].score;
        if (i < attrs.size() && attrs[i].valid)
            ss << " " << glassesTextEn(attrs[i]) << (attrs[i].hasMask() ? " mask" : " no-mask");
        const std::string label = ss.str();
        if (label.empty())
            continue;

        int baseline = 0;
        const cv::Size text_size =
            cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, font_scale, line_thickness, &baseline);
        int text_x = p1.x;
        if (text_x + text_size.width > vis.cols)
            text_x = std::max(0, vis.cols - text_size.width);
        const cv::Point org(text_x, std::max(text_size.height + 2, p1.y));
        cv::rectangle(vis, cv::Point(org.x, org.y - text_size.height - baseline),
                      cv::Point(std::min(vis.cols - 1, org.x + text_size.width), org.y + baseline),
                      cv::Scalar(0, 220, 0), cv::FILLED);
        cv::putText(vis, label, org, cv::FONT_HERSHEY_SIMPLEX, font_scale, cv::Scalar(0, 0, 0), line_thickness,
                    cv::LINE_AA);
    }
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <输入图片或文件夹> [输出目录]\n"
                  << "  检测: models/face/det_500m-opt\n"
                  << "  表情: models/face/emotion8-opt（8 类）\n"
                  << "  眼镜/口罩: models/face/face_attrib-opt（阈值 0.5）\n"
                  << "  输出目录默认: result_face_attr/\n";
        return 1;
    }

    const std::string output_dir = (argc >= 3) ? argv[2] : "result_face_attr";
    const double tick_freq = cv::getTickFrequency();

    FaceDetectScrfd detector;
    if (detector.loadModel(ALG_MODELS_DIR "/face/det_500m-opt.param", ALG_MODELS_DIR "/face/det_500m-opt.bin") != 0)
    {
        std::cerr << "加载 det_500m 失败\n";
        return 1;
    }
    FaceEmotion emotion;
    if (emotion.loadModel(ALG_MODELS_DIR "/face/emotion8-opt.param", ALG_MODELS_DIR "/face/emotion8-opt.bin") != 0)
    {
        std::cerr << "加载 emotion8 失败\n";
        return 1;
    }
    FaceAttrib attrib;
    if (attrib.loadModel(ALG_MODELS_DIR "/face/face_attrib-opt.param",
                         ALG_MODELS_DIR "/face/face_attrib-opt.bin") != 0)
    {
        std::cerr << "加载 face_attrib 失败\n";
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
        std::vector<FaceEmotionResult> emotions(boxes.size());
        std::vector<FaceAttribResult> attrs(boxes.size());
        for (size_t i = 0; i < boxes.size(); ++i)
        {
            emotion.predict(frame, boxes[i], emotions[i]);
            attrib.predict(frame, boxes[i], attrs[i]);
        }

        cv::Mat vis = frame.clone();
        drawResults(vis, boxes, emotions, attrs);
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

        std::cout << image_path << " -> " << boxes.size() << " 张人脸"
                  << " | total " << frame_ms << " ms" << demo_stat_tag(count_stat);
        for (size_t i = 0; i < boxes.size(); ++i)
        {
            std::cout << " | face" << i << "=";
            if (emotions[i].valid)
                std::cout << FaceEmotion::labelName(emotions[i].label) << " " << std::setprecision(3)
                          << emotions[i].score;
            if (attrs[i].valid)
            {
                std::cout << " glass=" << std::setprecision(3) << attrs[i].eyeglasses
                          << " sun=" << attrs[i].sunglasses << " mask=" << attrs[i].mask
                          << " eye=" << attrs[i].left_eye_open << "/" << attrs[i].right_eye_open;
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
