/**
 * @file yolo_fastest_main.cpp
 * @brief YOLO-Fastestv2 单图人体检测 demo（未接入 CMake）
 *
 * 功能：对单张图片做人/目标检测，画框保存
 *
 * 模型：models/yolo-fastestv2-opt.param / .bin
 *
 * 用法：
 *   ./yolo_fastest_main <输入图片> [输出图片路径]
 *
 * 输出：默认 person_detect_yolofast_output.png
 *
 * 注意：需在 CMakeLists.txt 中手动添加编译目标后方可使用
 */

#include <cstdio>
#include <iostream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "person_detect_yolofast.h"

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <输入图片路径> [输出图片路径，默认 person_detect_yolofast_output.png]\n"
                  << "模型: models/yolo-fastestv2-opt.param / .bin\n";
        return 1;
    }

    const char *out_path = (argc >= 3) ? argv[2] : "person_detect_yolofast_output.png";
    const std::string model_dir = std::string(ALG_MODELS_DIR) + "/";
    const std::string param_path = model_dir + "yolo-fastestv2-opt.param";
    const std::string bin_path = model_dir + "yolo-fastestv2-opt.bin";

    PersonDetectYolofast api;
    if (api.loadModel(param_path.c_str(), bin_path.c_str()) != 0)
    {
        return 1;
    }

    cv::Mat cvImg = cv::imread(argv[1]);
    if (cvImg.empty())
    {
        std::cerr << "无法读取图像: " << argv[1] << std::endl;
        return 1;
    }

    std::vector<TargetBox> boxes;
    api.detection(cvImg, boxes);

    for (size_t i = 0; i < boxes.size(); i++)
    {
        std::cout << boxes[i].x1 << " " << boxes[i].y1 << " " << boxes[i].x2 << " " << boxes[i].y2 << " "
                  << boxes[i].score << " " << boxes[i].cate << std::endl;

        const char *label = (boxes[i].cate >= 0 && boxes[i].cate < PERSON_DETECT_YOLOFAST_NUM_CLASSES)
                                  ? PERSON_DETECT_YOLOFAST_CLASS_NAMES[boxes[i].cate]
                                  : "?";
        char text[256];
        snprintf(text, sizeof(text), "%s %.1f%%", label, boxes[i].score * 100.f);

        int baseLine = 0;
        cv::Size label_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);

        int x = boxes[i].x1;
        int y = boxes[i].y1 - label_size.height - baseLine;
        if (y < 0)
            y = 0;
        if (x + label_size.width > cvImg.cols)
            x = cvImg.cols - label_size.width;

        cv::rectangle(cvImg, cv::Rect(cv::Point(x, y), cv::Size(label_size.width, label_size.height + baseLine)),
                      cv::Scalar(255, 255, 255), -1);

        cv::putText(cvImg, text, cv::Point(x, y + label_size.height), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 0, 0));

        cv::rectangle(cvImg, cv::Point(boxes[i].x1, boxes[i].y1), cv::Point(boxes[i].x2, boxes[i].y2),
                      cv::Scalar(255, 255, 0), 2, 2, 0);
    }

    if (!cv::imwrite(out_path, cvImg))
    {
        std::cerr << "写入失败: " << out_path << std::endl;
        return 1;
    }
    std::cout << "已保存: " << out_path << std::endl;

    return 0;
}
