#include "people_counting.h"

#include <iostream>
#include <string>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

/**
 * 在 build 目录运行:
 *   ./people_counting_main <图片路径>              # 默认 NanoDet
 *   ./people_counting_main <图片路径> yolofast      # 使用 YoloFast
 */
int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <输入图片路径> [yolofast|nanodet]\n"
                  << "  nanodet  模型（默认）: ../models/nanodet-plus-m_416.param(.bin)\n"
                  << "  yolofast 模型: ../models/person_counting_fastest_coco.param(.bin)\n";
        return 1;
    }

    PeopleCountingBackend backend = PeopleCountingBackend::NanoDet;
    if (argc >= 3 && std::string(argv[2]) == "yolofast")
        backend = PeopleCountingBackend::YoloFast;

    const std::string model_dir = "../models/";
    std::string param_path;
    std::string bin_path;
    if (backend == PeopleCountingBackend::NanoDet)
    {
        param_path = model_dir + "nanodet-plus-m_416.param";
        bin_path = model_dir + "nanodet-plus-m_416.bin";
    }
    else
    {
        param_path = model_dir + "person_counting_fastest_coco.param";
        bin_path = model_dir + "person_counting_fastest_coco.bin";
    }

    PeopleCounting counting;
    if (!counting.init(param_path.c_str(), bin_path.c_str(), backend))
    {
        std::cerr << "PeopleCounting::init 失败，请检查模型路径与 .bin 是否存在\n";
        return 1;
    }

    cv::Mat frame = cv::imread(argv[1]);
    if (frame.empty())
    {
        std::cerr << "无法读取图像: " << argv[1] << std::endl;
        return 1;
    }

    std::vector<PeopleCountingResult> results = counting.analyze(frame);
    const char *backend_name = (backend == PeopleCountingBackend::NanoDet) ? "NanoDet" : "YoloFast";
    std::cout << "PeopleCounting [" << backend_name << "] 单帧结果: " << results.size() << " 人\n";
    for (const auto &result : results)
    {
        cv::rectangle(frame, cv::Point(result.xmin, result.ymin), cv::Point(result.xmax, result.ymax),
                      cv::Scalar(0, 255, 0), 2);
        cv::putText(frame, std::to_string(result.score), cv::Point(result.xmin, result.ymin),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);
    }
    cv::imwrite("result.jpg", frame);

    return 0;
}
