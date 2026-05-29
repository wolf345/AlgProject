#include "people_counting.h"

#include <algorithm>
#include <ctime>
#include <fstream>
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

std::string basenameWithExt(const std::string &path)
{
    const size_t slash = path.find_last_of("/\\");
    return (slash == std::string::npos) ? path : path.substr(slash + 1);
}

std::string basenameNoExt(const std::string &path)
{
    std::string name = basenameWithExt(path);
    const size_t dot = name.find_last_of('.');
    if (dot != std::string::npos)
        name = name.substr(0, dot);
    return name;
}

void ensureDirectory(const std::string &dir)
{
    mkdir(dir.c_str(), 0755);
}

std::string makeRunTimestamp()
{
    std::time_t now = std::time(nullptr);
    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &now);
#else
    localtime_r(&now, &tm_buf);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
}

int clampCoord(int v, int min_v, int max_v)
{
    return std::max(min_v, std::min(v, max_v));
}

bool writeVocXmlHeader(std::ofstream &ofs, const std::string &folder_name,
                       const std::string &image_filename, const std::string &image_path,
                       int width, int height, int depth)
{
    ofs << "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n";
    ofs << "<annotation>\n";
    ofs << "  <folder>" << folder_name << "</folder>\n";
    ofs << "  <filename>" << image_filename << "</filename>\n";
    ofs << "  <path>" << image_path << "</path>\n";
    ofs << "  <source>\n";
    ofs << "    <database>Unknown</database>\n";
    ofs << "  </source>\n";
    ofs << "  <size>\n";
    ofs << "    <width>" << width << "</width>\n";
    ofs << "    <height>" << height << "</height>\n";
    ofs << "    <depth>" << depth << "</depth>\n";
    ofs << "  </size>\n";
    ofs << "  <segmented>0</segmented>\n";
    return ofs.good();
}

void writeVocObjects(std::ofstream &ofs, int width, int height,
                     const std::vector<PeopleCountingResult> &results)
{
    const int max_x = std::max(0, width - 1);
    const int max_y = std::max(0, height - 1);
    for (const auto &result : results)
    {
        const int xmin = clampCoord(result.xmin, 0, max_x);
        const int ymin = clampCoord(result.ymin, 0, max_y);
        const int xmax = clampCoord(result.xmax, 0, max_x);
        const int ymax = clampCoord(result.ymax, 0, max_y);

        ofs << "  <object>\n";
        ofs << "    <name>person</name>\n";
        ofs << "    <pose>Unspecified</pose>\n";
        ofs << "    <truncated>0</truncated>\n";
        ofs << "    <difficult>0</difficult>\n";
        ofs << "    <bndbox>\n";
        ofs << "      <xmin>" << xmin << "</xmin>\n";
        ofs << "      <ymin>" << ymin << "</ymin>\n";
        ofs << "      <xmax>" << xmax << "</xmax>\n";
        ofs << "      <ymax>" << ymax << "</ymax>\n";
        ofs << "    </bndbox>\n";
        ofs << "  </object>\n";
    }
}

/** 有目标物：写入带 person 框的 VOC 预标注 */
bool writeVocXmlWithObjects(const std::string &xml_path, const std::string &folder_name,
                            const std::string &image_filename, const std::string &image_path,
                            int width, int height, int depth,
                            const std::vector<PeopleCountingResult> &results)
{
    std::ofstream ofs(xml_path);
    if (!ofs.is_open())
        return false;

    if (!writeVocXmlHeader(ofs, folder_name, image_filename, image_path, width, height, depth))
        return false;
    writeVocObjects(ofs, width, height, results);
    ofs << "</annotation>\n";
    return ofs.good();
}

/** 无目标物：写入空 object 的 VOC，训练负样本仍需与图片一一对应的 xml */
bool writeEmptyVocXml(const std::string &xml_path, const std::string &image_filename,
                      const std::string &image_path, int width, int height, int depth)
{
    std::ofstream ofs(xml_path);
    if (!ofs.is_open())
        return false;

    if (!writeVocXmlHeader(ofs, "without_target", image_filename, image_path, width, height, depth))
        return false;
    // 无 <object> 节点，仅保留图像尺寸等元信息
    ofs << "</annotation>\n";
    return ofs.good();
}

} // namespace

/**
 * 在 build 目录运行:
 *   ./people_counting_main <图片或文件夹>              # 默认 NanoDet，结果写入 result/run_时间戳/
 *   ./people_counting_main <图片或文件夹> yolofast
 *   ./people_counting_main <图片或文件夹> nanodet out   # 指定输出根目录
 */
int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "用法: " << argv[0] << " <输入图片或文件夹> [yolofast|nanodet] [输出根目录]\n"
                  << "  nanodet  模型（默认）: ../models/nanodet-plus-260529-op.param(.bin)，单类 person\n"
                  << "  yolofast 模型: ../models/person_counting_fastest_coco.param(.bin)\n"
                  << "  每次测试在输出根目录下创建 run_时间戳/，内含:\n"
                  << "    with_target/vis/   有目标物可视化图\n"
                  << "    with_target/xml/   有目标物 VOC 预标注\n"
                  << "    without_target/img/ 无目标物原图（与 xml 同名配对）\n"
                  << "    without_target/xml/ 无目标物空 object VOC（训练负样本用）\n"
                  << "  输出根目录默认: result/\n";
        return 1;
    }

    PeopleCountingBackend backend = PeopleCountingBackend::NanoDet;
    std::string output_root = "result";
    for (int i = 2; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "yolofast")
            backend = PeopleCountingBackend::YoloFast;
        else if (arg == "nanodet")
            backend = PeopleCountingBackend::NanoDet;
        else
            output_root = arg;
    }

    const std::string model_dir = "../models/";
    std::string param_path;
    std::string bin_path;
    if (backend == PeopleCountingBackend::NanoDet)
    {
        param_path = model_dir + "nanodet-plus-260529-op.param";
        bin_path = model_dir + "nanodet-plus-260529-op.bin";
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

    std::vector<std::string> image_paths;
    collectImagePaths(argv[1], image_paths);
    if (image_paths.empty())
    {
        std::cerr << "未找到图片: " << argv[1] << std::endl;
        return 1;
    }

    if (output_root.back() == '/')
        output_root.pop_back();

    const std::string run_dir = output_root + "/run_" + makeRunTimestamp();
    const std::string dir_with_target = run_dir + "/with_target";
    const std::string dir_without_target = run_dir + "/without_target";
    const std::string dir_with_vis = dir_with_target + "/vis";
    const std::string dir_with_xml = dir_with_target + "/xml";
    const std::string dir_without_img = dir_without_target + "/img";
    const std::string dir_without_xml = dir_without_target + "/xml";
    ensureDirectory(output_root.c_str());
    ensureDirectory(run_dir.c_str());
    ensureDirectory(dir_with_target.c_str());
    ensureDirectory(dir_without_target.c_str());
    ensureDirectory(dir_with_vis.c_str());
    ensureDirectory(dir_with_xml.c_str());
    ensureDirectory(dir_without_img.c_str());
    ensureDirectory(dir_without_xml.c_str());

    const char *backend_name = (backend == PeopleCountingBackend::NanoDet) ? "NanoDet" : "YoloFast";
    int failed = 0;
    int count_with = 0;
    int count_without = 0;

    for (const auto &image_path : image_paths)
    {
        cv::Mat frame = cv::imread(image_path);
        if (frame.empty())
        {
            std::cerr << "无法读取图像: " << image_path << std::endl;
            ++failed;
            continue;
        }

        const std::vector<PeopleCountingResult> results = counting.analyze(frame);
        const bool has_target = !results.empty();
        const std::string image_filename = basenameWithExt(image_path);
        const std::string stem = basenameNoExt(image_path);
        const int depth = frame.channels();

        std::cout << image_path << " [" << backend_name << "] " << results.size() << " 人 -> "
                  << (has_target ? "with_target" : "without_target") << std::endl;

        bool ok = false;
        if (has_target)
        {
            const std::string out_vis_path = dir_with_vis + "/" + stem + "_vis.jpg";
            const std::string out_xml_path = dir_with_xml + "/" + stem + ".xml";

            cv::Mat vis = frame.clone();
            for (const auto &result : results)
            {
                cv::rectangle(vis, cv::Point(result.xmin, result.ymin),
                              cv::Point(result.xmax, result.ymax), cv::Scalar(0, 255, 0), 2);
                cv::putText(vis, std::to_string(result.score), cv::Point(result.xmin, result.ymin),
                            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);
            }
            ok = cv::imwrite(out_vis_path, vis);
            ok = ok && writeVocXmlWithObjects(out_xml_path, "with_target", image_filename, image_path,
                                              frame.cols, frame.rows, depth, results);
            if (!ok)
                std::cerr << "保存失败: " << out_vis_path << " / " << out_xml_path << std::endl;
        }
        else
        {
            // 未检出 person：保存原图 + 配对空 VOC xml，供训练负样本使用
            const std::string out_img_path = dir_without_img + "/" + image_filename;
            const std::string out_xml_path = dir_without_xml + "/" + stem + ".xml";
            ok = cv::imwrite(out_img_path, frame);
            ok = ok && writeEmptyVocXml(out_xml_path, image_filename, out_img_path, frame.cols,
                                        frame.rows, depth);
            if (!ok)
                std::cerr << "保存失败: " << out_img_path << " / " << out_xml_path << std::endl;
        }

        if (!ok)
        {
            ++failed;
            continue;
        }

        if (has_target)
            ++count_with;
        else
            ++count_without;
    }

    std::cout << "完成: " << (image_paths.size() - static_cast<size_t>(failed)) << "/"
              << image_paths.size() << std::endl;
    std::cout << "  有目标物: " << count_with << " 张 -> " << dir_with_target << "/{vis,xml}" << std::endl;
    std::cout << "  无目标物: " << count_without << " 张 -> " << dir_without_target << "/{img,xml}"
              << std::endl;
    std::cout << "  本次结果目录: " << run_dir << std::endl;
    return failed > 0 ? 1 : 0;
}
