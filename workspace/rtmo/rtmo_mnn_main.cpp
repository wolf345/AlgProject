/**
 * @file rtmo_mnn_main.cpp
 * @brief RTMO MNN backbone demo
 *
 * 用法: rtmo_mnn_main <图片或文件夹> [输出路径/目录] [score_thr] [nms_thr]
 * 单张图片未指定输出时，保存为 <image>_rtmo_mnn.jpg
 * 文件夹默认输出到 result_rtmo_mnn/run_<时间戳>/
 */
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include "person_rtmo_mnn.h"
#include "rtmo_demo_utils.h"
#include "demo_benchmark.h"

#ifndef ALG_MODELS_DIR
#define ALG_MODELS_DIR "models"
#endif
#ifndef ALG_RTMO_MNN_USE_GPU
#define ALG_RTMO_MNN_USE_GPU 0
#endif

namespace {

struct DemoArgs
{
    std::string input;
    std::string output_spec;
    float score_thr = 0.3f;
    float nms_thr = 0.65f;
};

bool parseArgs(int argc, char **argv, DemoArgs &args)
{
    if (argc < 2)
        return false;

    args.input = argv[1];
    int last = argc - 1;
    if (last >= 3 && rtmoTryParseFloat(argv[last], args.nms_thr))
    {
        last--;
        if (last >= 2 && rtmoTryParseFloat(argv[last], args.score_thr))
            last--;
    }
    if (last >= 2)
        args.output_spec = argv[2];
    return true;
}

std::string resolveRunDir(const DemoArgs &args, RtmoInputKind kind)
{
    if (kind == RtmoInputKind::ImageDir)
    {
        const std::string base =
            args.output_spec.empty() ? "result_rtmo_mnn" : rtmoNormalizePath(args.output_spec);
        rtmoEnsureDirectory(base);
        const std::string run_dir = base + "/run_" + rtmoMakeRunTimestamp();
        rtmoEnsureDirectory(run_dir);
        return run_dir;
    }

    if (!args.output_spec.empty() && rtmoIsDirectory(args.output_spec))
    {
        rtmoEnsureDirectory(args.output_spec);
        const std::string run_dir = rtmoNormalizePath(args.output_spec) + "/run_" + rtmoMakeRunTimestamp();
        rtmoEnsureDirectory(run_dir);
        return run_dir;
    }
    return "";
}

std::string resolveOutputPath(const DemoArgs &args, RtmoInputKind kind, const std::string &input_root,
                              const std::string &run_dir, const std::string &image_path)
{
    if (kind == RtmoInputKind::ImageDir)
        return rtmoMakeBatchOutputPath(run_dir, input_root, kind, image_path, "_rtmo_mnn.jpg");

    if (!args.output_spec.empty())
    {
        if (rtmoHasImageExtension(args.output_spec))
            return args.output_spec;
        if (rtmoIsDirectory(args.output_spec))
            return rtmoMakeBatchOutputPath(run_dir, input_root, RtmoInputKind::ImageDir, image_path,
                                           "_rtmo_mnn.jpg");
    }
    return rtmoDefaultSingleOutput(image_path, "_rtmo_mnn.jpg");
}

} // namespace

int main(int argc, char **argv)
{
    DemoArgs args;
    if (!parseArgs(argc, argv, args))
    {
        std::cerr << "用法: " << argv[0]
                  << " <图片或文件夹> [输出路径/目录] [score_thr=0.3] [nms_thr=0.65]\n";
        return 1;
    }

    std::vector<std::string> image_paths;
    RtmoInputKind input_kind = RtmoInputKind::NotFound;
    if (!rtmoCollectImagePaths(args.input, image_paths, input_kind))
    {
        if (input_kind == RtmoInputKind::NotFound)
            std::cerr << "路径不存在: " << args.input << "\n";
        else
            std::cerr << "文件夹内未找到图片: " << args.input << "\n";
        return 1;
    }

    const std::string input_root = rtmoNormalizePath(args.input);
    const std::string run_dir = resolveRunDir(args, input_kind);
    if (input_kind == RtmoInputKind::ImageDir)
        std::cout << "输入: 文件夹，共 " << image_paths.size() << " 张\n";
    else
        std::cout << "输入: 单张图片\n";
    if (!run_dir.empty())
        std::cout << "输出目录: " << run_dir << "\n";

    std::string mnn = std::string(ALG_MODELS_DIR) + "/rtmo/deploy/rtmo-t-backbone.mnn";
    std::string weights = std::string(ALG_MODELS_DIR) + "/rtmo/deploy/rtmo_dcc_weights.bin";

    const double tick_freq = cv::getTickFrequency();
    const std::vector<int> jpeg_params = {cv::IMWRITE_JPEG_QUALITY, 95};

    PersonRtmoMnn detector;
    const int64_t load_start = cv::getTickCount();
    const bool use_gpu = ALG_RTMO_MNN_USE_GPU != 0;
    int ret = detector.load(mnn.c_str(), weights.c_str(), use_gpu);
    const double load_ms = (cv::getTickCount() - load_start) * 1000.0 / tick_freq;
    if (ret != 0)
    {
        std::cerr << "模型加载失败: " << ret << "\n";
        std::cerr << "请先运行 scripts/rtmo/convert_rtmo_backbone_mnn.sh\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "score_thr=" << args.score_thr << " nms_thr=" << args.nms_thr
              << " gpu=" << (use_gpu ? "on(OpenCL)" : "off(CPU)") << "\n";
    std::cout << "模型加载耗时: " << load_ms << " ms\n";

    for (const auto &image_path : image_paths)
    {
        cv::Mat warm = cv::imread(image_path);
        if (!warm.empty())
        {
            std::vector<RtmoObject> warm_objects;
            RtmoMnnDetectTiming warm_timing;
            const int64_t warm_start = cv::getTickCount();
            detector.detect(warm, warm_objects, args.score_thr, args.nms_thr, 7, &warm_timing);
            std::cout << "模型预热: " << demo_tick_ms(warm_start) << " ms（不计入统计）\n";
            break;
        }
    }

    int processed = 0;
    int failed = 0;
    double total_detect_ms = 0.0;
    double total_backbone_ms = 0.0;
    double total_dcc_ms = 0.0;
    double total_vis_ms = 0.0;
    DemoStatGate stat_gate;

    for (const auto &image_path : image_paths)
    {
        cv::Mat bgr = cv::imread(image_path);
        if (bgr.empty())
        {
            std::cerr << "无法读取: " << image_path << "\n";
            failed++;
            continue;
        }
        cv::Mat vis = bgr.clone();

        std::vector<RtmoObject> objects;
        RtmoMnnDetectTiming timing;
        const int64_t detect_start = cv::getTickCount();
        ret = detector.detect(bgr, objects, args.score_thr, args.nms_thr, 7, &timing);
        const double detect_ms = (cv::getTickCount() - detect_start) * 1000.0 / tick_freq;
        if (ret != 0)
        {
            std::cerr << "推理失败: " << image_path << " ret=" << ret << "\n";
            failed++;
            continue;
        }
        ++processed;
        const bool count_stat = stat_gate.should_count();
        if (count_stat)
        {
            total_detect_ms += detect_ms;
            total_backbone_ms += timing.backbone_ms;
            total_dcc_ms += timing.dcc_ms;
        }

        const int64_t vis_start = cv::getTickCount();
        detector.draw(vis, objects);
        const std::string out_path =
            resolveOutputPath(args, input_kind, input_root, run_dir, image_path);
        rtmoEnsureParentDirs(out_path);
        if (!cv::imwrite(out_path, vis, jpeg_params))
        {
            std::cerr << "保存失败: " << out_path << "\n";
            failed++;
            continue;
        }
        const double vis_ms = (cv::getTickCount() - vis_start) * 1000.0 / tick_freq;
        if (count_stat)
            total_vis_ms += vis_ms;

        std::cout << "[" << processed << "/" << image_paths.size() << "] " << image_path
                  << " -> " << out_path << "，" << objects.size() << " 人，检测 " << detect_ms
                  << " ms (backbone " << timing.backbone_ms << ", dcc " << timing.dcc_ms
                  << ")" << demo_stat_tag(count_stat) << "\n";
    }

    if (processed == 0)
    {
        std::cerr << "未成功处理任何图片\n";
        return 1;
    }

    std::cout << "完成: 成功 " << processed << " 张";
    if (failed > 0)
        std::cout << "，失败 " << failed << " 张";
    std::cout << "\n";
    const double stat_n = stat_gate.stat_count > 0 ? static_cast<double>(stat_gate.stat_count) : 1.0;
    const bool has_stat = stat_gate.stat_count > 0;
    std::cout << "检测平均耗时: " << (has_stat ? total_detect_ms / stat_n : 0.0)
              << " ms/张（不含首帧）\n";
    std::cout << "  backbone 平均: " << (has_stat ? total_backbone_ms / stat_n : 0.0)
              << " ms/张（不含首帧）\n";
    std::cout << "  dcc 平均: " << (has_stat ? total_dcc_ms / stat_n : 0.0)
              << " ms/张（不含首帧）\n";
    std::cout << "绘制保存平均耗时: " << (has_stat ? total_vis_ms / stat_n : 0.0)
              << " ms/张（不含首帧）\n";
    std::cout << "总耗时(含加载): " << (load_ms + total_detect_ms + total_vis_ms) << " ms\n";
    return failed > 0 ? 1 : 0;
}
