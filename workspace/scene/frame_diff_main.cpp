/**
 * @file frame_diff_main.cpp
 * @brief 经典帧差法 PC 端测试 / 可视化
 *
 * 功能：
 *   - 文件夹：按文件名排序，相邻帧 1v1 帧差
 *   - 视频：逐帧与上一帧比较
 *   - 双图：显式指定两帧比较
 *   - 输出 Prev/Curr/Diff/Mask 四宫格拼接图
 *
 * 编译：make -j frame_diff_main
 *
 * 用法：
 *   ./frame_diff_main <图片文件夹> [像素阈值] [输出目录]
 *   ./frame_diff_main <视频路径> [像素阈值] [输出目录]
 *   ./frame_diff_main <图片1> <图片2> [像素阈值] [输出目录]
 *
 * 输出：frame_diff_result/run_<时间戳>/
 *   motion/     — 有运动
 *   no_motion/  — 无运动
 *
 * 快捷脚本：scripts/scene/test_frame_diff.sh
 */

#include "frame_diff.h"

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
#include <opencv2/videoio.hpp>

namespace {

bool isDirectory(const std::string &path)
{
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

/** 递归创建目录（mkdir -p），已存在则成功 */
bool ensureDirectory(const std::string &dir)
{
    if (dir.empty() || dir == "." || dir == "/")
        return true;
    if (isDirectory(dir))
        return true;

    std::string parent = dir;
    while (!parent.empty() && (parent.back() == '/' || parent.back() == '\\'))
        parent.pop_back();
    const size_t slash = parent.find_last_of("/\\");
    if (slash != std::string::npos)
    {
        if (!ensureDirectory(parent.substr(0, slash)))
            return false;
    }

    if (mkdir(dir.c_str(), 0755) != 0 && !isDirectory(dir))
        return false;
    return true;
}

void collectImagePathsImpl(const std::string &dir, std::vector<std::string> &paths)
{
    std::string prefix = dir;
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

    std::vector<cv::String> subdirs;
    cv::glob(prefix + "*", subdirs, false);
    for (const auto &entry : subdirs)
    {
        const std::string sub = entry;
        if (isDirectory(sub))
            collectImagePathsImpl(sub, paths);
    }
}

void collectImagePaths(const std::string &input, std::vector<std::string> &paths)
{
    paths.clear();
    if (!isDirectory(input))
    {
        paths.push_back(input);
        return;
    }

    collectImagePathsImpl(input, paths);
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

cv::Mat toBgr(const cv::Mat &img)
{
    if (img.empty())
        return cv::Mat();
    if (img.channels() == 1)
    {
        cv::Mat bgr;
        cv::cvtColor(img, bgr, cv::COLOR_GRAY2BGR);
        return bgr;
    }
    return img.clone();
}

cv::Mat resizeToHeight(const cv::Mat &img, int height)
{
    if (img.empty() || height <= 0)
        return img;
    const int width = std::max(1, img.cols * height / img.rows);
    cv::Mat out;
    cv::resize(img, out, cv::Size(width, height));
    return out;
}

void drawCornerLabel(cv::Mat &img, const std::string &text)
{
    cv::putText(img, text, cv::Point(8, 24), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 255, 255), 2);
}

void padToWidth(cv::Mat &img, int width)
{
    if (img.empty() || img.cols >= width)
        return;
    cv::Mat padded(img.rows, width, CV_8UC3, cv::Scalar(0, 0, 0));
    img.copyTo(padded(cv::Rect(0, 0, img.cols, img.rows)));
    img = padded;
}

void drawMultilineText(cv::Mat &img, const std::string &text, cv::Point origin, double scale,
                       const cv::Scalar &color)
{
    int y = origin.y;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line))
    {
        cv::putText(img, line, cv::Point(origin.x, y), cv::FONT_HERSHEY_SIMPLEX, scale, color, 1,
                    cv::LINE_AA);
        y += static_cast<int>(22 * scale);
    }
}

std::string basenameWithExt(const std::string &path)
{
    const size_t slash = path.find_last_of("/\\");
    return (slash == std::string::npos) ? path : path.substr(slash + 1);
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

struct MotionOutputDirs
{
    std::string root;
    std::string motion;    // 有运动
    std::string no_motion; // 无运动
};

MotionOutputDirs prepareMotionOutputDirs(const std::string &output_root)
{
    std::string root = output_root;
    if (!root.empty() && root.back() == '/')
        root.pop_back();

    MotionOutputDirs dirs;
    dirs.root = root + "/run_" + makeRunTimestamp();
    dirs.motion = dirs.root + "/motion";
    dirs.no_motion = dirs.root + "/no_motion";
    if (!ensureDirectory(dirs.root) || !ensureDirectory(dirs.motion) || !ensureDirectory(dirs.no_motion))
    {
        std::cerr << "创建输出目录失败: " << dirs.root << std::endl;
        dirs.root.clear();
        dirs.motion.clear();
        dirs.no_motion.clear();
    }
    return dirs;
}

std::string motionCategoryDir(const MotionOutputDirs &dirs, bool has_motion)
{
    return has_motion ? dirs.motion : dirs.no_motion;
}

std::string formatChangeVerdict(const FrameDiffResult &result, const FrameDiff &fd)
{
    const bool ratio_hit = result.motion_ratio >= fd.getMotionRatioThreshold();
    const bool box_hit = !result.motion_boxes.empty();

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "VERDICT: " << (result.has_motion ? "MOTION" : "NO MOTION") << "\n"
        << "[1] motion_ratio>=" << fd.getMotionRatioThreshold() << " : "
        << (ratio_hit ? "YES" : "NO") << " (curr=" << result.motion_ratio << ")\n"
        << "[2] valid_boxes>0 (min_area=" << fd.getMinArea() << ") : "
        << (box_hit ? "YES" : "NO") << " (curr=" << result.motion_boxes.size() << ")\n"
        << "threshold=" << fd.getThreshold() << " motion_pixels=" << result.motion_pixel_count
        << " blur=" << fd.getBlurSize() << " morph=" << (fd.getUseMorphology() ? "on" : "off");
    return oss.str();
}

void drawVerdictBanner(cv::Mat &banner, const FrameDiffResult &result)
{
    const cv::Scalar bg = result.has_motion ? cv::Scalar(30, 30, 120) : cv::Scalar(30, 90, 30);
    const cv::Scalar fg = result.has_motion ? cv::Scalar(80, 80, 255) : cv::Scalar(80, 255, 80);
    banner.setTo(bg);

    const std::string title = result.has_motion ? "MOTION DETECTED" : "NO MOTION";
    cv::putText(banner, title, cv::Point(12, 34), cv::FONT_HERSHEY_SIMPLEX, 0.9, fg, 2, cv::LINE_AA);
}

void drawGridBorder(cv::Mat &grid, const FrameDiffResult &result, int thickness = 4)
{
    const cv::Scalar color = result.has_motion ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 200, 0);
    cv::rectangle(grid, cv::Point(0, 0), cv::Point(grid.cols - 1, grid.rows - 1), color, thickness);
}

cv::Mat drawResult(const cv::Mat &frame, const FrameDiffResult &result)
{
    cv::Mat vis = frame.clone();
    if (vis.channels() == 1)
        cv::cvtColor(vis, vis, cv::COLOR_GRAY2BGR);

    for (const auto &box : result.motion_boxes)
        cv::rectangle(vis, box, cv::Scalar(0, 255, 0), 2);

    const cv::Scalar tag_color = result.has_motion ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 200, 0);
    const std::string tag = result.has_motion ? "CHANGED" : "NO CHANGE";
    cv::putText(vis, tag, cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX, 0.7, tag_color, 2);
    return vis;
}

/** 将 prev/curr/diff/mask 拼成一张对比图，并在顶部绘制参数 */
cv::Mat makeCompareComposite(const cv::Mat &prev, const cv::Mat &curr, const FrameDiffResult &result,
                             const FrameDiff &fd, const std::string &prev_path,
                             const std::string &curr_path)
{
    const int cell_h = 240;

    cv::Mat prev_panel = resizeToHeight(toBgr(prev), cell_h);
    cv::Mat curr_panel = resizeToHeight(drawResult(curr, result), cell_h);

    cv::Mat diff_gray = resizeToHeight(result.diff, cell_h);
    cv::Mat diff_panel;
    cv::applyColorMap(diff_gray, diff_panel, cv::COLORMAP_JET);

    cv::Mat mask_panel = resizeToHeight(toBgr(result.mask), cell_h);

    drawCornerLabel(prev_panel, "Prev");
    drawCornerLabel(curr_panel, "Curr + Boxes");
    drawCornerLabel(diff_panel, "Diff (abs)");
    drawCornerLabel(mask_panel, "Mask (threshold)");

    const int max_w = std::max({prev_panel.cols, curr_panel.cols, diff_panel.cols, mask_panel.cols});
    padToWidth(prev_panel, max_w);
    padToWidth(curr_panel, max_w);
    padToWidth(diff_panel, max_w);
    padToWidth(mask_panel, max_w);

    cv::Mat top_row, bottom_row, grid;
    cv::hconcat(prev_panel, curr_panel, top_row);
    cv::hconcat(diff_panel, mask_panel, bottom_row);
    cv::vconcat(top_row, bottom_row, grid);
    drawGridBorder(grid, result);

    std::ostringstream oss;
    oss << formatChangeVerdict(result, fd) << "\n"
        << "prev: " << basenameWithExt(prev_path) << "\n"
        << "curr: " << basenameWithExt(curr_path);

    const int verdict_h = 44;
    const int panel_h = 108;
    cv::Mat verdict_banner(verdict_h, grid.cols, CV_8UC3);
    drawVerdictBanner(verdict_banner, result);

    cv::Mat info_panel(panel_h, grid.cols, CV_8UC3, cv::Scalar(32, 32, 32));
    drawMultilineText(info_panel, oss.str(), cv::Point(10, 20), 0.45, cv::Scalar(220, 220, 220));

    cv::Mat body;
    cv::vconcat(verdict_banner, grid, body);

    cv::Mat composite;
    cv::vconcat(body, info_panel, composite);
    return composite;
}

bool saveCompareComposite(const std::string &out_path, const cv::Mat &prev, const cv::Mat &curr,
                          const FrameDiffResult &result, const FrameDiff &fd,
                          const std::string &prev_path, const std::string &curr_path)
{
    const cv::Mat composite = makeCompareComposite(prev, curr, result, fd, prev_path, curr_path);
    return !composite.empty() && cv::imwrite(out_path, composite);
}

void printUsage(const char *prog)
{
    std::cerr << "用法:\n"
              << "  " << prog << " <图片文件夹> [阈值] [输出目录]\n"
              << "  " << prog << " <视频路径> [阈值] [输出目录]\n"
              << "  " << prog << " <图片1> <图片2> [阈值] [输出目录]   # 显式两帧比较\n"
              << "\n"
              << "  阈值: 像素差分阈值 [0,255]，默认 25\n"
              << "  输出目录默认: frame_diff_result/run_时间戳/\n"
              << "    motion/     有运动\n"
              << "    no_motion/  无运动\n"
              << "  宫格图文字均为英文（OpenCV 不支持中文渲染）\n";
}

bool parseOptionalInt(const std::string &s, int &value)
{
    try
    {
        size_t pos = 0;
        const int v = std::stoi(s, &pos);
        if (pos != s.size())
            return false;
        value = v;
        return true;
    }
    catch (...)
    {
        return false;
    }
}

void configureFrameDiff(FrameDiff &fd, int threshold)
{
    fd.setThreshold(threshold);
    fd.setMotionRatioThreshold(0.001f);
    fd.setMinArea(100);
    fd.setBlurSize(5);
    fd.setUseMorphology(true);
}

int runOnImageList(FrameDiff &fd, const std::vector<std::string> &paths,
                   const MotionOutputDirs &dirs)
{
    int motion_frames = 0;
    int no_motion_frames = 0;
    cv::Mat prev_frame;
    std::string prev_path;

    for (size_t i = 0; i < paths.size(); ++i)
    {
        cv::Mat frame = cv::imread(paths[i]);
        if (frame.empty())
        {
            std::cerr << "无法读取: " << paths[i] << std::endl;
            continue;
        }

        if (i == 0)
        {
            prev_frame = frame;
            prev_path = paths[i];
            std::cout << paths[i] << " [首帧] 仅缓存参考帧\n";
            continue;
        }

        const FrameDiffResult result = fd.compare(frame, prev_frame);
        const std::string stem =
            basenameNoExt(prev_path) + "_vs_" + basenameNoExt(paths[i]) + "_" + std::to_string(i);
        const std::string out_path = motionCategoryDir(dirs, result.has_motion) + "/" + stem + ".jpg";

        std::cout << prev_path << " vs " << paths[i] << " -> "
                  << (result.has_motion ? "motion" : "no_motion")
                  << " ratio=" << result.motion_ratio << " boxes=" << result.motion_boxes.size()
                  << std::endl;

        if (!saveCompareComposite(out_path, prev_frame, frame, result, fd, prev_path, paths[i]))
        {
            std::cerr << "保存失败: " << out_path << std::endl;
        }
        else if (result.has_motion)
            ++motion_frames;
        else
            ++no_motion_frames;

        prev_frame = frame;
        prev_path = paths[i];
    }

    const size_t pairs = paths.size() > 0 ? paths.size() - 1 : 0;
    std::cout << "图片序列完成: motion=" << motion_frames << " no_motion=" << no_motion_frames
              << " / " << pairs << std::endl;
    std::cout << "  motion/    -> " << dirs.motion << std::endl;
    std::cout << "  no_motion/ -> " << dirs.no_motion << std::endl;
    return 0;
}

int runOnVideo(FrameDiff &fd, const std::string &video_path, const MotionOutputDirs &dirs)
{
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened())
    {
        std::cerr << "无法打开视频: " << video_path << std::endl;
        return 1;
    }

    int frame_idx = 0;
    int motion_frames = 0;
    int no_motion_frames = 0;
    cv::Mat prev_frame;

    cv::Mat frame;
    while (cap.read(frame))
    {
        if (frame_idx == 0)
        {
            prev_frame = frame;
            ++frame_idx;
            continue;
        }

        const FrameDiffResult result = fd.compare(frame, prev_frame);
        if (result.has_motion)
            ++motion_frames;
        else
            ++no_motion_frames;

        if (frame_idx <= 10 || result.has_motion)
        {
            const std::string stem = "frame_" + std::to_string(frame_idx - 1) + "_vs_" +
                                     std::to_string(frame_idx);
            const std::string out_path =
                motionCategoryDir(dirs, result.has_motion) + "/" + stem + ".jpg";
            const std::string prev_label = basenameWithExt(video_path) + "#" +
                                           std::to_string(frame_idx - 1);
            const std::string curr_label = basenameWithExt(video_path) + "#" +
                                           std::to_string(frame_idx);

            saveCompareComposite(out_path, prev_frame, frame, result, fd, prev_label, curr_label);
            std::cout << "frame " << frame_idx - 1 << " vs " << frame_idx << " -> "
                      << (result.has_motion ? "motion" : "no_motion")
                      << " ratio=" << result.motion_ratio << std::endl;
        }

        prev_frame = frame;
        ++frame_idx;
    }

    std::cout << "视频完成，总帧数: " << frame_idx << " motion=" << motion_frames
              << " no_motion=" << no_motion_frames << std::endl;
    std::cout << "  motion/    -> " << dirs.motion << std::endl;
    std::cout << "  no_motion/ -> " << dirs.no_motion << std::endl;
    return 0;
}

int runOnTwoImages(FrameDiff &fd, const std::string &img1, const std::string &img2,
                   const MotionOutputDirs &dirs)
{
    cv::Mat frame1 = cv::imread(img1);
    cv::Mat frame2 = cv::imread(img2);
    if (frame1.empty() || frame2.empty())
    {
        std::cerr << "无法读取输入图片\n";
        return 1;
    }

    const FrameDiffResult result = fd.compare(frame2, frame1);
    const std::string stem =
        basenameNoExt(img1) + "_vs_" + basenameNoExt(img2);
    const std::string out_path = motionCategoryDir(dirs, result.has_motion) + "/" + stem + ".jpg";

    std::cout << "两帧比较 -> " << (result.has_motion ? "motion" : "no_motion")
              << " ratio=" << result.motion_ratio << " boxes=" << result.motion_boxes.size()
              << std::endl;

    if (!saveCompareComposite(out_path, frame1, frame2, result, fd, img1, img2))
    {
        std::cerr << "保存失败: " << out_path << std::endl;
        return 1;
    }
    std::cout << "对比图已保存: " << out_path << std::endl;
    return 0;
}

} // namespace

/**
 * 在 build 目录运行:
 *   ./frame_diff_main ../demo_dataset
 *   ./frame_diff_main ../demo_dataset 30
 *   ./frame_diff_main img_a.jpg img_b.jpg 25 out
 */
int main(int argc, char **argv)
{
    if (argc < 2)
    {
        printUsage(argv[0]);
        return 1;
    }

    int threshold = 25;
    std::string output_root = "frame_diff_result";

    FrameDiff fd;
    configureFrameDiff(fd, threshold);

    // 两图模式: prog img1 img2 [threshold] [out_root]
    if (argc >= 3 && !isDirectory(argv[1]))
    {
        cv::Mat probe = cv::imread(argv[2]);
        if (!probe.empty())
        {
            if (argc >= 4 && parseOptionalInt(argv[3], threshold))
            {
                configureFrameDiff(fd, threshold);
                if (argc >= 5)
                    output_root = argv[4];
            }
            else if (argc >= 4)
            {
                output_root = argv[3];
            }
            const MotionOutputDirs dirs = prepareMotionOutputDirs(output_root);
            if (dirs.root.empty())
                return 1;
            return runOnTwoImages(fd, argv[1], argv[2], dirs);
        }
    }

    // 文件夹或单图/视频
    std::string input = argv[1];
    if (argc >= 3)
    {
        if (parseOptionalInt(argv[2], threshold))
        {
            configureFrameDiff(fd, threshold);
            if (argc >= 4)
                output_root = argv[3];
        }
        else
        {
            output_root = argv[2];
        }
    }

    const MotionOutputDirs dirs = prepareMotionOutputDirs(output_root);
    if (dirs.root.empty())
        return 1;

    std::cout << "帧差参数: threshold=" << fd.getThreshold()
              << " motion_ratio=" << fd.getMotionRatioThreshold()
              << " min_area=" << fd.getMinArea() << std::endl;
    std::cout << "输出目录: " << dirs.root << std::endl;

    if (isDirectory(input))
    {
        std::vector<std::string> paths;
        collectImagePaths(input, paths);
        if (paths.empty())
        {
            std::cerr << "文件夹内未找到图片: " << input << std::endl;
            return 1;
        }
        return runOnImageList(fd, paths, dirs);
    }

    cv::VideoCapture cap_probe(input);
    if (cap_probe.isOpened())
    {
        cap_probe.release();
        return runOnVideo(fd, input, dirs);
    }

    return runOnImageList(fd, {input}, dirs);
}
