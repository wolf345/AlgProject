#ifndef PEOPLE_COUNTING_H_
#define PEOPLE_COUNTING_H_

#include <memory>
#include <opencv2/core.hpp>
#include <vector>

/** 单个行人检测框（COCO person） */
struct PeopleCountingResult
{
    int xmin;
    int ymin;
    int xmax;
    int ymax;
    float score;
};

/**
 * 人数统计：对外仅依赖本头文件与 OpenCV，实现细节在 .cpp 中（可不向第三方提供底层检测头文件）。
 */
class PeopleCounting
{
public:
    PeopleCounting();
    ~PeopleCounting();

    PeopleCounting(const PeopleCounting &) = delete;
    PeopleCounting &operator=(const PeopleCounting &) = delete;
    PeopleCounting(PeopleCounting &&) noexcept;
    PeopleCounting &operator=(PeopleCounting &&) noexcept;

    /** 加载模型；须在 analyze 之前调用。须为可读的文件路径（可为绝对路径）。 */
    bool init(const char *param_path, const char *bin_path);

    /** 单帧分析：返回所有 person（COCO id=0）检测框 */
    std::vector<PeopleCountingResult> analyze(const cv::Mat &frame);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif
