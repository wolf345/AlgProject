#ifndef PERSON_YOLO_WORLD_H
#define PERSON_YOLO_WORLD_H

/**
 * @file person_yolo_world.h
 * @brief YOLOv8s-Worldv2 开放词汇检测（ncnn）
 *
 * 运行时 set_classes() 会按类别列表融合文本 embedding 并导出/加载对应 NCNN 模型。
 */

#include <opencv2/core/core.hpp>
#include <net.h>
#include <string>
#include <vector>

#include "yolo_world_types.h"

class PersonYoloWorld
{
public:
    PersonYoloWorld();
    ~PersonYoloWorld();

    void set_target_size(int size);
    void set_num_threads(int threads);
    void set_use_gpu(bool use_gpu);

    /** 设置开放词汇类别，变更后会重新融合导出 NCNN（有缓存） */
    int set_classes(const std::vector<std::string> &classes);

    const std::vector<std::string> &classes() const { return classes_; }

    int detect(const cv::Mat &bgr, std::vector<YoloWorldObject> &objects,
               float score_threshold = 0.25f, float nms_threshold = 0.45f);

    int draw(cv::Mat &bgr, const std::vector<YoloWorldObject> &objects);

private:
    int ensure_model_loaded();
    int fuse_and_load(const std::vector<std::string> &classes);
    static std::string classes_cache_key(const std::vector<std::string> &classes);

    ncnn::Net net;
    int target_size;
    int num_threads;
    bool use_gpu;
    int num_classes_;
    std::vector<std::string> classes_;
    std::string loaded_cache_key_;
    std::string base_pt_path_;
    std::string cache_root_;
    std::string fuse_script_path_;
};

#endif // PERSON_YOLO_WORLD_H
