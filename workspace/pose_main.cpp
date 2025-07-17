#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <iostream>
#include <numeric>
#include <deque>

#include "pose_detect_api.h"
#include <benchmark.h>

static int draw_fps(cv::Mat &rgb)
{
    float avg_fps = 0.f;
    {
        static double t0 = 0.f;
        static float fps_history[10] = {0.f};
        double t1 = ncnn::get_current_time();
        if (t0 == 0.f)
        {
            t0 = t1;
            return 0;
        }
        float fps = 1000.f / (t1 - t0);
        t0 = t1;
        for (int i = 9; i >= 1; i--)
        {
            fps_history[i] = fps_history[i - 1];
        }
        fps_history[0] = fps;
        if (fps_history[9] == 0.f)
        {
            return 0;
        }
        for (int i = 0; i < 10; i++)
        {
            avg_fps += fps_history[i];
        }
        avg_fps /= 10.f;
    }
    char text[32];
    sprintf(text, "FPS=%.2f", avg_fps);
    int baseLine = 0;
    cv::Size label_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
    int y = 0;
    int x = rgb.cols - label_size.width;
    cv::rectangle(rgb, cv::Rect(cv::Point(x, y), cv::Size(label_size.width, label_size.height + baseLine)),
                  cv::Scalar(255, 255, 255), -1);
    cv::putText(rgb, text, cv::Point(x, y + label_size.height),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0));
    return 0;
}

int image_demo(PoseDetectAPI &pose_api, const char *imagepath)
{
    std::vector<Object> objects;
    std::vector<std::vector<keypoint>> all_points;
    cv::Mat image = cv::imread(imagepath);
    if (image.empty())
    {
        fprintf(stderr, "cv::imread %s failed\n", imagepath);
        return -1;
    }
    int64 pre_start = cv::getTickCount();
    pose_api.detect_and_pose(image, objects, all_points);
    int64 pre_end = cv::getTickCount();
    double pre_time = (pre_end - pre_start) / cv::getTickFrequency();
    std::cout << "cost time: " << pre_time * 1000 << " ms" << std::endl;
    std::cout << "FPS: " << (1.0 / pre_time) << std::endl;
    // 绘制所有检测框和关键点
    for (size_t i = 0; i < objects.size(); ++i) {
        cv::rectangle(image, objects[i].rect, cv::Scalar(0,255,0), 2);
        for (const auto& pt : all_points[i]) {
            if (pt.score > 0.1)
                cv::circle(image, cv::Point(pt.x, pt.y), 3, cv::Scalar(100,255,150), -1);
        }
    }
    cv::imwrite("./pose-result.png", image);
    return 0;
}

int webcam_demo(PoseDetectAPI &pose_api, int cam_id)
{
    cv::Mat bgr;
    cv::VideoCapture cap(cam_id, cv::CAP_V4L2);
    std::vector<std::vector<keypoint>> all_points;
    std::vector<Object> objects;
    static std::deque<float> foot_y_history;
    const int window_size = 5;
    static int jump_count = 0;
    enum JumpState { STANDING, JUMPING, IN_AIR };
    static JumpState state = STANDING;
    const float jump_threshold = 40.0f;
    const float land_threshold = 20.0f;
    while (true)
    {
        cap >> bgr;
        pose_api.detect_and_pose(bgr, objects, all_points);
        for (size_t i = 0; i < objects.size(); i++)
        {
            // 跳跃检测逻辑
            if (all_points[i].size() >= 17 && all_points[i][15].score > 0.1 && all_points[i][16].score > 0.1)
            {
                float foot_y = (all_points[i][15].y + all_points[i][16].y) / 2.0f;
                foot_y_history.push_back(foot_y);
                if (foot_y_history.size() > window_size) foot_y_history.pop_front();
                float avg_foot_y = std::accumulate(foot_y_history.begin(), foot_y_history.end(), 0.0f) / foot_y_history.size();
                if (state == STANDING && (avg_foot_y - foot_y) > jump_threshold)
                {
                    state = JUMPING;
                    jump_count++;
                }
                if (state == JUMPING && (foot_y - avg_foot_y) > land_threshold)
                {
                    state = STANDING;
                }
            }
        }
        // 绘制所有检测框和关键点
        for (size_t i = 0; i < objects.size(); ++i) {
            cv::rectangle(bgr, objects[i].rect, cv::Scalar(0,255,0), 2);
            for (const auto& pt : all_points[i]) {
                if (pt.score > 0.1)
                    cv::circle(bgr, cv::Point(pt.x, pt.y), 3, cv::Scalar(100,255,150), -1);
            }
        }
        // 显示跳跃次数
        char count_text[32];
        sprintf(count_text, "Jump Count: %d", jump_count);
        cv::putText(bgr, count_text, cv::Point(30, 60), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 0, 255), 2);
        draw_fps(bgr);
        cv::imshow("test", bgr);
        cv::waitKey(1);
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 3)
    {
        fprintf(stderr, "usage: %s [mode] [path]. \n For webcam mode=0, path is cam id; \n For image demo, mode=1, path=xxx/xxx/*.jpg;\n", argv[0]);
        return -1;
    }
    PoseDetectAPI pose_api;
    pose_api.set_use_gpu(true);
    pose_api.init("../models/rtmdet-nano.param", "../models/rtmdet-nano.bin", 
                    "../models/rtmpose-s.param", "../models/rtmpose-s.bin");
    
    switch (atoi(argv[1]))
    {
        case 0:
        {
            int cam_id = atoi(argv[2]);
            webcam_demo(pose_api, cam_id);
            break;
        }
        case 1:
        {
            const char *image_path = argv[2];
            int count = 1;
            while(count--)
            {
                image_demo(pose_api, image_path);
            }
            
            break;
        }
        default:
            fprintf(stderr, "usage: %s [mode] [path]. \n For webcam mode=0, path is cam id; \n For image demo, mode=1, path=xxx/xxx/*.jpg;\n", argv[0]);
            break;
    }
    return 0;
}
