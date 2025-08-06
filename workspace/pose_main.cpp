#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <iostream>
#include <numeric>
#include <deque>

#include "pose_detect_api.h"
#include "STrack.h"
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

// 输入：vector<keypoint> points, vector<int> indices
static cv::Point2f calc_center(const std::vector<keypoint>& points, const std::vector<int>& indices) {
    float sum_x = 0, sum_y = 0;
    int count = 0;
    for (int idx : indices) {
        if (points[idx].score > 0.35) { // 过滤低置信度
            sum_x += points[idx].x;
            sum_y += points[idx].y;
            count++;
        }
    }
    if (count == 0) return cv::Point2f(-1, -1); // 无有效点
    return cv::Point2f(sum_x / count, sum_y / count);
}

static cv::Point2f calc_gravity(const std::vector<keypoint>& points, const std::vector<int>& indices) {
    float sum_x = 0, sum_y = 0, sum_score = 0;
    for (int idx : indices) {
        if (points[idx].score > 0.35) {
            sum_x += points[idx].x * points[idx].score;
            sum_y += points[idx].y * points[idx].score;
            sum_score += points[idx].score;
        }
    }
    if (sum_score == 0) return cv::Point2f(-1, -1);
    return cv::Point2f(sum_x / sum_score, sum_y / sum_score);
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
    const int num_joints = 18;
    int skele_index[][2] = {
        {0, 1}, {0, 2}, {1, 3}, {2, 4}, {0, 5}, {0, 6}, {5, 6}, {5, 7}, {7, 9},
        {6, 8}, {8, 10}, {11, 12}, {5, 11}, {11, 13}, {13, 15}, {6, 12}, {12, 14}, {14, 16}
    };
    int color_index[][3] = {
        {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255},
        {0, 255, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 255, 0},
        {255, 0, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 0, 255}
    };
    for (size_t i = 0; i < objects.size(); ++i) {
        // 误报检测：如果检测框占图片面积超过90%，则认为是误报
        float image_area = image.cols * image.rows;
        float object_area = objects[i].rect.width * objects[i].rect.height;
        float area_ratio = object_area / image_area;
        
        if (area_ratio > 0.8f) {
            std::cout << "误报检测：检测框占图片面积 " << (area_ratio * 100) << "%，跳过该检测结果" << std::endl;
            continue; // 跳过这个检测结果
        }
        
        // // 画检测框
        // cv::rectangle(image, objects[i].rect, cv::Scalar(0,255,0), 2);
        // // 画骨架线
        // for (int j = 0; j < num_joints; j++) {
        //     int idx1 = skele_index[j][0];
        //     int idx2 = skele_index[j][1];
        //     if (all_points[i][idx1].score > 0.35 && all_points[i][idx2].score > 0.35) {
        //         cv::line(image,
        //                  cv::Point(int(all_points[i][idx1].x+0.5f), int(all_points[i][idx1].y+0.5f)),
        //                  cv::Point(int(all_points[i][idx2].x+0.5f), int(all_points[i][idx2].y+0.5f)),
        //                  cv::Scalar(color_index[j][0], color_index[j][1], color_index[j][2]), 2);
        //     }
        // }
        // 画关键点
        for (int j = 0; j < num_joints; j++) {
            if (all_points[i][j].score > 0.35) {
                cv::Point pt(int(all_points[i][j].x+0.5f), int(all_points[i][j].y+0.5f));
                cv::circle(image, pt, 3, cv::Scalar(100,255,150), -1); // 画点
                // 在点旁边写上编号
                cv::putText(image, std::to_string(j), pt + cv::Point(5, -5), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
            }
        }
        // // ====== 新增：头部重心、上半身重心、倾斜角度 ======
        // std::vector<int> head_indices = {0, 1, 2, 3, 4};      // 头部
        // std::vector<int> trunk_indices = {5, 6, 11, 12};      // 上半身（去掉手臂）
        // cv::Point2f head_gravity = calc_gravity(all_points[i], head_indices);
        // cv::Point2f trunk_gravity = calc_gravity(all_points[i], trunk_indices);
        // // 可视化重心
        // if (head_gravity.x > 0 && head_gravity.y > 0)
        //     cv::circle(image, head_gravity, 5, cv::Scalar(0,255,255), -1); // 黄色
        // if (trunk_gravity.x > 0 && trunk_gravity.y > 0)
        //     cv::circle(image, trunk_gravity, 5, cv::Scalar(255,0,255), -1); // 紫色
        // // 画连线
        // if (head_gravity.x > 0 && trunk_gravity.x > 0)
        //     cv::line(image, head_gravity, trunk_gravity, cv::Scalar(0,0,255), 2);
        // // 计算夹角（倾斜角度）
        // float dx = trunk_gravity.x - head_gravity.x;
        // float dy = trunk_gravity.y - head_gravity.y;
        // float angle_rad = atan2(dx, dy); // 注意参数顺序
        // float angle_deg = -angle_rad * 180.0 / CV_PI;
        // // 显示角度
        // if (head_gravity.x > 0 && trunk_gravity.x > 0)
        //     cv::putText(image, "Angle: " + std::to_string(angle_deg), head_gravity, cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
        // // ====== 新增结束 ======
        // // ====== 新增：脚踝中点与头部重心夹角 ======
        // if (all_points[i][15].score > 0.35 && all_points[i][16].score > 0.35 && head_gravity.x > 0 && head_gravity.y > 0) {
        //     cv::Point2f ankle_center(
        //         (all_points[i][15].x + all_points[i][16].x) / 2.0f,
        //         (all_points[i][15].y + all_points[i][16].y) / 2.0f
        //     );
        //     // 可视化脚踝中点
        //     cv::circle(image, ankle_center, 5, cv::Scalar(0,255,0), -1); // 绿色
        //     // 画主轴线
        //     cv::line(image, ankle_center, head_gravity, cv::Scalar(255,128,0), 2);
        //     // 计算主轴向量
        //     float dx2 = head_gravity.x - ankle_center.x;
        //     float dy2 = head_gravity.y - ankle_center.y;
        //     // 与地面（x轴）夹角
        //     float ground_angle_rad = atan2(dy2, dx2);
        //     float ground_angle_deg = ground_angle_rad * 180.0 / CV_PI;
        //     // 与竖直方向（y轴）夹角
        //     float vertical_angle_rad = atan2(dx2, dy2);
        //     float vertical_angle_deg = -vertical_angle_rad * 180.0 / CV_PI;
        //     // 显示角度
        //     cv::putText(image, "Ankle-Head X: " + std::to_string(ground_angle_deg), ankle_center + cv::Point2f(0, 30), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255,0,0), 2);
        //     cv::putText(image, "Ankle-Head Y: " + std::to_string(vertical_angle_deg), ankle_center + cv::Point2f(0, 60), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,0,255), 2);
        // }
        // // ====== 新增结束 ======
        // ====== 角度计算（与JNI一致，含风险排查） ======
        std::vector<int> head_indices = {0, 1, 2, 3, 4};
        std::vector<int> trunk_indices = {5, 6, 11, 12};
        cv::Point2f head_gravity(0,0), trunk_gravity(0,0), ankle_center(0,0);
        float sum_x = 0, sum_y = 0, sum_score = 0;
        int valid_head = 0;
        for (int idx : head_indices) {
            if (idx < all_points[i].size() && all_points[i][idx].score > 0.35) {
                std::cout << "head_indices: " << idx << " score: " << all_points[i][idx].score << std::endl;
                sum_x += all_points[i][idx].x * all_points[i][idx].score;
                sum_y += all_points[i][idx].y * all_points[i][idx].score;
                sum_score += all_points[i][idx].score;
                valid_head++;
            }
        }
        if (valid_head < 2) {
            cv::putText(image, "Head keypoint low conf, angle invalid", cv::Point(30, 100), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
            continue;
        }
        head_gravity.x = sum_x / sum_score;
        head_gravity.y = sum_y / sum_score;
        sum_x = sum_y = sum_score = 0;
        int valid_trunk = 0;
        for (int idx : trunk_indices) {
            if (idx < all_points[i].size() && all_points[i][idx].score > 0.35) {
                std::cout << "trunk_indices: " << idx << " score: " << all_points[i][idx].score << std::endl;
                sum_x += all_points[i][idx].x * all_points[i][idx].score;
                sum_y += all_points[i][idx].y * all_points[i][idx].score;
                sum_score += all_points[i][idx].score;
                valid_trunk++;
            }
        }
        // 角度有效性判断
        bool trunk_valid = (valid_trunk >= 2 && sum_score > 0 && std::isfinite(head_gravity.x));
        bool ankle_valid = (all_points[i].size() > 16 && all_points[i][15].score > 0.35 && all_points[i][16].score > 0.35);

        if (!trunk_valid) {
            cv::putText(image, "Trunk keypoint low conf, angle invalid", cv::Point(30, 130), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
        }
        if (!ankle_valid) {
            cv::putText(image, "Ankle keypoint low conf, angle invalid", cv::Point(30, 160), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
        }

        if (trunk_valid) {
            trunk_gravity.x = sum_x / sum_score;
            trunk_gravity.y = sum_y / sum_score;
        } else {
            trunk_gravity.x = trunk_gravity.y = NAN;
        }
        if (ankle_valid) {
            ankle_center.x = (all_points[i][15].x + all_points[i][16].x) / 2.0f;
            ankle_center.y = (all_points[i][15].y + all_points[i][16].y) / 2.0f;
        } else {
            ankle_center.x = ankle_center.y = NAN;
        }

        // 角度变量提前赋NAN
        float angleTrunkX = NAN, angleTrunkY = NAN, angleAnkleX = NAN, angleAnkleY = NAN;
        if (trunk_valid) {
            float dx_trunk = trunk_gravity.x - head_gravity.x;
            float dy_trunk = trunk_gravity.y - head_gravity.y;
            angleTrunkX = atan2(dy_trunk, dx_trunk) * 180.0f / CV_PI;
            angleTrunkY = atan2(dx_trunk, dy_trunk) * 180.0f / CV_PI;
        }
        if (ankle_valid) {
            float dx2 = ankle_center.x - head_gravity.x;
            float dy2 = ankle_center.y - head_gravity.y;
            angleAnkleX = atan2(dy2, dx2) * 180.0f / CV_PI;
            angleAnkleY = atan2(dx2, dy2) * 180.0f / CV_PI;
        }

        // 输出和可视化时用isfinite判断
        std::string trunkX_text = "TrunkX: " + std::to_string(angleTrunkX);
        std::string trunkY_text = "TrunkY: " + std::to_string(angleTrunkY);
        std::string ankleX_text = "AnkleX: " + std::to_string(angleAnkleX);
        std::string ankleY_text = "AnkleY: " + std::to_string(angleAnkleY);
        cv::putText(image, trunkX_text, head_gravity + cv::Point2f(0, 0), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
        cv::putText(image, trunkY_text, head_gravity + cv::Point2f(0, 20), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,128,255), 1);
        cv::putText(image, ankleX_text, head_gravity + cv::Point2f(0, 40), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255,0,0), 1);
        cv::putText(image, ankleY_text, head_gravity + cv::Point2f(0, 60), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,255,0), 1);

        std::cout << "angleTrunkX: " << angleTrunkX << " angleTrunkY: " << angleTrunkY << " angleAnkleX: " << angleAnkleX << " angleAnkleY: " << angleAnkleY << std::endl;
        // 画主轴连线（以头部为起点，指向躯干/脚踝）
        if (head_gravity.x > 0 && head_gravity.y > 0 && trunk_gravity.x > 0 && trunk_gravity.y > 0)
            cv::line(image, head_gravity, trunk_gravity, cv::Scalar(0,0,255), 2); // 红色：头-躯干
        if (head_gravity.x > 0 && head_gravity.y > 0 && ankle_center.x > 0 && ankle_center.y > 0)
            cv::line(image, head_gravity, ankle_center, cv::Scalar(0,255,0), 2); // 绿色：头-脚踝
        
        
        // 画图像坐标系（左上角为原点，x轴向右，y轴向下）
        int axis_len = 80;
        cv::arrowedLine(image, cv::Point(20, 20), cv::Point(20 + axis_len, 20), cv::Scalar(255, 0, 255), 2, cv::LINE_AA, 0, 0.2); // x轴
        cv::arrowedLine(image, cv::Point(20, 20), cv::Point(20, 20 + axis_len), cv::Scalar(0, 255, 255), 2, cv::LINE_AA, 0, 0.2); // y轴
        cv::putText(image, "x", cv::Point(20 + axis_len + 5, 25), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255,0,255), 2);
        cv::putText(image, "y", cv::Point(10, 20 + axis_len + 20), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,255,255), 2);
        
        int line_axis_len = 60;
        if (std::isfinite(angleTrunkX)) {
            float trunkx_rad = angleTrunkX * CV_PI / 180.0f;
            cv::Point trunkx_end(20 + int(line_axis_len * cos(trunkx_rad)), 20 + int(line_axis_len * sin(trunkx_rad)));
            cv::arrowedLine(image, cv::Point(20, 20), trunkx_end, cv::Scalar(0,0,255), 1, cv::LINE_AA, 0, 0.2);
        }
        if (std::isfinite(angleAnkleX)) {
            float anklex_rad = angleAnkleX * CV_PI / 180.0f;
            cv::Point anklex_end(20 + int(line_axis_len * cos(anklex_rad)), 20 + int(line_axis_len * sin(anklex_rad)));
            cv::arrowedLine(image, cv::Point(20, 20), anklex_end, cv::Scalar(0,255,0), 1, cv::LINE_AA, 0, 0.2);
        }
        // ====== 角度计算结束 ======
    }
    cv::imwrite("./pose-result.png", image);
    return 0;
}

cv::Mat image_demo_mat(PoseDetectAPI &pose_api, const cv::Mat &input_image)
{
    std::vector<Object> objects;
    std::vector<std::vector<keypoint>> all_points;
    cv::Mat image = input_image.clone(); // 克隆输入图像，避免修改原图
    
    int64 pre_start = cv::getTickCount();
    pose_api.detect_and_pose(image, objects, all_points);
    int64 pre_end = cv::getTickCount();
    double pre_time = (pre_end - pre_start) / cv::getTickFrequency();
    std::cout << "cost time: " << pre_time * 1000 << " ms" << std::endl;
    std::cout << "FPS: " << (1.0 / pre_time) << std::endl;
    
    const int num_joints = 18;
    int skele_index[][2] = {
        {0, 1}, {0, 2}, {1, 3}, {2, 4}, {0, 5}, {0, 6}, {5, 6}, {5, 7}, {7, 9},
        {6, 8}, {8, 10}, {11, 12}, {5, 11}, {11, 13}, {13, 15}, {6, 12}, {12, 14}, {14, 16}
    };
    int color_index[][3] = {
        {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255},
        {0, 255, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 255, 0},
        {255, 0, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 0, 255}
    };
    
    for (size_t i = 0; i < objects.size(); ++i) {
        // 误报检测：如果检测框占图片面积超过90%，则认为是误报
        float image_area = image.cols * image.rows;
        float object_area = objects[i].rect.width * objects[i].rect.height;
        float area_ratio = object_area / image_area;
        
        if (area_ratio > 0.8f) {
            std::cout << "误报检测：检测框占图片面积 " << (area_ratio * 100) << "%，跳过该检测结果" << std::endl;
            continue; // 跳过这个检测结果
        }
        
        // // 画检测框
        cv::rectangle(image, objects[i].rect, cv::Scalar(0,255,0), 2);
          // 画骨架线
        for (int j = 0; j < num_joints; j++) {
            int idx1 = skele_index[j][0];
            int idx2 = skele_index[j][1];
            if (all_points[i][idx1].score > 0.35 && all_points[i][idx2].score > 0.35) {
                cv::line(image,
                         cv::Point(int(all_points[i][idx1].x+0.5f), int(all_points[i][idx1].y+0.5f)),
                         cv::Point(int(all_points[i][idx2].x+0.5f), int(all_points[i][idx2].y+0.5f)),
                         cv::Scalar(color_index[j][0], color_index[j][1], color_index[j][2]), 2);
            }
        }

        // 画关键点
        for (int j = 0; j < num_joints; j++) {
            if (all_points[i][j].score > 0.35) {
                cv::Point pt(int(all_points[i][j].x+0.5f), int(all_points[i][j].y+0.5f));
                cv::circle(image, pt, 3, cv::Scalar(100,255,150), -1); // 画点
                // 在点旁边写上编号
                cv::putText(image, std::to_string(j), pt + cv::Point(5, -5), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
            }
        }
        
        // ====== 角度计算（与JNI一致，含风险排查） ======
        std::vector<int> head_indices = {0, 1, 2, 3, 4};
        std::vector<int> trunk_indices = {5, 6, 11, 12};
        cv::Point2f head_gravity(0,0), trunk_gravity(0,0), ankle_center(0,0);
        
        float sum_x = 0, sum_y = 0, sum_score = 0;
        int valid_head = 0;
        for (int idx : head_indices) {
            if (idx < all_points[i].size() && all_points[i][idx].score > 0.35) {
                std::cout << "head_indices: " << idx << " score: " << all_points[i][idx].score << std::endl;
                sum_x += all_points[i][idx].x * all_points[i][idx].score;
                sum_y += all_points[i][idx].y * all_points[i][idx].score;
                sum_score += all_points[i][idx].score;
                valid_head++;
            }
        }
        if (valid_head < 2) {
            cv::putText(image, "Head keypoint low conf, angle invalid", cv::Point(30, 100), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
            continue;
        }
        head_gravity.x = sum_x / sum_score;
        head_gravity.y = sum_y / sum_score;
        sum_x = sum_y = sum_score = 0;
        int valid_trunk = 0;
        for (int idx : trunk_indices) {
            if (idx < all_points[i].size() && all_points[i][idx].score > 0.35) {
                std::cout << "trunk_indices: " << idx << " score: " << all_points[i][idx].score << std::endl;
                sum_x += all_points[i][idx].x * all_points[i][idx].score;
                sum_y += all_points[i][idx].y * all_points[i][idx].score;
                sum_score += all_points[i][idx].score;
                valid_trunk++;
            }
        }
        // 角度有效性判断
        bool trunk_valid = (valid_trunk >= 2 && sum_score > 0 && std::isfinite(head_gravity.x));
        bool ankle_valid = (all_points[i].size() > 16 && all_points[i][15].score > 0.35 && all_points[i][16].score > 0.35);

        if (!trunk_valid) {
            cv::putText(image, "Trunk keypoint low conf, angle invalid", cv::Point(30, 130), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
        }
        if (!ankle_valid) {
            cv::putText(image, "Ankle keypoint low conf, angle invalid", cv::Point(30, 160), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
        }

        if (trunk_valid) {
            trunk_gravity.x = sum_x / sum_score;
            trunk_gravity.y = sum_y / sum_score;
        } else {
            trunk_gravity.x = trunk_gravity.y = NAN;
        }
        if (ankle_valid) {
            ankle_center.x = (all_points[i][15].x + all_points[i][16].x) / 2.0f;
            ankle_center.y = (all_points[i][15].y + all_points[i][16].y) / 2.0f;
        } else {
            ankle_center.x = ankle_center.y = NAN;
        }

        // 角度变量提前赋NAN
        float angleTrunkX = NAN, angleTrunkY = NAN, angleAnkleX = NAN, angleAnkleY = NAN;
        if (trunk_valid) {
            float dx_trunk = trunk_gravity.x - head_gravity.x;
            float dy_trunk = trunk_gravity.y - head_gravity.y;
            angleTrunkX = atan2(dy_trunk, dx_trunk) * 180.0f / CV_PI;
            angleTrunkY = atan2(dx_trunk, dy_trunk) * 180.0f / CV_PI;
        }
        if (ankle_valid) {
            float dx2 = ankle_center.x - head_gravity.x;
            float dy2 = ankle_center.y - head_gravity.y;
            angleAnkleX = atan2(dy2, dx2) * 180.0f / CV_PI;
            angleAnkleY = atan2(dx2, dy2) * 180.0f / CV_PI;
        }

        // 输出和可视化时用isfinite判断
        std::string trunkX_text = "TrunkX: " + std::to_string(angleTrunkX);
        std::string trunkY_text = "TrunkY: " + std::to_string(angleTrunkY);
        std::string ankleX_text = "AnkleX: " + std::to_string(angleAnkleX);
        std::string ankleY_text = "AnkleY: " + std::to_string(angleAnkleY);
        cv::putText(image, trunkX_text, head_gravity + cv::Point2f(0, 0), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
        cv::putText(image, trunkY_text, head_gravity + cv::Point2f(0, 20), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,128,255), 1);
        cv::putText(image, ankleX_text, head_gravity + cv::Point2f(0, 40), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255,0,0), 1);
        cv::putText(image, ankleY_text, head_gravity + cv::Point2f(0, 60), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,255,0), 1);

        std::cout << "angleTrunkX: " << angleTrunkX << " angleTrunkY: " << angleTrunkY << " angleAnkleX: " << angleAnkleX << " angleAnkleY: " << angleAnkleY << std::endl;
        // 画主轴连线（以头部为起点，指向躯干/脚踝）
        if (head_gravity.x > 0 && head_gravity.y > 0 && trunk_gravity.x > 0 && trunk_gravity.y > 0)
            cv::line(image, head_gravity, trunk_gravity, cv::Scalar(0,0,255), 2); // 红色：头-躯干
        if (head_gravity.x > 0 && head_gravity.y > 0 && ankle_center.x > 0 && ankle_center.y > 0)
            cv::line(image, head_gravity, ankle_center, cv::Scalar(0,255,0), 2); // 绿色：头-脚踝
        
        
        // 画图像坐标系（左上角为原点，x轴向右，y轴向下）
        int axis_len = 80;
        cv::arrowedLine(image, cv::Point(20, 20), cv::Point(20 + axis_len, 20), cv::Scalar(255, 0, 255), 2, cv::LINE_AA, 0, 0.2); // x轴
        cv::arrowedLine(image, cv::Point(20, 20), cv::Point(20, 20 + axis_len), cv::Scalar(0, 255, 255), 2, cv::LINE_AA, 0, 0.2); // y轴
        cv::putText(image, "x", cv::Point(20 + axis_len + 5, 25), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255,0,255), 2);
        cv::putText(image, "y", cv::Point(10, 20 + axis_len + 20), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,255,255), 2);
        
        int line_axis_len = 60;
        if (std::isfinite(angleTrunkX)) {
            float trunkx_rad = angleTrunkX * CV_PI / 180.0f;
            cv::Point trunkx_end(20 + int(line_axis_len * cos(trunkx_rad)), 20 + int(line_axis_len * sin(trunkx_rad)));
            cv::arrowedLine(image, cv::Point(20, 20), trunkx_end, cv::Scalar(0,0,255), 1, cv::LINE_AA, 0, 0.2);
        }
        if (std::isfinite(angleAnkleX)) {
            float anklex_rad = angleAnkleX * CV_PI / 180.0f;
            cv::Point anklex_end(20 + int(line_axis_len * cos(anklex_rad)), 20 + int(line_axis_len * sin(anklex_rad)));
            cv::arrowedLine(image, cv::Point(20, 20), anklex_end, cv::Scalar(0,255,0), 1, cv::LINE_AA, 0, 0.2);
        }
        // ====== 角度计算结束 ======
    }
    
    return image; // 返回处理后的图像
}

// 主目标推理与可视化（仿照image_demo_mat）
cv::Mat main_target_demo_all(PoseDetectAPI &pose_api, const cv::Mat &input_image, float detThresh, float keypointScoreThresh)
{
    static std::vector<Object> last_objects_main;
    static std::vector<std::vector<keypoint>> last_all_points_main;
    static int lost_count_main = 0;
    static int max_lost_frames = 5;
    static float max_person_area_ratio = 0.8f;

    std::vector<Object> objects;
    std::vector<std::vector<keypoint>> all_points;
    cv::Mat image = input_image.clone();

    // 1. 推理
    pose_api.detect_and_pose(image, objects, all_points, detThresh);

    // 2. 检测补偿机制
    static int last_object_count_main = 0;
    if (objects.size() != last_object_count_main && lost_count_main < max_lost_frames) {
        // 补偿
        objects = last_objects_main;
        all_points = last_all_points_main;
        lost_count_main++;
    } else {
        // 用新结果
        last_objects_main = objects;
        last_all_points_main = all_points;
        last_object_count_main = objects.size();
        lost_count_main = 0;
    }

    // 3. 面积过滤+主目标选择
    int width = image.cols, height = image.rows;
    float cx = width / 2.0f, cy = height / 2.0f;
    int best_idx = -1;
    float best_score = 1e9, best_area = 0;
    std::cout << "objects.size(): " << objects.size() << std::endl;
    for (size_t i = 0; i < objects.size(); ++i) {
        float image_area = width * height;
        float object_area = objects[i].rect.width * objects[i].rect.height;
        float area_ratio = object_area / image_area;
        if (area_ratio > max_person_area_ratio) continue;
        float obj_cx = objects[i].rect.x + objects[i].rect.width / 2.0f;
        float obj_cy = objects[i].rect.y + objects[i].rect.height / 2.0f;
        float dist2center = (obj_cx - cx) * (obj_cx - cx) + (obj_cy - cy) * (obj_cy - cy);
        float area = objects[i].rect.width * objects[i].rect.height;
        float score = dist2center - area * 0.01f;
        if (score < best_score || (fabs(score - best_score) < 1e-3 && area > best_area)) {
            best_score = score;
            best_area = area;
            best_idx = i;
        }
    }
    if (best_idx < 0) return image; // 没有主目标

    // 4. 可视化（骨架、关键点、角度等，仿照image_demo_mat）
    const int num_joints = 18;
    int skele_index[][2] = {
        {0, 1}, {0, 2}, {1, 3}, {2, 4}, {0, 5}, {0, 6}, {5, 6}, {5, 7}, {7, 9},
        {6, 8}, {8, 10}, {11, 12}, {5, 11}, {11, 13}, {13, 15}, {6, 12}, {12, 14}, {14, 16}
    };
    int color_index[][3] = {
        {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255},
        {0, 255, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 255, 0},
        {255, 0, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 0, 255}
    };
    const auto& points = all_points[best_idx];
    // 画检测框
    cv::rectangle(image, objects[best_idx].rect, cv::Scalar(0,255,0), 2);
    
    // 在检测框上添加"BEST OBJ"标签
    std::string best_obj_text = "BEST OBJ";
    int baseLine = 0;
    cv::Size label_size = cv::getTextSize(best_obj_text, cv::FONT_HERSHEY_SIMPLEX, 0.8, 2, &baseLine);
    
    int x = objects[best_idx].rect.x;
    int y = objects[best_idx].rect.y - label_size.height - baseLine;
    if (y < 0)
        y = 0;
    if (x + label_size.width > image.cols)
        x = image.cols - label_size.width;
    
    // 绘制标签背景
    cv::rectangle(image, cv::Rect(cv::Point(x, y), cv::Size(label_size.width, label_size.height + baseLine)), cv::Scalar(0,255,0), -1);
    
    // 绘制标签文字
    cv::putText(image, best_obj_text, cv::Point(x, y + label_size.height), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0,0,0), 2);
    // 画骨架线
    for (int j = 0; j < num_joints; j++) {
        int idx1 = skele_index[j][0];
        int idx2 = skele_index[j][1];
        if (points[idx1].score > 0.35 && points[idx2].score > 0.35) {
            cv::line(image,
                     cv::Point(int(points[idx1].x+0.5f), int(points[idx1].y+0.5f)),
                     cv::Point(int(points[idx2].x+0.5f), int(points[idx2].y+0.5f)),
                     cv::Scalar(color_index[j][0], color_index[j][1], color_index[j][2]), 2);
        }
    }
    // 画关键点
    for (int j = 0; j < num_joints; j++) {
        if (points[j].score > 0.35) {
            cv::Point pt(int(points[j].x+0.5f), int(points[j].y+0.5f));
            cv::circle(image, pt, 3, cv::Scalar(100,255,150), -1);
            cv::putText(image, std::to_string(j), pt + cv::Point(5, -5), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
        }
    }
    // ====== 角度计算与可视化 ======
    std::vector<int> head_indices = {0, 1, 2, 3, 4};
    std::vector<int> trunk_indices = {5, 6, 11, 12};
    cv::Point2f head_gravity(0,0), trunk_gravity(0,0), ankle_center(0,0);
    float sum_x = 0, sum_y = 0, sum_score = 0;
    int valid_head = 0;
    for (int idx : head_indices) {
        if (idx < points.size() && points[idx].score > 0.35) {
            sum_x += points[idx].x * points[idx].score;
            sum_y += points[idx].y * points[idx].score;
            sum_score += points[idx].score;
            valid_head++;
        }
    }
    if (valid_head < 2) {
        cv::putText(image, "Head keypoint low conf, angle invalid", cv::Point(30, 100), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
        return image;
    }
    head_gravity.x = sum_x / sum_score;
    head_gravity.y = sum_y / sum_score;
    sum_x = sum_y = sum_score = 0;
    int valid_trunk = 0;
    for (int idx : trunk_indices) {
        if (idx < points.size() && points[idx].score > 0.35) {
            sum_x += points[idx].x * points[idx].score;
            sum_y += points[idx].y * points[idx].score;
            sum_score += points[idx].score;
            valid_trunk++;
        }
    }
    bool trunk_valid = (valid_trunk >= 2 && sum_score > 0 && std::isfinite(head_gravity.x));
    bool ankle_valid = (points.size() > 16 && points[15].score > 0.35 && points[16].score > 0.35);
    if (!trunk_valid) {
        cv::putText(image, "Trunk keypoint low conf, angle invalid", cv::Point(30, 130), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
    }
    if (!ankle_valid) {
        cv::putText(image, "Ankle keypoint low conf, angle invalid", cv::Point(30, 160), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
    }
    if (trunk_valid) {
        trunk_gravity.x = sum_x / sum_score;
        trunk_gravity.y = sum_y / sum_score;
    } else {
        trunk_gravity.x = trunk_gravity.y = NAN;
    }
    if (ankle_valid) {
        ankle_center.x = (points[15].x + points[16].x) / 2.0f;
        ankle_center.y = (points[15].y + points[16].y) / 2.0f;
    } else {
        ankle_center.x = ankle_center.y = NAN;
    }
    float angleTrunkX = NAN, angleTrunkY = NAN, angleAnkleX = NAN, angleAnkleY = NAN;
    if (trunk_valid) {
        float dx_trunk = trunk_gravity.x - head_gravity.x;
        float dy_trunk = trunk_gravity.y - head_gravity.y;
        angleTrunkX = atan2(dy_trunk, dx_trunk) * 180.0f / CV_PI;
        angleTrunkY = atan2(dx_trunk, dy_trunk) * 180.0f / CV_PI;
    }
    if (ankle_valid) {
        float dx2 = ankle_center.x - head_gravity.x;
        float dy2 = ankle_center.y - head_gravity.y;
        angleAnkleX = atan2(dy2, dx2) * 180.0f / CV_PI;
        angleAnkleY = atan2(dx2, dy2) * 180.0f / CV_PI;
    }
    std::string trunkX_text = "TrunkX: " + std::to_string(angleTrunkX);
    std::string trunkY_text = "TrunkY: " + std::to_string(angleTrunkY);
    std::string ankleX_text = "AnkleX: " + std::to_string(angleAnkleX);
    std::string ankleY_text = "AnkleY: " + std::to_string(angleAnkleY);
    cv::putText(image, trunkX_text, head_gravity + cv::Point2f(0, 0), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
    cv::putText(image, trunkY_text, head_gravity + cv::Point2f(0, 20), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,128,255), 1);
    cv::putText(image, ankleX_text, head_gravity + cv::Point2f(0, 40), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255,0,0), 1);
    cv::putText(image, ankleY_text, head_gravity + cv::Point2f(0, 60), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,255,0), 1);
    if (head_gravity.x > 0 && head_gravity.y > 0 && trunk_gravity.x > 0 && trunk_gravity.y > 0)
        cv::line(image, head_gravity, trunk_gravity, cv::Scalar(0,0,255), 2); // 红色：头-躯干
    if (head_gravity.x > 0 && head_gravity.y > 0 && ankle_center.x > 0 && ankle_center.y > 0)
        cv::line(image, head_gravity, ankle_center, cv::Scalar(0,255,0), 2); // 绿色：头-脚踝
    int axis_len = 80;
    cv::arrowedLine(image, cv::Point(20, 20), cv::Point(20 + axis_len, 20), cv::Scalar(255, 0, 255), 2, cv::LINE_AA, 0, 0.2); // x轴
    cv::arrowedLine(image, cv::Point(20, 20), cv::Point(20, 20 + axis_len), cv::Scalar(0, 255, 255), 2, cv::LINE_AA, 0, 0.2); // y轴
    cv::putText(image, "x", cv::Point(20 + axis_len + 5, 25), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255,0,255), 2);
    cv::putText(image, "y", cv::Point(10, 20 + axis_len + 20), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,255,255), 2);
    int line_axis_len = 60;
    if (std::isfinite(angleTrunkX)) {
        float trunkx_rad = angleTrunkX * CV_PI / 180.0f;
        cv::Point trunkx_end(20 + int(line_axis_len * cos(trunkx_rad)), 20 + int(line_axis_len * sin(trunkx_rad)));
        cv::arrowedLine(image, cv::Point(20, 20), trunkx_end, cv::Scalar(0,0,255), 1, cv::LINE_AA, 0, 0.2);
    }
    if (std::isfinite(angleAnkleX)) {
        float anklex_rad = angleAnkleX * CV_PI / 180.0f;
        cv::Point anklex_end(20 + int(line_axis_len * cos(anklex_rad)), 20 + int(line_axis_len * sin(anklex_rad)));
        cv::arrowedLine(image, cv::Point(20, 20), anklex_end, cv::Scalar(0,255,0), 1, cv::LINE_AA, 0, 0.2);
    }
    return image;
}

cv::Mat main_target_demo(PoseDetectAPI &pose_api, const cv::Mat &input_image, float detThresh, float keypointScoreThresh)
{
    static std::vector<Object> last_objects_main;
    static int lost_count_main = 0;
    static int max_lost_frames = 15;
    static float max_person_area_ratio = 0.8f;

    std::vector<Object> objects;
    cv::Mat image = input_image.clone();

    // 1. 检测
    pose_api.detect(image, objects, detThresh);

    // 2. 检测补偿机制
    static int last_object_count_main = 0;
    if (objects.size() != last_object_count_main && lost_count_main < max_lost_frames) {
        // 补偿
        objects = last_objects_main;
        lost_count_main++;
    } else {
        // 用新结果
        last_objects_main = objects;
        last_object_count_main = objects.size();
        lost_count_main = 0;
    }

    // 3. 面积过滤+主目标选择
    int width = image.cols, height = image.rows;
    float cx = width / 2.0f, cy = height / 2.0f;
    int best_idx = -1;
    float best_score = 1e9, best_area = 0;
    std::cout << "objects.size(): " << objects.size() << std::endl;
    for (size_t i = 0; i < objects.size(); ++i) {
        float image_area = width * height;
        float object_area = objects[i].rect.width * objects[i].rect.height;
        float area_ratio = object_area / image_area;
        if (area_ratio > max_person_area_ratio) continue;
        float obj_cx = objects[i].rect.x + objects[i].rect.width / 2.0f;
        float obj_cy = objects[i].rect.y + objects[i].rect.height / 2.0f;
        float dist2center = (obj_cx - cx) * (obj_cx - cx) + (obj_cy - cy) * (obj_cy - cy);
        float area = objects[i].rect.width * objects[i].rect.height;
        float score = dist2center - area * 0.01f;
        if (score < best_score || (fabs(score - best_score) < 1e-3 && area > best_area)) {
            best_score = score;
            best_area = area;
            best_idx = i;
        }
    }
    
    // 4. 对主目标做姿态估计
    if (best_idx < 0) return image; // 没有主目标
    
    const Object* obj_ptr = &objects[best_idx];
    std::vector<keypoint> points;
    pose_api.detect_pose(image, *obj_ptr, points);
    
    if (points.empty()) return image; // 姿态估计失败

    // 5. 可视化（骨架、关键点、角度等，仿照image_demo_mat）
    const int num_joints = 18;
    int skele_index[][2] = {
        {0, 1}, {0, 2}, {1, 3}, {2, 4}, {0, 5}, {0, 6}, {5, 6}, {5, 7}, {7, 9},
        {6, 8}, {8, 10}, {11, 12}, {5, 11}, {11, 13}, {13, 15}, {6, 12}, {12, 14}, {14, 16}
    };
    int color_index[][3] = {
        {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255},
        {0, 255, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 255, 0},
        {255, 0, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 0, 255}
    };
    // 画检测框
    cv::rectangle(image, objects[best_idx].rect, cv::Scalar(0,255,0), 2);
    
    // 在检测框上添加"BEST OBJ"标签
    std::string best_obj_text = "BEST OBJ";
    int baseLine = 0;
    cv::Size label_size = cv::getTextSize(best_obj_text, cv::FONT_HERSHEY_SIMPLEX, 0.8, 2, &baseLine);
    
    int x = objects[best_idx].rect.x;
    int y = objects[best_idx].rect.y - label_size.height - baseLine;
    if (y < 0)
        y = 0;
    if (x + label_size.width > image.cols)
        x = image.cols - label_size.width;
    
    // 绘制标签背景
    cv::rectangle(image, cv::Rect(cv::Point(x, y), cv::Size(label_size.width, label_size.height + baseLine)), cv::Scalar(0,255,0), -1);
    
    // 绘制标签文字
    cv::putText(image, best_obj_text, cv::Point(x, y + label_size.height), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0,0,0), 2);
    // 画骨架线
    for (int j = 0; j < num_joints; j++) {
        int idx1 = skele_index[j][0];
        int idx2 = skele_index[j][1];
        if (points[idx1].score > 0.35 && points[idx2].score > 0.35) {
            cv::line(image,
                     cv::Point(int(points[idx1].x+0.5f), int(points[idx1].y+0.5f)),
                     cv::Point(int(points[idx2].x+0.5f), int(points[idx2].y+0.5f)),
                     cv::Scalar(color_index[j][0], color_index[j][1], color_index[j][2]), 2);
        }
    }
    // 画关键点
    for (int j = 0; j < num_joints; j++) {
        if (points[j].score > 0.35) {
            cv::Point pt(int(points[j].x+0.5f), int(points[j].y+0.5f));
            cv::circle(image, pt, 3, cv::Scalar(100,255,150), -1);
            cv::putText(image, std::to_string(j), pt + cv::Point(5, -5), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
        }
    }
    // ====== 角度计算与可视化 ======
    std::vector<int> head_indices = {0, 1, 2, 3, 4};
    std::vector<int> trunk_indices = {5, 6, 11, 12};
    cv::Point2f head_gravity(0,0), trunk_gravity(0,0), ankle_center(0,0);
    float sum_x = 0, sum_y = 0, sum_score = 0;
    int valid_head = 0;
    for (int idx : head_indices) {
        if (idx < points.size() && points[idx].score > 0.35) {
            sum_x += points[idx].x * points[idx].score;
            sum_y += points[idx].y * points[idx].score;
            sum_score += points[idx].score;
            valid_head++;
        }
    }
    if (valid_head < 2) {
        cv::putText(image, "Head keypoint low conf, angle invalid", cv::Point(30, 100), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
        return image;
    }
    head_gravity.x = sum_x / sum_score;
    head_gravity.y = sum_y / sum_score;
    sum_x = sum_y = sum_score = 0;
    int valid_trunk = 0;
    for (int idx : trunk_indices) {
        if (idx < points.size() && points[idx].score > 0.35) {
            sum_x += points[idx].x * points[idx].score;
            sum_y += points[idx].y * points[idx].score;
            sum_score += points[idx].score;
            valid_trunk++;
        }
    }
    bool trunk_valid = (valid_trunk >= 2 && sum_score > 0 && std::isfinite(head_gravity.x));
    bool ankle_valid = (points.size() > 16 && points[15].score > 0.35 && points[16].score > 0.35);
    if (!trunk_valid) {
        cv::putText(image, "Trunk keypoint low conf, angle invalid", cv::Point(30, 130), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
    }
    if (!ankle_valid) {
        cv::putText(image, "Ankle keypoint low conf, angle invalid", cv::Point(30, 160), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
    }
    if (trunk_valid) {
        trunk_gravity.x = sum_x / sum_score;
        trunk_gravity.y = sum_y / sum_score;
    } else {
        trunk_gravity.x = trunk_gravity.y = NAN;
    }
    if (ankle_valid) {
        ankle_center.x = (points[15].x + points[16].x) / 2.0f;
        ankle_center.y = (points[15].y + points[16].y) / 2.0f;
    } else {
        ankle_center.x = ankle_center.y = NAN;
    }
    float angleTrunkX = NAN, angleTrunkY = NAN, angleAnkleX = NAN, angleAnkleY = NAN;
    if (trunk_valid) {
        float dx_trunk = trunk_gravity.x - head_gravity.x;
        float dy_trunk = trunk_gravity.y - head_gravity.y;
        angleTrunkX = atan2(dy_trunk, dx_trunk) * 180.0f / CV_PI;
        angleTrunkY = atan2(dx_trunk, dy_trunk) * 180.0f / CV_PI;
    }
    if (ankle_valid) {
        float dx2 = ankle_center.x - head_gravity.x;
        float dy2 = ankle_center.y - head_gravity.y;
        angleAnkleX = atan2(dy2, dx2) * 180.0f / CV_PI;
        angleAnkleY = atan2(dx2, dy2) * 180.0f / CV_PI;
    }
    std::string trunkX_text = "TrunkX: " + std::to_string(angleTrunkX);
    std::string trunkY_text = "TrunkY: " + std::to_string(angleTrunkY);
    std::string ankleX_text = "AnkleX: " + std::to_string(angleAnkleX);
    std::string ankleY_text = "AnkleY: " + std::to_string(angleAnkleY);
    cv::putText(image, trunkX_text, head_gravity + cv::Point2f(0, 0), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
    cv::putText(image, trunkY_text, head_gravity + cv::Point2f(0, 20), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,128,255), 1);
    cv::putText(image, ankleX_text, head_gravity + cv::Point2f(0, 40), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255,0,0), 1);
    cv::putText(image, ankleY_text, head_gravity + cv::Point2f(0, 60), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,255,0), 1);
    if (head_gravity.x > 0 && head_gravity.y > 0 && trunk_gravity.x > 0 && trunk_gravity.y > 0)
        cv::line(image, head_gravity, trunk_gravity, cv::Scalar(0,0,255), 2); // 红色：头-躯干
    if (head_gravity.x > 0 && head_gravity.y > 0 && ankle_center.x > 0 && ankle_center.y > 0)
        cv::line(image, head_gravity, ankle_center, cv::Scalar(0,255,0), 2); // 绿色：头-脚踝
    int axis_len = 80;
    cv::arrowedLine(image, cv::Point(20, 20), cv::Point(20 + axis_len, 20), cv::Scalar(255, 0, 255), 2, cv::LINE_AA, 0, 0.2); // x轴
    cv::arrowedLine(image, cv::Point(20, 20), cv::Point(20, 20 + axis_len), cv::Scalar(0, 255, 255), 2, cv::LINE_AA, 0, 0.2); // y轴
    cv::putText(image, "x", cv::Point(20 + axis_len + 5, 25), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255,0,255), 2);
    cv::putText(image, "y", cv::Point(10, 20 + axis_len + 20), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,255,255), 2);
    int line_axis_len = 60;
    if (std::isfinite(angleTrunkX)) {
        float trunkx_rad = angleTrunkX * CV_PI / 180.0f;
        cv::Point trunkx_end(20 + int(line_axis_len * cos(trunkx_rad)), 20 + int(line_axis_len * sin(trunkx_rad)));
        cv::arrowedLine(image, cv::Point(20, 20), trunkx_end, cv::Scalar(0,0,255), 1, cv::LINE_AA, 0, 0.2);
    }
    if (std::isfinite(angleAnkleX)) {
        float anklex_rad = angleAnkleX * CV_PI / 180.0f;
        cv::Point anklex_end(20 + int(line_axis_len * cos(anklex_rad)), 20 + int(line_axis_len * sin(anklex_rad)));
        cv::arrowedLine(image, cv::Point(20, 20), anklex_end, cv::Scalar(0,255,0), 1, cv::LINE_AA, 0, 0.2);
    }
    return image;
}

cv::Mat all_targets_demo(PoseDetectAPI &pose_api, const cv::Mat &input_image, float detThresh, float keypointScoreThresh)
{
    std::vector<Object> objects;
    std::vector<std::vector<keypoint>> all_points;
    cv::Mat image = input_image.clone();

    pose_api.detect_and_pose(image, objects, all_points, detThresh);

    const int num_joints = 18;
    int skele_index[][2] = {
        {0, 1}, {0, 2}, {1, 3}, {2, 4}, {0, 5}, {0, 6}, {5, 6}, {5, 7}, {7, 9},
        {6, 8}, {8, 10}, {11, 12}, {5, 11}, {11, 13}, {13, 15}, {6, 12}, {12, 14}, {14, 16}
    };
    int color_index[][3] = {
        {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255},
        {0, 255, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 255, 0},
        {255, 0, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 0, 255}
    };

    for (size_t i = 0; i < objects.size(); ++i) {
        // 面积过滤
        float image_area = image.cols * image.rows;
        float object_area = objects[i].rect.width * objects[i].rect.height;
        float area_ratio = object_area / image_area;
        if (area_ratio > 0.8f) continue;

        const auto& points = all_points[i];
        // 画检测框
        cv::rectangle(image, objects[i].rect, cv::Scalar(0,255,0), 2);
        // 画骨架线
        for (int j = 0; j < num_joints; j++) {
            int idx1 = skele_index[j][0];
            int idx2 = skele_index[j][1];
            if (points[idx1].score > keypointScoreThresh && points[idx2].score > keypointScoreThresh) {
                cv::line(image,
                         cv::Point(int(points[idx1].x+0.5f), int(points[idx1].y+0.5f)),
                         cv::Point(int(points[idx2].x+0.5f), int(points[idx2].y+0.5f)),
                         cv::Scalar(color_index[j][0], color_index[j][1], color_index[j][2]), 2);
            }
        }
        // 画关键点
        for (int j = 0; j < num_joints; j++) {
            if (points[j].score > keypointScoreThresh) {
                cv::Point pt(int(points[j].x+0.5f), int(points[j].y+0.5f));
                cv::circle(image, pt, 3, cv::Scalar(100,255,150), -1);
                cv::putText(image, std::to_string(j), pt + cv::Point(5, -5), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
            }
        }
        // ====== 角度计算与可视化 ======
        std::vector<int> head_indices = {0, 1, 2, 3, 4};
        std::vector<int> trunk_indices = {5, 6, 11, 12};
        cv::Point2f head_gravity(0,0), trunk_gravity(0,0), ankle_center(0,0);
        float sum_x = 0, sum_y = 0, sum_score = 0;
        int valid_head = 0;
        for (int idx : head_indices) {
            if (idx < points.size() && points[idx].score > keypointScoreThresh) {
                sum_x += points[idx].x * points[idx].score;
                sum_y += points[idx].y * points[idx].score;
                sum_score += points[idx].score;
                valid_head++;
            }
        }
        if (valid_head < 2) {
            cv::putText(image, "Head keypoint low conf, angle invalid", cv::Point(30, 100 + 80*i), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
            continue;
        }
        head_gravity.x = sum_x / sum_score;
        head_gravity.y = sum_y / sum_score;
        sum_x = sum_y = sum_score = 0;
        int valid_trunk = 0;
        for (int idx : trunk_indices) {
            if (idx < points.size() && points[idx].score > keypointScoreThresh) {
                sum_x += points[idx].x * points[idx].score;
                sum_y += points[idx].y * points[idx].score;
                sum_score += points[idx].score;
                valid_trunk++;
            }
        }
        bool trunk_valid = (valid_trunk >= 2 && sum_score > 0 && std::isfinite(head_gravity.x));
        bool ankle_valid = (points.size() > 16 && points[15].score > keypointScoreThresh && points[16].score > keypointScoreThresh);
        if (!trunk_valid) {
            cv::putText(image, "Trunk keypoint low conf, angle invalid", cv::Point(30, 130 + 80*i), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
        }
        if (!ankle_valid) {
            cv::putText(image, "Ankle keypoint low conf, angle invalid", cv::Point(30, 160 + 80*i), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
        }
        if (trunk_valid) {
            trunk_gravity.x = sum_x / sum_score;
            trunk_gravity.y = sum_y / sum_score;
        } else {
            trunk_gravity.x = trunk_gravity.y = NAN;
        }
        if (ankle_valid) {
            ankle_center.x = (points[15].x + points[16].x) / 2.0f;
            ankle_center.y = (points[15].y + points[16].y) / 2.0f;
        } else {
            ankle_center.x = ankle_center.y = NAN;
        }
        float angleTrunkX = NAN, angleTrunkY = NAN, angleAnkleX = NAN, angleAnkleY = NAN;
        if (trunk_valid) {
            float dx_trunk = trunk_gravity.x - head_gravity.x;
            float dy_trunk = trunk_gravity.y - head_gravity.y;
            angleTrunkX = atan2(dy_trunk, dx_trunk) * 180.0f / CV_PI;
            angleTrunkY = atan2(dx_trunk, dy_trunk) * 180.0f / CV_PI;
        }
        if (ankle_valid) {
            float dx2 = ankle_center.x - head_gravity.x;
            float dy2 = ankle_center.y - head_gravity.y;
            angleAnkleX = atan2(dy2, dx2) * 180.0f / CV_PI;
            angleAnkleY = atan2(dx2, dy2) * 180.0f / CV_PI;
        }
        std::string trunkX_text = "TrunkX: " + std::to_string(angleTrunkX);
        std::string trunkY_text = "TrunkY: " + std::to_string(angleTrunkY);
        std::string ankleX_text = "AnkleX: " + std::to_string(angleAnkleX);
        std::string ankleY_text = "AnkleY: " + std::to_string(angleAnkleY);
        cv::putText(image, trunkX_text, head_gravity + cv::Point2f(0, 0), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
        cv::putText(image, trunkY_text, head_gravity + cv::Point2f(0, 20), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,128,255), 1);
        cv::putText(image, ankleX_text, head_gravity + cv::Point2f(0, 40), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255,0,0), 1);
        cv::putText(image, ankleY_text, head_gravity + cv::Point2f(0, 60), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,255,0), 1);
        if (head_gravity.x > 0 && head_gravity.y > 0 && trunk_gravity.x > 0 && trunk_gravity.y > 0)
            cv::line(image, head_gravity, trunk_gravity, cv::Scalar(0,0,255), 2); // 红色：头-躯干
        if (head_gravity.x > 0 && head_gravity.y > 0 && ankle_center.x > 0 && ankle_center.y > 0)
            cv::line(image, head_gravity, ankle_center, cv::Scalar(0,255,0), 2); // 绿色：头-脚踝
        int axis_len = 80;
        cv::arrowedLine(image, cv::Point(20, 20), cv::Point(20 + axis_len, 20), cv::Scalar(255, 0, 255), 2, cv::LINE_AA, 0, 0.2); // x轴
        cv::arrowedLine(image, cv::Point(20, 20), cv::Point(20, 20 + axis_len), cv::Scalar(0, 255, 255), 2, cv::LINE_AA, 0, 0.2); // y轴
        cv::putText(image, "x", cv::Point(20 + axis_len + 5, 25), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255,0,255), 2);
        cv::putText(image, "y", cv::Point(10, 20 + axis_len + 20), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,255,255), 2);
        int line_axis_len = 60;
        if (std::isfinite(angleTrunkX)) {
            float trunkx_rad = angleTrunkX * CV_PI / 180.0f;
            cv::Point trunkx_end(20 + int(line_axis_len * cos(trunkx_rad)), 20 + int(line_axis_len * sin(trunkx_rad)));
            cv::arrowedLine(image, cv::Point(20, 20), trunkx_end, cv::Scalar(0,0,255), 1, cv::LINE_AA, 0, 0.2);
        }
        if (std::isfinite(angleAnkleX)) {
            float anklex_rad = angleAnkleX * CV_PI / 180.0f;
            cv::Point anklex_end(20 + int(line_axis_len * cos(anklex_rad)), 20 + int(line_axis_len * sin(anklex_rad)));
            cv::arrowedLine(image, cv::Point(20, 20), anklex_end, cv::Scalar(0,255,0), 1, cv::LINE_AA, 0, 0.2);
        }
    }
    return image;
}

// 主目标推理与可视化（带固定标志点）
cv::Mat main_target_demo_with_fixed_point(PoseDetectAPI &pose_api, const cv::Mat &input_image, float detThresh, float keypointScoreThresh, float fixedPointX, float fixedPointY)
{
    static std::vector<Object> last_objects_main_fixed;
    static int lost_count_main_fixed = 0;
    static int max_lost_frames = 10;
    static float max_person_area_ratio = 0.8f;
    
    // 重心跳变检测相关静态变量
    static cv::Point2f last_trunk_gravity(0, 0);
    static cv::Point2f last_head_gravity(0, 0);
    static bool has_last_gravity = false;
    static int frame_count = 0;
    const float gravity_jump_threshold = 50.0f; // 重心跳跃阈值（像素）

    std::vector<Object> objects;
    cv::Mat image = input_image.clone();

    // 1. 检测
    pose_api.detect(image, objects, detThresh);

    // 2. 检测补偿机制
    static int last_object_count_main_fixed = 0;
    if (objects.size() != last_object_count_main_fixed && lost_count_main_fixed < max_lost_frames) {
        // 补偿
        objects = last_objects_main_fixed;
        lost_count_main_fixed++;
        std::cout << "检测补偿(MainTargetFixed): 使用上一帧结果, 丢失计数: " << lost_count_main_fixed << "/" << max_lost_frames << std::endl;
    } else {
        // 用新结果
        last_objects_main_fixed = objects;
        last_object_count_main_fixed = objects.size();
        lost_count_main_fixed = 0;
    }

    // 3. 面积过滤+主目标选择
    int width = image.cols, height = image.rows;
    float cx = width / 2.0f, cy = height / 2.0f;
    int best_idx = -1;
    float best_score = 1e9, best_area = 0;
    //std::cout << "objects.size(): " << objects.size() << std::endl;
    for (size_t i = 0; i < objects.size(); ++i) {
        float image_area = width * height;
        float object_area = objects[i].rect.width * objects[i].rect.height;
        float area_ratio = object_area / image_area;
        if (area_ratio > max_person_area_ratio) continue;
        float obj_cx = objects[i].rect.x + objects[i].rect.width / 2.0f;
        float obj_cy = objects[i].rect.y + objects[i].rect.height / 2.0f;
        float dist2center = (obj_cx - cx) * (obj_cx - cx) + (obj_cy - cy) * (obj_cy - cy);
        float area = objects[i].rect.width * objects[i].rect.height;
        float score = dist2center - area * 0.01f;
        if (score < best_score || (fabs(score - best_score) < 1e-3 && area > best_area)) {
            best_score = score;
            best_area = area;
            best_idx = i;
        }
    }
    
    // 4. 对主目标做姿态估计
    if (best_idx < 0) return image; // 没有主目标
    
    const Object* obj_ptr = &objects[best_idx];
    std::vector<keypoint> points;
    pose_api.detect_pose(image, *obj_ptr, points);
    
    if (points.empty()) return image; // 姿态估计失败

    // ====== 角度计算与可视化（以固定标志点为参考点） ======
    std::vector<int> head_indices = {0, 1, 2, 3, 4};
    std::vector<int> trunk_indices = {5, 6, 11, 12};
    cv::Point2f head_gravity(0,0), trunk_gravity(0,0);
    
    // 头部重心计算
    float sum_x = 0, sum_y = 0, sum_score = 0;
    int valid_head = 0;
    for (int idx : head_indices) {
        if (idx < points.size() && points[idx].score > keypointScoreThresh) {
            sum_x += points[idx].x * points[idx].score;
            sum_y += points[idx].y * points[idx].score;
            sum_score += points[idx].score;
            valid_head++;
        }
    }
    if (valid_head < 2) {
        cv::putText(image, "Head keypoint low conf, angle invalid", cv::Point(30, 100), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
        return image;
    }
    head_gravity.x = sum_x / sum_score;
    head_gravity.y = sum_y / sum_score;
    
    // 躯干重心计算
    sum_x = sum_y = sum_score = 0;
    int valid_trunk = 0;
    for (int idx : trunk_indices) {
        if (idx < points.size() && points[idx].score > keypointScoreThresh) {
            sum_x += points[idx].x * points[idx].score;
            sum_y += points[idx].y * points[idx].score;
            sum_score += points[idx].score;
            valid_trunk++;
        }
    }
    bool trunk_valid = (valid_trunk >= 2 && sum_score > 0 && std::isfinite(head_gravity.x));
    if (!trunk_valid) {
        cv::putText(image, "Trunk keypoint low conf, angle invalid", cv::Point(30, 130), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
    }
    if (trunk_valid) {
        trunk_gravity.x = sum_x / sum_score;
        trunk_gravity.y = sum_y / sum_score;
    } else {
        trunk_gravity.x = trunk_gravity.y = NAN;
    }

    // 重心跳变检测（在角度计算之前）
    frame_count++;
    bool gravity_jump_detected = false;
    std::string jump_info = "";
    
    float trunk_distance = 0.0f, head_distance = 0.0f;
    if (has_last_gravity) {
        // 检查躯干重心跳变
        if (std::isfinite(trunk_gravity.x) && std::isfinite(trunk_gravity.y) && 
            std::isfinite(last_trunk_gravity.x) && std::isfinite(last_trunk_gravity.y)) {
            trunk_distance = std::sqrt(
                std::pow(trunk_gravity.x - last_trunk_gravity.x, 2) + 
                std::pow(trunk_gravity.y - last_trunk_gravity.y, 2)
            );
            if (trunk_distance > gravity_jump_threshold) {
                gravity_jump_detected = true;
                jump_info += "trunk jump: " + std::to_string(trunk_distance) + "px ";
            }
        }
        
        // 检查头部重心跳变
        if (std::isfinite(head_gravity.x) && std::isfinite(head_gravity.y) && 
            std::isfinite(last_head_gravity.x) && std::isfinite(last_head_gravity.y)) {
            head_distance = std::sqrt(
                std::pow(head_gravity.x - last_head_gravity.x, 2) + 
                std::pow(head_gravity.y - last_head_gravity.y, 2)
            );
            if (head_distance > gravity_jump_threshold) {
                gravity_jump_detected = true;
                jump_info += "head jump: " + std::to_string(head_distance) + "px ";
            }
        }
    }
    
    // 重心跳变处理：简化逻辑，obj跳变根据重心跳变更新
    static cv::Point2f last_valid_trunk_gravity(0, 0), last_valid_head_gravity(0, 0);
    static std::vector<keypoint> last_valid_points;
    static Object last_valid_obj;
    static bool has_last_valid_results = false;
    static bool use_previous_frame = false;
    static int consecutive_jump_count = 0; // 连续跳变计数
    static const int max_consecutive_jumps = 10; // 最大连续跳变次数
    
    // 检测到跳变时的处理
    if (gravity_jump_detected) {
        consecutive_jump_count++;
        std::cout << "*** 重心跳变检测到！帧号: " << frame_count << " - " << jump_info << "***" << std::endl;
        std::cout << "连续跳变次数: " << consecutive_jump_count << "/" << max_consecutive_jumps << std::endl;
        
        // 如果连续跳变次数过多，重置计数并接受当前结果
        if (consecutive_jump_count >= max_consecutive_jumps) {
            std::cout << "连续跳变次数过多，接受当前结果" << std::endl;
            consecutive_jump_count = 0;
            use_previous_frame = false;
        } else if (has_last_valid_results) {
            // 使用上一帧结果
            std::cout << "使用上一帧的关键点、object和重心" << std::endl;
            
            // 记录纠正前的坐标
            cv::Point2f original_trunk = trunk_gravity;
            cv::Point2f original_head = head_gravity;
            
            points = last_valid_points;
            // obj跳变根据重心跳变更新
            obj_ptr = &last_valid_obj;
            
            // 跳变纠正：直接使用上一帧的重心，不管当前是否有效
            trunk_gravity = last_valid_trunk_gravity;
            head_gravity = last_valid_head_gravity;
            std::cout << "纠正躯干重心: (" << original_trunk.x << ", " << original_trunk.y << ") -> (" << trunk_gravity.x << ", " << trunk_gravity.y << ")" << std::endl;
            std::cout << "纠正头部重心: (" << original_head.x << ", " << original_head.y << ") -> (" << head_gravity.x << ", " << head_gravity.y << ")" << std::endl;
            use_previous_frame = true;
        } else {
            std::cout << "*** 重心跳变检测到但无上一帧有效结果！帧号: " << frame_count << " - " << jump_info << "***" << std::endl;
            use_previous_frame = false;
        }
    } else {
        // 没有检测到跳变，重置连续跳变计数
        consecutive_jump_count = 0;
        use_previous_frame = false;
    }
    
    // 保存当前有效结果（在跳变处理后）
    if (trunk_valid || valid_head >= 2) {
        // 保存当前帧的原始结果，用于下一帧的跳变检测
        last_valid_points = points;
        last_valid_obj = *obj_ptr;
        if (trunk_valid) {
            last_valid_trunk_gravity = trunk_gravity;
        }
        if (valid_head >= 2) {
            last_valid_head_gravity = head_gravity;
        }
        has_last_valid_results = true;
        std::cout << "保存有效结果 - 躯干有效: " << trunk_valid << " 头部有效: " << (valid_head >= 2) << std::endl;
        if (trunk_valid) {
            std::cout << "  躯干: (" << trunk_gravity.x << ", " << trunk_gravity.y << ")" << std::endl;
        }
        if (valid_head >= 2) {
            std::cout << "  头部: (" << head_gravity.x << ", " << head_gravity.y << ")" << std::endl;
        }
    }

    // 5. 可视化（骨架、关键点、角度等）
    const int num_joints = 18;
    int skele_index[][2] = {
        {0, 1}, {0, 2}, {1, 3}, {2, 4}, {0, 5}, {0, 6}, {5, 6}, {5, 7}, {7, 9},
        {6, 8}, {8, 10}, {11, 12}, {5, 11}, {11, 13}, {13, 15}, {6, 12}, {12, 14}, {14, 16}
    };
    int color_index[][3] = {
        {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255},
        {0, 255, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 255, 0},
        {255, 0, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 0, 255}
    };
    // 画检测框
    const Object& display_obj = use_previous_frame ? last_valid_obj : *obj_ptr;
    cv::rectangle(image, display_obj.rect, cv::Scalar(0,255,0), 2);
    
    // 在检测框上添加"BEST OBJ"标签
    std::string best_obj_text = "BEST OBJ";
    int baseLine = 0;
    cv::Size label_size = cv::getTextSize(best_obj_text, cv::FONT_HERSHEY_SIMPLEX, 0.8, 2, &baseLine);
    
    int x = display_obj.rect.x;
    int y = display_obj.rect.y - label_size.height - baseLine;
    if (y < 0)
        y = 0;
    if (x + label_size.width > image.cols)
        x = image.cols - label_size.width;
    
    // 绘制标签背景
    cv::rectangle(image, cv::Rect(cv::Point(x, y), cv::Size(label_size.width, label_size.height + baseLine)), cv::Scalar(0,255,0), -1);
    
    // 绘制标签文字
    cv::putText(image, best_obj_text, cv::Point(x, y + label_size.height), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0,0,0), 2);
    // 画骨架线
    for (int j = 0; j < num_joints; j++) {
        int idx1 = skele_index[j][0];
        int idx2 = skele_index[j][1];
        if (points[idx1].score > keypointScoreThresh && points[idx2].score > keypointScoreThresh) {
            cv::line(image,
                     cv::Point(int(points[idx1].x+0.5f), int(points[idx1].y+0.5f)),
                     cv::Point(int(points[idx2].x+0.5f), int(points[idx2].y+0.5f)),
                     cv::Scalar(color_index[j][0], color_index[j][1], color_index[j][2]), 2);
        }
    }
    // 画关键点
    for (int j = 0; j < num_joints; j++) {
        if (points[j].score > keypointScoreThresh) {
            cv::Point pt(int(points[j].x+0.5f), int(points[j].y+0.5f));
            cv::circle(image, pt, 3, cv::Scalar(100,255,150), -1);
            cv::putText(image, std::to_string(j), pt + cv::Point(5, -5), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
        }
    }
    
    // 角度计算（以固定标志点为参考点）
    float angleTrunkX = NAN, angleTrunkY = NAN, angleHeadX = NAN, angleHeadY = NAN;
    
    if (trunk_valid) {
        float dx_trunk = trunk_gravity.x - fixedPointX;
        float dy_trunk = trunk_gravity.y - fixedPointY;
        angleTrunkX = atan2(dy_trunk, dx_trunk) * 180.0f / CV_PI;
        angleTrunkY = atan2(dx_trunk, dy_trunk) * 180.0f / CV_PI;
    }
    
    if (valid_head >= 2 && std::isfinite(head_gravity.x)) {
        float dx_head = head_gravity.x - fixedPointX;
        float dy_head = head_gravity.y - fixedPointY;
        angleHeadX = atan2(dy_head, dx_head) * 180.0f / CV_PI;
        angleHeadY = atan2(dx_head, dy_head) * 180.0f / CV_PI;
    }

    // 显示角度信息
    std::string trunkX_text = "Fixed-TrunkX: " + std::to_string(angleTrunkX);
    std::string trunkY_text = "Fixed-TrunkY: " + std::to_string(angleTrunkY);
    std::string headX_text = "Fixed-HeadX: " + std::to_string(angleHeadX);
    std::string headY_text = "Fixed-HeadY: " + std::to_string(angleHeadY);
    cv::putText(image, trunkX_text, head_gravity + cv::Point2f(0, 0), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
    cv::putText(image, trunkY_text, head_gravity + cv::Point2f(0, 20), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,128,255), 1);
    cv::putText(image, headX_text, head_gravity + cv::Point2f(0, 40), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255,0,0), 1);
    cv::putText(image, headY_text, head_gravity + cv::Point2f(0, 60), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,255,0), 1);

    // 显示固定标志点
    cv::circle(image, cv::Point(fixedPointX, fixedPointY), 8, cv::Scalar(255,255,0), -1); // 黄色圆点
    cv::putText(image, "Fixed Point", cv::Point(fixedPointX + 10, fixedPointY - 10), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255,255,0), 2);

    // 画连线（从固定点到重心）
    if (head_gravity.x > 0 && head_gravity.y > 0) {
        cv::line(image, cv::Point(fixedPointX, fixedPointY), head_gravity, cv::Scalar(255,0,255), 5); // 紫色：固定点-头部
    }
    if (trunk_gravity.x > 0 && trunk_gravity.y > 0) {
        cv::line(image, cv::Point(fixedPointX, fixedPointY), trunk_gravity, cv::Scalar(0,255,255), 5); // 青色：固定点-躯干
    }

    // 画十字形坐标系，并标注象限
    int img_w = image.cols;
    int img_h = image.rows;
    // 坐标原点为图像宽度中心，高度60像素处
    cv::Point origin(img_w / 2, 60);
    // x轴长度为图像宽度的3/4
    int axis_len_x = int(img_w * 0.75f / 2); // 单边长度
    int axis_len_y = 80; // y轴长度不变

    // 横向线（x轴，左右延伸）——这就是x轴的箭头
    cv::arrowedLine(image, cv::Point(origin.x - axis_len_x, origin.y), cv::Point(origin.x + axis_len_x, origin.y), cv::Scalar(255, 0, 255), 2, cv::LINE_AA, 0, 0.1);
    // 纵向线（y轴，上下延伸）——这就是y轴的箭头
    cv::arrowedLine(image, cv::Point(origin.x, origin.y - axis_len_y), cv::Point(origin.x, origin.y + axis_len_y), cv::Scalar(0, 255, 255), 2, cv::LINE_AA, 0, 0.2);

    // x轴和y轴标记
    cv::putText(image, "x", cv::Point(origin.x + axis_len_x + 8, origin.y - 5), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255,0,255), 2);
    cv::putText(image, "-x", cv::Point(origin.x - axis_len_x - 30, origin.y - 5), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255,0,255), 2);
    cv::putText(image, "y", cv::Point(origin.x + 5, origin.y - axis_len_y - 10), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,255,255), 2);
    cv::putText(image, "-y", cv::Point(origin.x + 5, origin.y + axis_len_y + 25), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,255,255), 2);

    // 象限标记
    cv::putText(image, "I", cv::Point(origin.x + axis_len_x/2, origin.y - axis_len_y/2), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0,200,0), 2);
    cv::putText(image, "II", cv::Point(origin.x - axis_len_x/2 - 25, origin.y - axis_len_y/2), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0,200,0), 2);
    cv::putText(image, "III", cv::Point(origin.x - axis_len_x/2 - 30, origin.y + axis_len_y/2 + 10), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0,200,0), 2);
    cv::putText(image, "IV", cv::Point(origin.x + axis_len_x/2, origin.y + axis_len_y/2 + 10), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0,200,0), 2);

    // 画角度指示线（起点随着头部与中心点x差值移动）
    int line_axis_len = 60;
    float x_offset = 0.0f;
    if (head_gravity.x > 0) {
        x_offset = head_gravity.x - fixedPointX;
    }
    cv::Point angle_start(origin.x + int(x_offset), origin.y);

    if (std::isfinite(angleTrunkX)) {
        float trunkx_rad = angleTrunkX * CV_PI / 180.0f;
        cv::Point trunkx_end(angle_start.x + int(line_axis_len * cos(trunkx_rad)), angle_start.y + int(line_axis_len * sin(trunkx_rad)));
        cv::arrowedLine(image, angle_start, trunkx_end, cv::Scalar(0,0,255), 1, cv::LINE_AA, 0, 0.2);
    }
    if (std::isfinite(angleHeadX)) {
        float headx_rad = angleHeadX * CV_PI / 180.0f;
        cv::Point headx_end(angle_start.x + int(line_axis_len * cos(headx_rad)), angle_start.y + int(line_axis_len * sin(headx_rad)));
        cv::arrowedLine(image, angle_start, headx_end, cv::Scalar(255,0,0), 1, cv::LINE_AA, 0, 0.2);
    }
    // 保存当前重心用于下次检测
    last_trunk_gravity = trunk_gravity;
    last_head_gravity = head_gravity;
    has_last_gravity = true;
    
    // 在图像上显示跳变警告（如果检测到跳变）
    if (gravity_jump_detected) {
        cv::putText(image, "GRAVITY JUMP DETECTED!", cv::Point(50, 200), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0,0,255), 3);
        cv::putText(image, "Frame: " + std::to_string(frame_count), cv::Point(50, 240), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0,0,255), 2);
        cv::putText(image, jump_info, cv::Point(50, 270), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,0,255), 2);
        if (use_previous_frame) {
            cv::putText(image, "Using Previous Frame Results", cv::Point(50, 300), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,0,255), 2);
        } else {
            cv::putText(image, "Using Current Frame Results", cv::Point(50, 300), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,255,0), 2);
        }
    }
    
    // 显示距离信息
    if (has_last_gravity) {
        std::string trunk_dist_text = "Trunk Distance: " + std::to_string(trunk_distance) + "px";
        std::string head_dist_text = "Head Distance: " + std::to_string(head_distance) + "px";
        cv::putText(image, trunk_dist_text, cv::Point(50, 350), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,255,255), 2);
        cv::putText(image, head_dist_text, cv::Point(50, 380), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255,0,255), 2);
        
        // 显示阈值信息
        std::string threshold_text = "Threshold: " + std::to_string(gravity_jump_threshold) + "px";
        cv::putText(image, threshold_text, cv::Point(50, 410), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(128,128,128), 2);
        
        // 显示纠正状态
        std::string correction_status = use_previous_frame ? "CORRECTED" : "NOT CORRECTED";
        cv::Scalar correction_color = use_previous_frame ? cv::Scalar(0,255,0) : cv::Scalar(0,0,255);
        cv::putText(image, correction_status, cv::Point(50, 440), cv::FONT_HERSHEY_SIMPLEX, 0.8, correction_color, 2);
        
        // 显示纠正详情
        if (use_previous_frame) {
            std::string correction_detail = "Using Previous Frame";
            cv::putText(image, correction_detail, cv::Point(50, 470), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,255,0), 2);
            
            // 显示纠正的跳变距离
            std::string jump_corrected_text = "Jump Corrected: T=" + std::to_string(int(trunk_distance)) + " H=" + std::to_string(int(head_distance));
            cv::putText(image, jump_corrected_text, cv::Point(50, 560), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,255,0), 2);
        }
        
        // 显示有效状态
        std::string valid_status = "Trunk: " + std::string(trunk_valid ? "OK" : "INVALID") + " Head: " + std::string((valid_head >= 2) ? "OK" : "INVALID");
        cv::putText(image, valid_status, cv::Point(50, 500), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255,255,0), 2);
        
        // 显示连续跳变信息
        std::string jump_count_text = "Consecutive Jumps: " + std::to_string(consecutive_jump_count) + "/" + std::to_string(max_consecutive_jumps);
        cv::Scalar jump_count_color = (consecutive_jump_count >= max_consecutive_jumps) ? cv::Scalar(0,255,0) : cv::Scalar(255,255,0);
        cv::putText(image, jump_count_text, cv::Point(50, 530), cv::FONT_HERSHEY_SIMPLEX, 0.6, jump_count_color, 2);
        

    }
    
    // 保存当前重心用于下次检测
    last_trunk_gravity = trunk_gravity;
    last_head_gravity = head_gravity;
    has_last_gravity = true;
    
    // 输出角度信息和重心跳变检测结果
    std::cout << "Frame " << frame_count << " - Fixed Point: (" << fixedPointX << ", " << fixedPointY << ")" << std::endl;
    std::cout << "angleTrunkX: " << angleTrunkX << " angleTrunkY: " << angleTrunkY << " angleHeadX: " << angleHeadX << " angleHeadY: " << angleHeadY << std::endl;
    std::cout << "躯干重心: (" << trunk_gravity.x << ", " << trunk_gravity.y << ") 头部重心: (" << head_gravity.x << ", " << head_gravity.y << ")" << std::endl;
    
    return image;
}

// 新增：跟踪演示函数
cv::Mat track_demo(PoseDetectAPI &pose_api, const cv::Mat &input_image, float detThresh = 0.35f)
{
    cv::Mat result = input_image.clone();
    
    std::vector<Object> objects;
    std::vector<STrack> tracked_objects;
    
    // 调用检测和跟踪
    pose_api.detect_and_track(input_image, objects, tracked_objects, detThresh);
    
    // 统计跟踪状态
    int tracked_count = 0;
    int lost_count = 0;
    int new_count = 0;
    
    // 绘制跟踪结果
    for (const auto& track : tracked_objects) {
        if (track.state == TrackState::Tracked) {
            tracked_count++;
            // 获取边界框
            cv::Rect_<float> rect(track.tlbr[0], track.tlbr[1], 
                                 track.tlbr[2] - track.tlbr[0], 
                                 track.tlbr[3] - track.tlbr[1]);
            
            // 转换为整数坐标
            cv::Rect rect_int(static_cast<int>(rect.x), static_cast<int>(rect.y),
                             static_cast<int>(rect.width), static_cast<int>(rect.height));
            
            // 绘制边界框
            cv::Scalar color = cv::Scalar(0, 255, 0); // 绿色
            cv::rectangle(result, rect_int, color, 2);
            
            // 绘制跟踪ID
            std::string track_id_text = "ID: " + std::to_string(track.track_id);
            cv::putText(result, track_id_text, 
                       cv::Point(rect_int.x, rect_int.y - 10),
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 2);
            
            // 绘制置信度
            std::string score_text = "Score: " + std::to_string(track.score).substr(0, 4);
            cv::putText(result, score_text, 
                       cv::Point(rect_int.x, rect_int.y + rect_int.height + 20),
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 2);
        } else if (track.state == TrackState::Lost) {
            lost_count++;
            // 绘制丢失目标的边界框（红色）
            cv::Rect_<float> rect(track.tlbr[0], track.tlbr[1], 
                                 track.tlbr[2] - track.tlbr[0], 
                                 track.tlbr[3] - track.tlbr[1]);
            cv::Rect rect_int(static_cast<int>(rect.x), static_cast<int>(rect.y),
                             static_cast<int>(rect.width), static_cast<int>(rect.height));
            cv::Scalar color = cv::Scalar(0, 0, 255); // 红色
            cv::rectangle(result, rect_int, color, 1);
            std::string lost_text = "Lost ID: " + std::to_string(track.track_id);
            cv::putText(result, lost_text, 
                       cv::Point(rect_int.x, rect_int.y - 10),
                       cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);
        } else if (track.state == TrackState::New) {
            new_count++;
        }
    }
    
    // 绘制统计信息
    std::string stats_text = "Tracked: " + std::to_string(tracked_count) + 
                            " Lost: " + std::to_string(lost_count) + 
                            " New: " + std::to_string(new_count);
    cv::putText(result, stats_text, cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
    
    // 添加跨帧关联信息
    std::string association_text = "Cross-frame Association: Enabled";
    cv::putText(result, association_text, cv::Point(10, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 2);
    
    return result;
}

// 多目标推理与可视化（带检测补偿和面积排序）
cv::Mat multi_target_demo(PoseDetectAPI &pose_api, const cv::Mat &input_image, float detThresh, float keypointScoreThresh, int topN = -1, int selectedTarget = -1, bool useAreaSort = false, float cx = 0, float cy = 0)
{
    static std::vector<Object> last_objects_multi;
    static int lost_count_multi = 0;
    static int max_lost_frames = 10;
    static float max_person_area_ratio = 0.8f;
    
    std::vector<Object> objects;
    cv::Mat image = input_image.clone();

    // 1. 检测
    pose_api.detect(image, objects, detThresh);

    // 2. 检测补偿机制
    static int last_object_count_multi = 0;
    if (objects.size() != last_object_count_multi && lost_count_multi < max_lost_frames) {
        // 补偿
        objects = last_objects_multi;
        lost_count_multi++;
        std::cout << "检测补偿(MultiTarget): 使用上一帧结果, 丢失计数: " << lost_count_multi << "/" << max_lost_frames << std::endl;
    } else {
        // 用新结果
        last_objects_multi = objects;
        last_object_count_multi = objects.size();
        lost_count_multi = 0;
    }

    // 3. 面积过滤和排序（支持两种排序方法）
    int width = image.cols, height = image.rows;
    //float cx = width / 2.0f, cy = height / 2.0f;
    std::vector<std::pair<int, float>> valid_objects; // <索引, 评分/面积>
    
    for (size_t i = 0; i < objects.size(); ++i) {
        float image_area = width * height;
        float object_area = objects[i].rect.width * objects[i].rect.height;
        float area_ratio = object_area / image_area;
        
        if (area_ratio > max_person_area_ratio) continue;
        
        if (useAreaSort) {
            // 面积排序：按面积降序
            valid_objects.push_back({static_cast<int>(i), object_area});
        } else {
            // 综合评分排序：距离中心近且面积大的优先
            float obj_cx = objects[i].rect.x + objects[i].rect.width / 2.0f;
            float obj_cy = objects[i].rect.y + objects[i].rect.height / 2.0f;
            float dist2center = (obj_cx - cx) * (obj_cx - cx) + (obj_cy - cy) * (obj_cy - cy);
            float score = dist2center - object_area * 0.01f;
            valid_objects.push_back({static_cast<int>(i), score});
        }
    }
    
    // 根据排序方法选择排序规则
    if (useAreaSort) {
        // 按面积降序排序（面积大的优先）
        std::sort(valid_objects.begin(), valid_objects.end(), 
                  [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
                      return a.second > b.second;
                  });
    } else {
        // 按综合评分升序排序（评分越低越好）
        std::sort(valid_objects.begin(), valid_objects.end(), 
                  [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
                      return a.second < b.second;
                  });
    }
    
    // 选择目标数量：如果topN为-1，则选择所有有效目标
    int selected_count;
    if (topN == -1) {
        selected_count = static_cast<int>(valid_objects.size());
    } else {
        selected_count = std::min(topN, static_cast<int>(valid_objects.size()));
    }
    
    std::vector<int> selected_indices;
    for (int i = 0; i < selected_count; ++i) {
        selected_indices.push_back(valid_objects[i].first);
    }
    
    std::string selection_info = (topN == -1) ? "全部" : std::to_string(selected_count);
    std::string sort_method_info = useAreaSort ? "面积排序" : "综合评分排序";
    std::cout << "检测到 " << objects.size() << " 个目标，有效目标 " << valid_objects.size() 
              << " 个，选择 " << selection_info << " 个目标，排序方法: " << sort_method_info << std::endl;
    
    // 检查selectedTarget是否超出范围
    if (selectedTarget >= 0 && selectedTarget >= selected_count) {
        std::cout << "警告: selectedTarget (" << selectedTarget << ") 超出目标数量范围 (0-" << (selected_count-1) << ")，将不进行姿态检测" << std::endl;
    }

    // 4. 对选中的目标进行姿态估计（根据selectedTarget参数决定）
    std::vector<std::vector<keypoint>> all_points;
    std::vector<Object> selected_objects;
    std::vector<bool> pose_detected; // 标记哪些目标进行了姿态检测
    
    for (size_t i = 0; i < selected_indices.size(); ++i) {
        int idx = selected_indices[i];
        const Object& obj = objects[idx];
        selected_objects.push_back(obj);
        
        // 判断是否需要对当前目标进行姿态检测
        bool should_detect_pose = (selectedTarget == -1) || (static_cast<int>(i) == selectedTarget);
        
        std::vector<keypoint> points;
        if (should_detect_pose) {
            pose_api.detect_pose(image, obj, points);
            std::cout << "对目标 " << i + 1 << " (索引 " << idx << ") 进行姿态检测" << std::endl;
        } else {
            if (selectedTarget >= 0 && selectedTarget >= selected_count) {
                std::cout << "跳过目标 " << i + 1 << " (索引 " << idx << ") 的姿态检测 (selectedTarget超出范围)" << std::endl;
            } else {
                std::cout << "跳过目标 " << i + 1 << " (索引 " << idx << ") 的姿态检测" << std::endl;
            }
        }
        all_points.push_back(points);
        pose_detected.push_back(should_detect_pose);
        
        // 找到对应的valid_objects索引
        int valid_idx = -1;
        for (size_t v = 0; v < valid_objects.size(); ++v) {
            if (valid_objects[v].first == idx) {
                valid_idx = v;
                break;
            }
        }
        
        float object_area = obj.rect.width * obj.rect.height;
        std::string pose_status = should_detect_pose ? "已检测" : "未检测";
        std::string sort_value_name = useAreaSort ? "面积" : "综合评分";
        std::cout << "目标 " << idx << " " << sort_value_name << ": " << valid_objects[valid_idx].second 
                  << " 面积: " << object_area 
                  << " 关键点数量: " << points.size() 
                  << " 姿态检测: " << pose_status << std::endl;
    }

    // 5. 可视化
    const int num_joints = 18;
    int skele_index[][2] = {
        {0, 1}, {0, 2}, {1, 3}, {2, 4}, {0, 5}, {0, 6}, {5, 6}, {5, 7}, {7, 9},
        {6, 8}, {8, 10}, {11, 12}, {5, 11}, {11, 13}, {13, 15}, {6, 12}, {12, 14}, {14, 16}
    };
    int color_index[][3] = {
        {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 0, 255},
        {0, 255, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 255, 0},
        {255, 0, 0}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}, {0, 0, 255}, {0, 0, 255}
    };
    
    // 为每个目标分配不同的颜色
    cv::Scalar target_colors[] = {
        cv::Scalar(0, 255, 0),   // 绿色
        cv::Scalar(255, 0, 0),   // 蓝色
        cv::Scalar(0, 0, 255),   // 红色
        cv::Scalar(255, 255, 0), // 青色
        cv::Scalar(255, 0, 255), // 紫色
        cv::Scalar(0, 255, 255), // 黄色
        cv::Scalar(128, 0, 128), // 深紫色
        cv::Scalar(0, 128, 128), // 深青色
        cv::Scalar(128, 128, 0), // 橄榄色
        cv::Scalar(255, 128, 0)  // 橙色
    };
    
    for (size_t target_idx = 0; target_idx < selected_objects.size(); ++target_idx) {
        const Object& obj = selected_objects[target_idx];
        const std::vector<keypoint>& points = all_points[target_idx];
        bool pose_detected_for_this_target = pose_detected[target_idx];
        
        // 画检测框
        cv::Scalar box_color = target_colors[target_idx % 10];
        cv::rectangle(image, obj.rect, box_color, 2);
        
        // 在检测框上添加目标标签
        std::string target_text = "TARGET " + std::to_string(target_idx + 1);
        if (!pose_detected_for_this_target) {
            target_text += " (NO POSE)";
        }
        int baseLine = 0;
        cv::Size label_size = cv::getTextSize(target_text, cv::FONT_HERSHEY_SIMPLEX, 0.8, 2, &baseLine);
        
        int x = obj.rect.x;
        int y = obj.rect.y - label_size.height - baseLine;
        if (y < 0) y = 0;
        if (x + label_size.width > image.cols) x = image.cols - label_size.width;
        
        // 绘制标签背景
        cv::rectangle(image, cv::Rect(cv::Point(x, y), cv::Size(label_size.width, label_size.height + baseLine)), box_color, -1);
        
        // 绘制标签文字
        cv::putText(image, target_text, cv::Point(x, y + label_size.height), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0,0,0), 2);
        
        // 只对进行了姿态检测的目标绘制骨架线和关键点
        if (pose_detected_for_this_target) {
            // 画骨架线
            for (int j = 0; j < num_joints; j++) {
                int idx1 = skele_index[j][0];
                int idx2 = skele_index[j][1];
                if (idx1 < points.size() && idx2 < points.size() && 
                    points[idx1].score > keypointScoreThresh && points[idx2].score > keypointScoreThresh) {
                    cv::line(image,
                             cv::Point(int(points[idx1].x+0.5f), int(points[idx1].y+0.5f)),
                             cv::Point(int(points[idx2].x+0.5f), int(points[idx2].y+0.5f)),
                             box_color, 2);
                }
            }
            
            // 画关键点
            for (int j = 0; j < points.size() && j < num_joints; j++) {
                if (points[j].score > keypointScoreThresh) {
                    cv::Point pt(int(points[j].x+0.5f), int(points[j].y+0.5f));
                    cv::circle(image, pt, 3, cv::Scalar(100,255,150), -1);
                    cv::putText(image, std::to_string(j), pt + cv::Point(5, -5), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
                }
            }
        }
        
        // 显示目标信息
        float object_area = obj.rect.width * obj.rect.height;
        std::string pose_status = pose_detected_for_this_target ? "is detected " : "not detected";
        std::string sort_value_name = useAreaSort ? "Area" : "Score";
        std::string info_text = "Target " + std::to_string(target_idx + 1) + " - " + sort_value_name + ": " + 
                               std::to_string(int(valid_objects[target_idx].second)) + 
                               " - Area: " + std::to_string(int(object_area)) + 
                               " - Points: " + std::to_string(points.size()) +
                               " - Pose: " + pose_status;
        cv::putText(image, info_text, cv::Point(30, 50 + target_idx * 30), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2);
    }
    
    // 显示总体信息
    std::string selected_target_info = (selectedTarget == -1) ? "ALL" : std::to_string(selectedTarget);
    std::string sort_method = useAreaSort ? "Area Sort" : "Score Sort";
    std::string total_info = "Total Objects: " + std::to_string(objects.size()) + 
                            " | Valid: " + std::to_string(valid_objects.size()) + 
                            " | Selected: " + std::to_string(selected_count) + 
                            " | TopN: " + std::to_string(topN) +
                            " | Sort: " + sort_method +
                            " | Pose Target: " + selected_target_info;
    cv::putText(image, total_info, cv::Point(30, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255,255,255), 2);
    
    // 显示补偿状态
    if (lost_count_multi > 0) {
        std::string compensation_info = "Compensation Active: " + std::to_string(lost_count_multi) + "/" + std::to_string(max_lost_frames);
        cv::putText(image, compensation_info, cv::Point(30, image.rows - 60), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,255,255), 2);
    }
    
    // 显示selectedTarget超出范围的警告
    if (selectedTarget >= 0 && selectedTarget >= selected_count) {
        std::string warning_text = "WARNING: selectedTarget (" + std::to_string(selectedTarget) + 
                                 ") exceeds target count (" + std::to_string(selected_count) + ")";
        cv::putText(image, warning_text, cv::Point(30, image.rows - 30), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,0,255), 2);
    }
    
    return image;
}

int main(int argc, char **argv)
{
    if (argc != 3 && argc != 4)
    {
        fprintf(stderr, "usage: %s [mode] [path] [output_path]. \n For webcam mode=0, path is cam id; \n For image demo, mode=1, path=xxx/xxx/*.jpg;\n For video demo, mode=2, path=input_video.mp4, output_path=output_video.mp4\n", argv[0]);
        return -1;
    }
    PoseDetectAPI pose_api;
    pose_api.set_use_gpu(true);
    pose_api.init("../models/person-det-nano.param", "../models/person-det-nano.bin", 
                    "../models/person-pose-t.param", "../models/person-pose-t.bin");
    
    // 设置跟踪参数（可选）
    //pose_api.set_track_buffer(70);  // 增加跟踪缓冲区大小
    // pose_api.set_frame_rate(25);    // 设置帧率
    
    // 启用跨帧关联（可选）
    pose_api.enable_cross_frame_association(true);
    pose_api.set_association_threshold(0.3f);  // 设置关联阈值
    pose_api.set_max_association_frames(10);    // 设置最大关联帧数
    
    switch (atoi(argv[1]))
    {
        case 0:
        {
            int cam_id = atoi(argv[2]);
            //webcam_demo(pose_api, cam_id);
            break;
        }
        case 1:
        {
            const char *image_path = argv[2];
            int count = 2;
            while(count--)
            {
                image_demo(pose_api, image_path);
            }
            
            break;
        }
        case 2:
        {
            if (argc != 4) {
                fprintf(stderr, "For video demo, mode=2, need 4 parameters: %s 2 input_video.mp4 output_video.mp4\n", argv[0]);
                return -1;
            }
            const char* video_path = argv[2];      // 输入视频路径
            const char* out_video = argv[3];       // 输出视频路径

            cv::VideoCapture cap(video_path);
            if (!cap.isOpened()) {
                std::cerr << "无法打开视频文件: " << video_path << std::endl;
                break;
            }
            int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
            int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
            int fps = static_cast<int>(cap.get(cv::CAP_PROP_FPS));
            if (fps <= 0) fps = 25; // 默认帧率
            cv::VideoWriter writer(out_video, cv::VideoWriter::fourcc('M','J','P','G'), fps, cv::Size(width, height));
            if (!writer.isOpened()) {
                std::cerr << "无法打开输出视频文件: " << out_video << std::endl;
                break;
            }
            cv::Mat frame;
            while (cap.read(frame)) {
                // 假设 image_demo 支持 cv::Mat 输入输出
                cv::Mat result = image_demo_mat(pose_api, frame);
                writer.write(result);
                cv::imshow("result", result);
                if (cv::waitKey(1) == 27) break; // 按ESC退出
            }
            cap.release();
            writer.release();
            cv::destroyAllWindows();
            break;
        }
        case 3:
        {
            if (argc != 4) {
                fprintf(stderr, "For video demo, mode=2, need 4 parameters: %s 2 input_video.mp4 output_video.mp4\n", argv[0]);
                return -1;
            }
            const char* video_path = argv[2];      // 输入视频路径
            const char* out_video = argv[3];       // 输出视频路径

            cv::VideoCapture cap(video_path);
            if (!cap.isOpened()) {
                std::cerr << "无法打开视频文件: " << video_path << std::endl;
                break;
            }
            int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
            int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
            int fps = static_cast<int>(cap.get(cv::CAP_PROP_FPS));
            if (fps <= 0) fps = 25; // 默认帧率
            cv::VideoWriter writer(out_video, cv::VideoWriter::fourcc('M','J','P','G'), fps, cv::Size(width, height));
            if (!writer.isOpened()) {
                std::cerr << "无法打开输出视频文件: " << out_video << std::endl;
                break;
            }
            cv::Mat frame;
            while (cap.read(frame)) {
                // 假设 main_target_demo 支持 cv::Mat 输入输出
                cv::Mat result = main_target_demo(pose_api, frame, 0.25f, 0.35f);
                writer.write(result);
                cv::imshow("result", result);
                if (cv::waitKey(1) == 27) break; // 按ESC退出
            }
            cap.release();
            writer.release();
            cv::destroyAllWindows();
            break;
        }
        case 4:
        {
            if (argc != 4) {
                fprintf(stderr, "For video demo, mode=2, need 4 parameters: %s 2 input_video.mp4 output_video.mp4\n", argv[0]);
                return -1;
            }
            const char* video_path = argv[2];      // 输入视频路径
            const char* out_video = argv[3];       // 输出视频路径

            cv::VideoCapture cap(video_path);
            if (!cap.isOpened()) {
                std::cerr << "无法打开视频文件: " << video_path << std::endl;
                break;
            }
            int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
            int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
            int fps = static_cast<int>(cap.get(cv::CAP_PROP_FPS));
            if (fps <= 0) fps = 25; // 默认帧率
            cv::VideoWriter writer(out_video, cv::VideoWriter::fourcc('M','J','P','G'), fps, cv::Size(width, height));
            if (!writer.isOpened()) {
                std::cerr << "无法打开输出视频文件: " << out_video << std::endl;
                break;
            }
            cv::Mat frame;
            while (cap.read(frame)) {
                // 假设 main_target_demo 支持 cv::Mat 输入输出
                cv::Mat result = all_targets_demo(pose_api, frame, 0.65f, 0.35f);
                writer.write(result);
                cv::imshow("result", result);
                if (cv::waitKey(0) == 27) break; // 按ESC退出
            }
            cap.release();
            writer.release();
            cv::destroyAllWindows();
            break;
        }
        case 5:
        {
            if (argc != 4) {
                fprintf(stderr, "For video demo, mode=2, need 4 parameters: %s 2 input_video.mp4 output_video.mp4\n", argv[0]);
                return -1;
            }
            const char* video_path = argv[2];      // 输入视频路径
            const char* out_video = argv[3];       // 输出视频路径

            cv::VideoCapture cap(video_path);
            if (!cap.isOpened()) {
                std::cerr << "无法打开视频文件: " << video_path << std::endl;
                break;
            }
            int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
            int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
            int fps = static_cast<int>(cap.get(cv::CAP_PROP_FPS));
            if (fps <= 0) fps = 25; // 默认帧率
            cv::VideoWriter writer(out_video, cv::VideoWriter::fourcc('M','J','P','G'), fps, cv::Size(width, height));
            if (!writer.isOpened()) {
                std::cerr << "无法打开输出视频文件: " << out_video << std::endl;
                break;
            }
            cv::Mat frame;
            int count = 0;
            while (cap.read(frame)) {
                count++;
                // 假设 main_target_demo 支持 cv::Mat 输入输出
                float fixedPointX = int(width/2);
                float fixedPointY = int(height);
                cv::Mat result = main_target_demo_with_fixed_point(pose_api, frame, 0.35f, 0.35f, fixedPointX, fixedPointY);
                writer.write(result);
                
                
                cv::imshow("result", result);
                if(count < 900)
                {
                    if (cv::waitKey(2) == 27) break; // 按ESC退出
                }
                else
                {
                    if (cv::waitKey(2) == 27) break; // 按ESC退出
                }
                
            }
            cap.release();
            writer.release();
            cv::destroyAllWindows();
            break;
        }
        case 6:
        {
            if (argc != 4) {
                fprintf(stderr, "For track demo, mode=6, need 4 parameters: %s 6 input_video.mp4 output_video.mp4\n", argv[0]);
                return -1;
            }
            const char* video_path = argv[2];      // 输入视频路径
            const char* out_video = argv[3];       // 输出视频路径

            cv::VideoCapture cap(video_path);
            if (!cap.isOpened()) {
                std::cerr << "无法打开视频文件: " << video_path << std::endl;
                break;
            }
            int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
            int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
            int fps = static_cast<int>(cap.get(cv::CAP_PROP_FPS));
            if (fps <= 0) fps = 25; // 默认帧率
            cv::VideoWriter writer(out_video, cv::VideoWriter::fourcc('M','J','P','G'), fps, cv::Size(width, height));
            if (!writer.isOpened()) {
                std::cerr << "无法打开输出视频文件: " << out_video << std::endl;
                break;
            }
            cv::Mat frame;
            while (cap.read(frame)) {
                // 调用跟踪演示函数
                cv::Mat result = track_demo(pose_api, frame, 0.15f);
                writer.write(result);
                cv::imshow("Track Result", result);
                if (cv::waitKey(1) == 27) break; // 按ESC退出
            }
            cap.release();
            writer.release();
            cv::destroyAllWindows();
            break;
        }
        case 7:
        {
            if (argc != 4) {
                fprintf(stderr, "For multi-target demo, mode=7, need 4 parameters: %s 7 input_video.mp4 output_video.mp4\n", argv[0]);
                return -1;
            }
            const char* video_path = argv[2];      // 输入视频路径
            const char* out_video = argv[3];       // 输出视频路径

            cv::VideoCapture cap(video_path);
            if (!cap.isOpened()) {
                std::cerr << "无法打开视频文件: " << video_path << std::endl;
                break;
            }
            int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
            int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
            int fps = static_cast<int>(cap.get(cv::CAP_PROP_FPS));
            if (fps <= 0) fps = 25; // 默认帧率
            cv::VideoWriter writer(out_video, cv::VideoWriter::fourcc('M','J','P','G'), fps, cv::Size(width, height));
            if (!writer.isOpened()) {
                std::cerr << "无法打开输出视频文件: " << out_video << std::endl;
                break;
            }
           
            while (cap.read(frame)) {

                cv::Mat frame;
                int topN = 2; // 默认检测前2个目标
                int selectedTarget = 1; // 默认对所有目标进行姿态检测，-1表示全部
                bool useAreaSort = false; // 默认使用综合评分排序，true为面积排序
                // 调用多目标演示函数
                float cx = width/2.0f;
                float cy = height/2.0f;
                cv::Mat result = multi_target_demo(pose_api, frame, 0.35f, 0.35f, topN, selectedTarget, useAreaSort, cx, cy);
                writer.write(result);
                cv::imshow("Multi-Target Result", result);
                if (cv::waitKey(2) == 27) break; // 按ESC退出
            }
            cap.release();
            writer.release();
            cv::destroyAllWindows();
            break;
        }
        default:
            fprintf(stderr, "usage: %s [mode] [path]. \n For webcam mode=0, path is cam id; \n For image demo, mode=1, path=xxx/xxx/*.jpg;\n", argv[0]);
            break;
    }
    return 0;
}

