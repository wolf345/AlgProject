/**
 * @file hand_demo.cpp
 * @brief 手部检测性能 benchmark（未接入 CMake，路径硬编码）
 *
 * 功能：循环 100 次调用 handDetect，统计平均推理耗时
 *
 * 用法：修改源码中的模型路径和图片路径后手动编译运行
 *
 * 注意：仅供开发调试，不适合作为通用测试脚本
 */

#include "hand_detect.h"
#include <chrono>

int main()
{   
    static const char* class_names[] = {
        "hand"
    };
    
    handDetect api;

    api.loadModel("../model/hand_062502_opt.param",
                  "../model/hand_062502_opt.bin");

    cv::Mat cvImg = cv::imread("/home/ubuntu/project/0_rtmpose/project/hand_detecttion/demo_dataset/IMG_00008934.jpg");

    std::vector<TargetBox> boxes;
    int count = 100;
    while(count--)
    {
        boxes.clear();
        // 开始计时
        auto start = std::chrono::high_resolution_clock::now();
        api.detection(cvImg, boxes);
        // 结束计时
        auto end = std::chrono::high_resolution_clock::now();

        // 计算耗时（毫秒）
        std::chrono::duration<double, std::milli> elapsed = end - start;

        // 打印耗时
        std::cout << "Detection cost " << elapsed.count() << " ms." << std::endl;
    }
    

    for (int i = 0; i < boxes.size(); i++) {
        std::cout<<boxes[i].x1<<" "<<boxes[i].y1<<" "<<boxes[i].x2<<" "<<boxes[i].y2
                 <<" "<<boxes[i].score<<" "<<boxes[i].cate<<std::endl;
        
        char text[256];
        sprintf(text, "%s %.1f%%", class_names[boxes[i].cate], boxes[i].score * 100);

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

        cv::putText(cvImg, text, cv::Point(x, y + label_size.height),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0));

        cv::rectangle (cvImg, cv::Point(boxes[i].x1, boxes[i].y1), 
                       cv::Point(boxes[i].x2, boxes[i].y2), cv::Scalar(255, 255, 0), 2, 2, 0);
    }
    
    cv::imwrite("output.png", cvImg);

    return 0;
}
