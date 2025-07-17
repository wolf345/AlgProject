#include <math.h>
#include <algorithm>
#include "hand_detect.h"
#ifdef ANDROID_PLATFORM
#include <android/log.h>
#endif
#include <gpu.h>

//模型的参数配置
handDetect::handDetect()
{   
    printf("Creat handDetect Detector...\n");
    //输出节点数
    numOutput = 2;
    //推理线程数
    numThreads = 2;
    //anchor num
    numAnchor = 3;
    //类别数目
    numCategory = 1;
    //NMS阈值
    nmsThresh = 0.25;

    //模型输入尺寸大小
    inputWidth = 352;
    inputHeight = 352;

    //模型输入输出节点名称
    inputName = "input.1";
    outputName1 = "794"; //22x22
    outputName2 = "796"; //11x11

    //打印初始化相关信息
    printf("numThreads:%d\n", numThreads);
    printf("inputWidth:%d inputHeight:%d\n", inputWidth, inputHeight);

    //anchor box w h
    //22.66,31.42, 44.74,51.84, 59.69,88.91, 110.11,109.68, 118.18,220.37, 217.60,270.56
    std::vector<float> bias {22.66,31.42, 44.74,51.84, 59.69,88.91, 110.11,109.68, 118.18,220.37, 217.60,270.56};

    anchor.assign(bias.begin(), bias.end());

    // 默认自动设置为大核
    currentPowerSave = 2;
    //setPowerSave(2);

    
#ifdef ANDROID_PLATFORM
    ncnn::create_gpu_instance();
    __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "vulkan device count = %d", ncnn::get_gpu_count());
#endif
}

handDetect::~handDetect()
{
    printf("Destroy handDetect Detector...\n");
#ifdef ANDROID_PLATFORM
    ncnn::destroy_gpu_instance();
#endif
}

//ncnn 模型加载
int handDetect::loadModel(const char* paramPath, const char* binPath)
{
    printf("Ncnn mode init:\n%s\n%s\n", paramPath, binPath);
    //ncnn::set_cpu_powersave(2);
    
    //net.opt.use_vulkan_compute = true;//设置gpu

    //net.opt.num_threads = 4;
    //net.opt.use_fp16_arithmetic = true;
    net.opt.num_threads = 2;  // <<< 添加这一行
    net.opt.use_vulkan_compute = true; // <<< 如果你想默认开启 GPU
    net.load_param(paramPath);
    net.load_model(binPath);    

    printf("Ncnn model init sucess...\n");

    return 0;
}

void handDetect::setNumThreads(int num_threads) {
    // 根据当前 powersave 模式限制线程数
    // int max_threads = 4;
    // if (currentPowerSave == 2) max_threads = 2; // 大核
    // else if (currentPowerSave == 1) max_threads = 4; // 小核
    //   if (net.opt.use_vulkan_compute) {
    //     max_threads = 2;  // GPU 模式下最多使用 2 个线程
    // }
    // // 限制线程数
    // if (num_threads > max_threads) num_threads = max_threads;
    // if (num_threads < 1) num_threads = 1;
    // numThreads = num_threads;
    // net.opt.num_threads = num_threads;
}

void handDetect::setPowerSave(int powersave) {
    // // 只允许 1（小核）或 2（大核）
    // if (powersave != 1 && powersave != 2) {
    //     printf("只允许设置小核(1)或大核(2)，已自动设置为小核\n");
    //     powersave = 1;
    // }
    // currentPowerSave = powersave;
    // ncnn::set_cpu_powersave(powersave);
    // // 切换核类型时自动调整线程数到最大值
    // setNumThreads(numThreads);
}

void handDetect::setUseGPU(bool use_gpu) {
    //net.opt.use_vulkan_compute = 1;
    //__android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "setUseGPU called: use_gpu=%d, net.opt.use_vulkan_compute=%d", use_gpu, net.opt.use_vulkan_compute);
}

float handDetect::intersection_area(const TargetBox &a, const TargetBox &b)
{
    if (a.x1 > b.x2 || a.x2 < b.x1 || a.y1 > b.y2 || a.y2 < b.y1)
    {
        // no intersection
        return 0.f;
    }

    float inter_width = std::min(a.x2, b.x2) - std::max(a.x1, b.x1);
    float inter_height = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);

    return inter_width * inter_height;
}

bool handDetect::scoreSort(TargetBox a, TargetBox b) 
{ 
    return (a.score > b.score); 
}

//NMS处理
int handDetect::nmsHandle(std::vector<TargetBox> &tmpBoxes, 
                             std::vector<TargetBox> &dstBoxes)
{
    std::vector<int> picked;
    
    // sort(tmpBoxes.begin(), tmpBoxes.end(), scoreSort);
    // for (size_t i = 0; i < tmpBoxes.size(); ++i) {
    //     const TargetBox& box = tmpBoxes[i];
    //     __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "[NMS前] tmpBox[%zu]: x1=%f, y1=%f, x2=%f, y2=%f, score=%f, cate=%d", i, box.x1, box.y1, box.x2, box.y2, box.score, box.cate);
    // }

    for (int i = 0; i < tmpBoxes.size(); i++) {
        int keep = 1;
        for (int j = 0; j < picked.size(); j++) {
            float inter_area = intersection_area(tmpBoxes[i], tmpBoxes[picked[j]]);
            float union_area = tmpBoxes[i].area() + tmpBoxes[picked[j]].area() - inter_area;
            float IoU = inter_area / union_area;
            //__android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "NMS: i=%d, j=%d, IoU=%f, cate_i=%d, cate_j=%d", i, j, IoU, tmpBoxes[i].cate, tmpBoxes[picked[j]].cate);

            if(IoU > nmsThresh && tmpBoxes[i].cate == tmpBoxes[picked[j]].cate) {
                keep = 0;
                break;
            }
        }

        if (keep) {
            picked.push_back(i);
        }
    }
    
    for (int i = 0; i < picked.size(); i++) {
        dstBoxes.push_back(tmpBoxes[picked[i]]);
    }
    // for (size_t i = 0; i < dstBoxes.size(); ++i) {
    //     const TargetBox& box = dstBoxes[i];
    //     __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "[NMS后] dstBox[%zu]: x1=%f, y1=%f, x2=%f, y2=%f, score=%f, cate=%d", i, box.x1, box.y1, box.x2, box.y2, box.score, box.cate);
    // }

    return 0;
}

//检测类别分数处理
int handDetect::getCategory(const float *values, int index, int &category, float &score)
{
    float tmp = 0;
    float objScore  = values[4 * numAnchor + index];

    for (int i = 0; i < numCategory; i++) {
        float clsScore = values[4 * numAnchor + numAnchor + i];
        clsScore *= objScore;

        if(clsScore > tmp) {
            score = clsScore;
            category = i;

            tmp = clsScore;
        }
    }
    
    return 0;
}

//特征图后处理
int handDetect::predHandle(const ncnn::Mat *out, std::vector<TargetBox> &dstBoxes, 
                              const float scaleW, const float scaleH, const float thresh)
{    //do result
    for (int i = 0; i < numOutput; i++) {   
        int stride;
        int outW, outH, outC;

        outH = out[i].c;
        outW = out[i].h;
        outC = out[i].w;

        assert(inputHeight / outH == inputWidth / outW);
        stride = inputHeight / outH;

        for (int h = 0; h < outH; h++) {
            const float* values = out[i].channel(h);

            for (int w = 0; w < outW; w++) {
                for (int b = 0; b < numAnchor; b++) {                    
                    //float objScore = values[4 * numAnchor + b];
                    TargetBox tmpBox;
                    int category = -1;
                    float score = -1;

                    getCategory(values, b, category, score);

                    if (score > thresh) {
                        float bcx, bcy, bw, bh;

                        bcx = ((values[b * 4 + 0] * 2. - 0.5) + w) * stride;
                        bcy = ((values[b * 4 + 1] * 2. - 0.5) + h) * stride;
                        bw = pow((values[b * 4 + 2] * 2.), 2) * anchor[(i * numAnchor * 2) + b * 2 + 0];
                        bh = pow((values[b * 4 + 3] * 2.), 2) * anchor[(i * numAnchor * 2) + b * 2 + 1];
                        
                        tmpBox.x1 = (bcx - 0.5 * bw) * scaleW;
                        tmpBox.y1 = (bcy - 0.5 * bh) * scaleH;
                        tmpBox.x2 = (bcx + 0.5 * bw) * scaleW;
                        tmpBox.y2 = (bcy + 0.5 * bh) * scaleH;
                        tmpBox.score = score;
                        tmpBox.cate = category;

                        // 打印out特征值
                       // __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "out[%d] h=%d w=%d b=%d: v0=%f v1=%f v2=%f v3=%f score=%f cate=%d", i, h, w, b, values[b*4+0], values[b*4+1], values[b*4+2], values[b*4+3], score, category);

                        dstBoxes.push_back(tmpBox);
                    }
                }
                values += outC;
            } 
        } 
    }
    return 0;
}

int handDetect::detection(const cv::Mat srcImg, std::vector<TargetBox> &dstBoxes, const float thresh)
{   
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "detection1");
#endif

    dstBoxes.clear();

    // int count = 0;
    // if(count < 1)
    // {
    //     count++;
    //     cv::imwrite("/data/data/com.leomaster.biubiu/test1.jpg", srcImg);
    //     __android_log_print(ANDROID_LOG_INFO, "HandDetectJNI", "detection test1.jpg 已保存");
    // }
    
    //cv::Mat demo_src = cv::imread("/data/data/com.lp.smsrecord/files/IMG_00008934.jpg");
    float scaleW = (float)srcImg.cols / (float)inputWidth;
    float scaleH = (float)srcImg.rows / (float)inputHeight;
    
    //resize of input image data
    ncnn::Mat inputImg = ncnn::Mat::from_pixels_resize(srcImg.data, ncnn::Mat::PIXEL_BGR,\
                                                       srcImg.cols, srcImg.rows, inputWidth, inputHeight); 

    //Normalization of input image data
    const float mean_vals[3] = {0.f, 0.f, 0.f};
    const float norm_vals[3] = {1/255.f, 1/255.f, 1/255.f};
    inputImg.substract_mean_normalize(mean_vals, norm_vals);  

    //creat extractor
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "detection2");
#endif
    ncnn::Extractor ex = net.create_extractor();
    // ex.set_num_threads(numThreads);
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "detection3");
#endif
    //set input tensor
    ex.input(inputName, inputImg);
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "detection4");
#endif
    //forward
    // ex.set_light_mode(true);
    // ex.set_num_threads(1); // numThreads <= 4
    ncnn::Mat out[2]; 
    out[0] = ncnn::Mat();
    out[1] = ncnn::Mat();
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "use_vulkan_compute=%d", net.opt.use_vulkan_compute);
#endif
    auto start = std::chrono::high_resolution_clock::now();
    // ex.extract(outputName1, out[0]); //22x22
    // ex.extract(outputName2, out[1]); //11x11
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "detection4");
#endif
    //forward
    int ret0 = ex.extract(outputName1, out[0]); //22x22
    int ret1 = ex.extract(outputName2, out[1]); //11x11

    if (ret0 != 0 || ret1 != 0) {
        #ifdef ANDROID_PLATFORM
        __android_log_print(ANDROID_LOG_ERROR, "HandDetectJNI", "Extract failed! ret0=%d, ret1=%d", ret0, ret1);
        #endif
        return -1;
    }

#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "detection5");
#endif
    auto end = std::chrono::high_resolution_clock::now();

    // 计算耗时（毫秒）
    std::chrono::duration<double, std::milli> elapsed = end - start;
    
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "forward cost %.2f ms, ret0=%d, ret1=%d", elapsed.count(), ret0, ret1);
#endif
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "out[0] shape: %d x %d x %d", out[0].w, out[0].h, out[0].c);
#endif
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "out[1] shape: %d x %d x %d", out[1].w, out[1].h, out[1].c);
#endif

    // 打印耗时
    //std::cout << "Forward cost " << elapsed.count() << " ms." << std::endl;

    std::vector<TargetBox> tmpBoxes;
    //特征图后处理
    predHandle(out, tmpBoxes, scaleW, scaleH, thresh);
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "predHandle: tmpBoxes.size=%zu", tmpBoxes.size());
#endif
    // for (size_t i = 0; i < tmpBoxes.size(); ++i) {
    //     const TargetBox& box = tmpBoxes[i];
    //     __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "tmpBox[%zu]: x1=%f, y1=%f, x2=%f, y2=%f, score=%f, cate=%d", i, box.x1, box.y1, box.x2, box.y2, box.score, box.cate);
    // }
    
    //NMS
    nmsHandle(tmpBoxes, dstBoxes);
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "nmsHandle: dstBoxes.size=%zu", dstBoxes.size());
#endif
    // for (size_t i = 0; i < dstBoxes.size(); ++i) {
    //     const TargetBox& box = dstBoxes[i];
    //     __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "Box[%zu]: x1=%f, y1=%f, x2=%f, y2=%f, score=%f, cate=%d", i, box.x1, box.y1, box.x2, box.y2, box.score, box.cate);
    // }
    
    // // 画框并保存
    // cv::Mat visImg = srcImg.clone();
    // for (size_t i = 0; i < dstBoxes.size(); ++i) {
    //     const TargetBox& box = dstBoxes[i];
    //     cv::rectangle(visImg, cv::Point(int(box.x1+0.5f), int(box.y1+0.5f)),
    //                   cv::Point(int(box.x2+0.5f), int(box.y2+0.5f)),
    //                   cv::Scalar(0,255,0), 2);
    //     char label[64];
    //     snprintf(label, sizeof(label), "score:%.2f", box.score);
    //     cv::putText(visImg, label, cv::Point(int(box.x1), int(box.y1)-5),
    //                 cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,255,0), 1);
    // }
    
    // cv::imwrite("/data/data/com.lp.smsrecord/files/hand_detect_result.jpg", visImg);
    // __android_log_print(ANDROID_LOG_DEBUG, "HandDetectJNI", "结果图片已保存: /data/data/com.lp.smsrecord/files/hand_detect_result.jpg");
    
    return 0;
}