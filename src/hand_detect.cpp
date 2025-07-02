#include <math.h>
#include <algorithm>
#include "hand_detect.h"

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
    setPowerSave(2);
}

handDetect::~handDetect()
{
    printf("Destroy handDetect Detector...\n");
}

//ncnn 模型加载
int handDetect::loadModel(const char* paramPath, const char* binPath)
{
    printf("Ncnn mode init:\n%s\n%s\n", paramPath, binPath);
    //ncnn::set_cpu_powersave(2);
    
    //net.opt.use_vulkan_compute = true;//设置gpu

    //net.opt.num_threads = 4;
    //net.opt.use_fp16_arithmetic = true;
    net.load_param(paramPath);
    net.load_model(binPath);    

    printf("Ncnn model init sucess...\n");

    return 0;
}

void handDetect::setNumThreads(int num_threads) {
    // 根据当前 powersave 模式限制线程数
    int max_threads = 4;
    if (currentPowerSave == 2) max_threads = 2; // 大核
    else if (currentPowerSave == 1) max_threads = 4; // 小核
    // 限制线程数
    if (num_threads > max_threads) num_threads = max_threads;
    if (num_threads < 1) num_threads = 1;
    numThreads = num_threads;
    net.opt.num_threads = num_threads;
}

void handDetect::setPowerSave(int powersave) {
    // 只允许 1（小核）或 2（大核）
    if (powersave != 1 && powersave != 2) {
        printf("只允许设置小核(1)或大核(2)，已自动设置为小核\n");
        powersave = 1;
    }
    currentPowerSave = powersave;
    ncnn::set_cpu_powersave(powersave);
    // 切换核类型时自动调整线程数到最大值
    setNumThreads(numThreads);
}

void handDetect::setUseGPU(bool use_gpu) {
    net.opt.use_vulkan_compute = use_gpu;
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
    
    sort(tmpBoxes.begin(), tmpBoxes.end(), scoreSort);

    for (int i = 0; i < tmpBoxes.size(); i++) {
        int keep = 1;
        for (int j = 0; j < picked.size(); j++) {
            //交集
            float inter_area = intersection_area(tmpBoxes[i], tmpBoxes[picked[j]]);
            //并集
            float union_area = tmpBoxes[i].area() + tmpBoxes[picked[j]].area() - inter_area;
            float IoU = inter_area / union_area;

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
    dstBoxes.clear();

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
    ncnn::Extractor ex = net.create_extractor();
    // ex.set_num_threads(numThreads);

    //set input tensor
    ex.input(inputName, inputImg);

    //forward
    ncnn::Mat out[2]; 
     auto start = std::chrono::high_resolution_clock::now();
    ex.extract(outputName1, out[0]); //22x22
    ex.extract(outputName2, out[1]); //11x11
    auto end = std::chrono::high_resolution_clock::now();

    // 计算耗时（毫秒）
    std::chrono::duration<double, std::milli> elapsed = end - start;
        

    // 打印耗时
    //std::cout << "Forward cost " << elapsed.count() << " ms." << std::endl;

    std::vector<TargetBox> tmpBoxes;
    //特征图后处理
    predHandle(out, tmpBoxes, scaleW, scaleH, thresh);

    //NMS
    nmsHandle(tmpBoxes, dstBoxes);
    
    return 0;
}