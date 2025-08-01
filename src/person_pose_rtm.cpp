#include "person_pose_rtm.h"

#include <iostream>
#include <thread>


static cv::Mat GetAffineTransform(float center_x, float center_y, float scale_width, float scale_height, int output_image_width, int output_image_height, bool inverse = false)
{
	// solve the affine transformation matrix

	// get the three points corresponding to the source picture and the target picture
	cv::Point2f src_point_1;
	src_point_1.x = center_x;
	src_point_1.y = center_y;

	cv::Point2f src_point_2;
	src_point_2.x = center_x;
	src_point_2.y = center_y - scale_width * 0.5;

	cv::Point2f src_point_3;
	src_point_3.x = src_point_2.x - (src_point_1.y - src_point_2.y);
	src_point_3.y = src_point_2.y + (src_point_1.x - src_point_2.x);


	float alphapose_image_center_x = output_image_width / 2;
	float alphapose_image_center_y = output_image_height / 2;

	cv::Point2f dst_point_1;
	dst_point_1.x = alphapose_image_center_x;
	dst_point_1.y = alphapose_image_center_y;

	cv::Point2f dst_point_2;
	dst_point_2.x = alphapose_image_center_x;
	dst_point_2.y = alphapose_image_center_y - output_image_width * 0.5;

	cv::Point2f dst_point_3;
	dst_point_3.x = dst_point_2.x - (dst_point_1.y - dst_point_2.y);
	dst_point_3.y = dst_point_2.y + (dst_point_1.x - dst_point_2.x);


	cv::Point2f srcPoints[3];
	srcPoints[0] = src_point_1;
	srcPoints[1] = src_point_2;
	srcPoints[2] = src_point_3;

	cv::Point2f dstPoints[3];
	dstPoints[0] = dst_point_1;
	dstPoints[1] = dst_point_2;
	dstPoints[2] = dst_point_3;

	// get affine matrix
	cv::Mat affineTransform;
	if (inverse)
	{
		affineTransform = cv::getAffineTransform(dstPoints, srcPoints);
	}
	else
	{
		affineTransform = cv::getAffineTransform(srcPoints, dstPoints);
	}

	return affineTransform;
}

PersonPoseRtm::PersonPoseRtm()
{
	num_threads = 4;
    blob_pool_allocator.set_size_compare_ratio(0.f);
    workspace_pool_allocator.set_size_compare_ratio(0.f);
// #ifdef ANDROID_PLATFORM
//     ncnn::create_gpu_instance();
//     __android_log_print(ANDROID_LOG_INFO, "PersonPoseRtm", "GPU设备数量: %d", ncnn::get_gpu_count());
//     for (int i = 0; i < ncnn::get_gpu_count(); i++) {
//         __android_log_print(ANDROID_LOG_INFO, "PersonPoseRtm", "GPU设备 %d: %s", i, ncnn::get_gpu_info(i).device_name());
//     }
// #endif
}

PersonPoseRtm::~PersonPoseRtm()
{
// #ifdef ANDROID_PLATFORM
//     ncnn::destroy_gpu_instance();
// #endif
}

int PersonPoseRtm::load(const char *parampath, const char *modelpath, const int *target_size, const float *_mean_vals, const float *_norm_vals, bool use_gpu)
{
    personPoseRtmNet.clear();
    // blob_pool_allocator.clear();
    // workspace_pool_allocator.clear();

    ncnn::set_cpu_powersave(2);
    ncnn::set_omp_num_threads(num_threads);

    personPoseRtmNet.opt = ncnn::Option();

// #if NCNN_VULKAN
//     personPoseRtmNet.opt.use_vulkan_compute = use_gpu;
// #ifdef ANDROID_PLATFORM
//     __android_log_print(ANDROID_LOG_INFO, "PersonPoseRtm", "GPU设置: use_gpu=%d, use_vulkan_compute=%d", use_gpu, personPoseRtmNet.opt.use_vulkan_compute);
// #endif
// #else
// #ifdef ANDROID_PLATFORM
//     __android_log_print(ANDROID_LOG_WARN, "PersonPoseRtm", "NCNN_VULKAN未启用，无法使用GPU");
// #endif
// #endif

    personPoseRtmNet.opt.num_threads = num_threads;//ncnn::get_big_cpu_count();

    personPoseRtmNet.load_param(parampath);
    personPoseRtmNet.load_model(modelpath);

    net_w = target_size[0];
    net_h = target_size[1];
    mean_vals[0] = _mean_vals[0];
    mean_vals[1] = _mean_vals[1];
    mean_vals[2] = _mean_vals[2];
    norm_vals[0] = _norm_vals[0];
    norm_vals[1] = _norm_vals[1];
    norm_vals[2] = _norm_vals[2];

    return 0;
}

std::pair<cv::Mat, cv::Mat> PersonPoseRtm::preprocess(const cv::Mat& input_image, const cv::Rect &box){
    std::pair<cv::Mat, cv::Mat> result_pair;

	if (!input_image.data)
	{
		return result_pair;
	}

	// deep copy
	cv::Mat input_mat_copy;
	input_image.copyTo(input_mat_copy);

	// calculate the width, height and center points of the human detection box
	int box_width = box.width;
	int box_height = box.height;
	int box_center_x = box.x + box_width / 2;
	int box_center_y = box.y + box_height / 2;

	float aspect_ratio = (float)net_w / net_h;

	if (box_width > (aspect_ratio * box_height))
	{
		box_height = box_width / aspect_ratio;
	}
	else if (box_width < (aspect_ratio * box_height))
	{
		box_width = box_height * aspect_ratio;
	}

	float scale_image_width = box_width * 1.25;
	float scale_image_height = box_height * 1.25;

	// get the affine matrix
	cv::Mat affine_transform = GetAffineTransform(
		box_center_x,
		box_center_y,
		scale_image_width,
		scale_image_height,
		192,
		256
	);

	cv::Mat affine_transform_reverse = GetAffineTransform(
		box_center_x,
		box_center_y,
		scale_image_width,
		scale_image_height,
		192,
		256,
		true
	);

	// affine transform
	cv::Mat affine_image;
	cv::warpAffine(input_mat_copy, affine_image, affine_transform, cv::Size(192, 256), cv::INTER_LINEAR);
	//cv::imwrite("affine_img.jpg", affine_image);

	result_pair = std::make_pair(affine_image, affine_transform_reverse);

	return result_pair;
}

// 归一化计算函数
static std::vector<float> CalculateNormalizedValues(float* data_start, int data_length) {
    std::vector<float> normalized_values;
    normalized_values.reserve(data_length);
    
    // 找到最大值和最小值
    float min_val = *std::min_element(data_start, data_start + data_length);
    float max_val = *std::max_element(data_start, data_start + data_length);
    
    std::cout << "数据范围: min=" << min_val << ", max=" << max_val << std::endl;
    
    // 避免除零错误
    float range = max_val - min_val;
    if (range < 1e-6f) {
        // 如果所有值都相同，归一化后都为0.5
        for (int i = 0; i < data_length; ++i) {
            normalized_values.push_back(0.5f);
        }
    } else {
        // 计算归一化值 (0-1范围)
        for (int i = 0; i < data_length; ++i) {
            float normalized = (data_start[i] - min_val) / range;
            normalized_values.push_back(normalized);
        }
    }
    
    return normalized_values;
}

void PersonPoseRtm::detect_pose(const cv::Mat &bgr, cv::Rect &bbox, std::vector<keypoint> &points)
{   
	//cv::imwrite("result_person.jpg", bgr);
    int w = bgr.cols;
    int h = bgr.rows;
// #ifdef ANDROID_PLATFORM
// 	std::cout << "input image width: " << w << ", input image height: " << h << std::endl;
	
// 	// 检测GPU使用状态
// 	__android_log_print(ANDROID_LOG_INFO, "PersonPoseRtm", "推理时GPU状态: use_vulkan_compute=%d", personPoseRtmNet.opt.use_vulkan_compute);
// #endif
	
	// 总耗时开始
	int64 total_start = cv::getTickCount();
	
	// 预处理耗时
	int64 preprocess_start = cv::getTickCount();
    std::pair<cv::Mat, cv::Mat> crop_result_pair = preprocess(bgr, bbox); // crop_mat and affine_transform_reverse
    int64 preprocess_end = cv::getTickCount();
    double preprocess_time = (preprocess_end - preprocess_start) * 1000.0 / cv::getTickFrequency();
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_INFO, "PersonPoseRtm", "预处理耗时: %.2f ms", preprocess_time);
#endif

    cv::Mat crop_mat = crop_result_pair.first;
	cv::Mat affine_transform_reverse = crop_result_pair.second;
    // std::cout << crop_mat.size << std::endl;

#ifdef ANDROID_PLATFORM
    std::cout << "net_w: " << net_w << ", net_h: " << net_h << std::endl;
#endif
    ncnn::Mat in = ncnn::Mat::from_pixels(crop_mat.data, ncnn::Mat::PIXEL_BGR, net_w, net_h);

    in.substract_mean_normalize(mean_vals, norm_vals);

    // 推理耗时开始
    int64 inference_start = cv::getTickCount();
    ncnn::Extractor ex = personPoseRtmNet.create_extractor();
    // std::cout << in.c << " " << in.h << " " << in.w << std::endl;
    ex.input("in0", in);

    ncnn::Mat simcc_x, simcc_y;
    ex.extract("out0", simcc_x);
    ex.extract("out1", simcc_y);
    int64 inference_end = cv::getTickCount();
    double inference_time = (inference_end - inference_start) * 1000.0 / cv::getTickFrequency();
#ifdef ANDROID_PLATFORM
    __android_log_print(ANDROID_LOG_INFO, "PersonPoseRtm", "推理耗时: %.2f ms", inference_time);
#endif

	int simcc_x_width = simcc_x.w;
	int simcc_y_height = simcc_y.w;

	float* simcc_x_result = (float*) simcc_x.data;
	float* simcc_y_result = (float*) simcc_y.data;
	
	// 后处理耗时开始
	int64 postprocess_start = cv::getTickCount();

	for (int i = 0; i < num_joints; ++i)
	{
		// // 计算并打印X坐标归一化值
		// float* current_x_start = simcc_x_result + i * simcc_x_width;
		// std::vector<float> normalized_x = CalculateNormalizedValues(current_x_start, simcc_x_width);
		// std::cout << "关键点 " << i << " X坐标归一化值 (前5个): ";
		// for (int j = 0; j < std::min(5, (int)normalized_x.size()); ++j) {
		// 	std::cout << std::fixed << std::setprecision(3) << normalized_x[j] << " ";
		// }
		// std::cout << std::endl;
		
		// // 计算并打印Y坐标归一化值
		// float* current_y_start = simcc_y_result + i * simcc_y_height;
		// std::vector<float> normalized_y = CalculateNormalizedValues(current_y_start, simcc_y_height);
		// std::cout << "关键点 " << i << " Y坐标归一化值 (前5个): ";
		// for (int j = 0; j < std::min(5, (int)normalized_y.size()); ++j) {
		// 	std::cout << std::fixed << std::setprecision(3) << normalized_y[j] << " ";
		// }
		// std::cout << std::endl;
		
		// find the maximum and maximum indexes in the value of each Extend_width length
		auto x_biggest_iter = std::max_element(simcc_x_result + i * simcc_x_width, simcc_x_result + i * simcc_x_width + simcc_x_width);
		//std::cout << "x_biggest_iter: " << *x_biggest_iter << std::endl;
		int max_x_pos = std::distance(simcc_x_result + i * simcc_x_width, x_biggest_iter);
		int pose_x = max_x_pos / 2;
		float score_x = *x_biggest_iter;

		// find the maximum and maximum indexes in the value of each exten_height length
		auto y_biggest_iter = std::max_element(simcc_y_result + i * simcc_y_height, simcc_y_result + i * simcc_y_height + simcc_y_height);
		int max_y_pos = std::distance(simcc_y_result + i * simcc_y_height, y_biggest_iter);
		int pose_y = max_y_pos / 2;
		float score_y = *y_biggest_iter;

		//std::cout << "score_x: " << score_x << ", score_y: " << score_y << std::endl;

		//float score = (score_x + score_y) / 2;
		float score = std::max(score_x, score_y);
		score = std::max(0.0f, std::min(1.0f, score));
		//sscore = 1.0f / (1.0f + exp(-score));

		keypoint temp_point;
		temp_point.x = int(pose_x);
		temp_point.y = int(pose_y);
		temp_point.score = score;
        // std::cout << score << std::endl;
		points.emplace_back(temp_point);
	}

	// anti affine transformation to obtain the coordinates on the original picture
	for (int i = 0; i < points.size(); ++i)
	{
		cv::Mat origin_point_Mat = cv::Mat::ones(3, 1, CV_64FC1);
		origin_point_Mat.at<double>(0, 0) = points[i].x;
		origin_point_Mat.at<double>(1, 0) = points[i].y;
        // std::cout << "[反变换前] point[" << i << "]: x=" << points[i].x << ", y=" << points[i].y << std::endl;
        // std::cout << "origin_point_Mat: " << origin_point_Mat << std::endl;

		cv::Mat temp_result_mat = affine_transform_reverse * origin_point_Mat;
        // std::cout << "affine_transform_reverse: " << affine_transform_reverse << std::endl;
        // std::cout << "temp_result_mat: " << temp_result_mat << std::endl;

		points[i].x = temp_result_mat.at<double>(0, 0);
		points[i].y = temp_result_mat.at<double>(1, 0);
        //std::cout << "[反变换后] point[" << i << "]: x=" << points[i].x << ", y=" << points[i].y << std::endl;
	}

	int64 postprocess_end = cv::getTickCount();
	double postprocess_time = (postprocess_end - postprocess_start) * 1000.0 / cv::getTickFrequency();
#ifdef ANDROID_PLATFORM
	__android_log_print(ANDROID_LOG_INFO, "PersonPoseRtm", "后处理耗时: %.2f ms", postprocess_time);
#endif
  
    // //滤波函数，平滑跳动
	// for (int i = 0; i < num_joints; ++i)
	// {
	// 	double before_y = points[i].y;
	// 	double before_x = points[i].x;
	// 	points[i].y = joint_filters.filters[i].first.filter(points[i].y);
	// 	points[i].x = joint_filters.filters[i].second.filter(points[i].x);
	// 	//std::cout << "[滤波] joint[" << i << "]: before_y=" << before_y << ", after_y=" << points[i].y << ", before_x=" << before_x << ", after_x=" << points[i].x << std::endl;
	// }

	// for (int i = 0; i < points.size(); ++i)
	// {
	// 	std::cout << "point " << i << " score: " << points[i].score << std::endl;
	// }
  
	// 总耗时结束
	int64 total_end = cv::getTickCount();
	double total_time = (total_end - total_start) * 1000.0 / cv::getTickFrequency();
#ifdef ANDROID_PLATFORM
	__android_log_print(ANDROID_LOG_INFO, "PersonPoseRtm", "姿态估计总耗时: %.2f ms (预处理:%.2f + 推理:%.2f + 后处理:%.2f)", 
		total_time, preprocess_time, inference_time, postprocess_time);
#endif

	// cv::circle(orig_with_kps, cv::Point(orig_with_kps.cols/2, orig_with_kps.rows/2), 10, cv::Scalar(0,255,0), -1);
  	// cv::imwrite("test_center.jpg", orig_with_kps);

    // 

	// 检查bbox是否在图像范围内
	// cv::Rect valid_bbox = bbox & cv::Rect(0, 0, bgr.cols, bgr.rows);
	// if (valid_bbox.width > 0 && valid_bbox.height > 0) {
	// 	cv::Mat person_roi = bgr(valid_bbox).clone(); // 裁剪出人体区域
	// 	cv::imwrite("person_crop.jpg", person_roi);   // 保存图片
	// }
}

int PersonPoseRtm::draw(cv::Mat &bgr, std::vector<keypoint> &points)
{
    int skele_index[][2] = {{0, 1}, {0, 2}, {1, 3}, {2, 4}, {0, 5}, {0, 6}, {5, 6}, {5, 7}, {7, 9}, {6, 8}, {8, 10}, {11, 12}, {5, 11}, {11, 13}, {13, 15}, {6, 12}, {12, 14}, {14, 16}};
    int color_index[][3] = {
        {255, 0, 0},
        {0, 0, 255},
        {255, 0, 0},
        {0, 0, 255},
        {255, 0, 0},
        {0, 0, 255},
        {0, 255, 0},
        {255, 0, 0},
        {255, 0, 0},
        {0, 0, 255},
        {0, 0, 255},
        {0, 255, 0},
        {255, 0, 0},
        {255, 0, 0},
        {255, 0, 0},
        {0, 0, 255},
        {0, 0, 255},
        {0, 0, 255},
    };
    // cv::resize(bgr, bgr, cv::Size(192, 192));

    for (int i = 0; i < num_joints; i++)
    {
        if (points[skele_index[i][0]].score > 0.1 && points[skele_index[i][1]].score > 0.1)
            cv::line(bgr, cv::Point(points[skele_index[i][0]].x, points[skele_index[i][0]].y),
                     cv::Point(points[skele_index[i][1]].x, points[skele_index[i][1]].y), cv::Scalar(color_index[i][0], color_index[i][1], color_index[i][2]), 2);
    }
    for (int i = 0; i < num_joints; i++)
    {
        if (points[i].score > 0.1)
            cv::circle(bgr, cv::Point(points[i].x, points[i].y), 3, cv::Scalar(100, 255, 150), -1);
    }
    
    return 0;
}