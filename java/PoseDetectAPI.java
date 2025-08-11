package com.example.posedetect;

public class PoseDetectAPI {
    static {
        System.loadLibrary("pose_detector_api");
    }
    private long nativePtr;

    public PoseDetectAPI() {
        nativePtr = nativeCreate();
    }
    
    public void release() {
        nativeDestroy(nativePtr);
        nativePtr = 0;
    }
    
    public boolean init(String detParam, String detBin, String poseParam, String poseBin) {
        return nativeInit(nativePtr, detParam, detBin, poseParam, poseBin);
    }
    
    // 是否使用GPU，需要在init前设置才能生效
    public void setUseGPU(boolean useGPU) {
        nativeSetUseGPU(nativePtr, useGPU);
    }
    
    // 补偿机制参数设置方法
    // 作用：当检测到人体丢失时，最多允许丢失maxLost帧，然后使用上一帧结果
    // 设置较大时，可以容忍更多帧的丢失，但可能会出现跳变
    // 设置较小时，可能会出现跳变
    // 1.最大检测丢失帧数，默认10
    public void setMaxLostFrames(int maxLost) {
        nativeSetMaxLostFrames(maxLost);
    }
    
    // 2.人体最大面积占比，默认0.8，范围0-1
    // 作用：当检测到人体面积占比大于maxPersonAreaRatio时，判定为非人体
    // 设置较大时，过滤非人体效果较差
    // 设置较小时，过滤非人体效果较好，但是有可能过滤掉人体
    public void setMaxPersonAreaRatio(float value) {
        nativeSetMaxPersonAreaRatio(value);
    }
    
    // 多目标检测参数设置方法
    // 3.设置选择目标数量，默认-1（选择所有目标）
    public void setMultiTargetTopN(int topN) {
        nativeSetMultiTargetTopN(topN);
    }
    
    // 4.设置姿态检测目标索引，默认-1（对所有目标进行姿态检测）
    public void setMultiTargetSelectedTarget(int selectedTarget) {
        nativeSetMultiTargetSelectedTarget(selectedTarget);
    }
    
    // 5.设置排序方法，默认false（使用综合评分排序）
    public void setMultiTargetUseAreaSort(boolean useAreaSort) {
        nativeSetMultiTargetUseAreaSort(useAreaSort);
    }
    
    // 6.设置固定标志点坐标，默认(0,0)
    public void setMultiTargetFixedPoint(float x, float y) {
        nativeSetMultiTargetFixedPoint(x, y);
    }
    
    // 7.设置检测阈值，默认0.3
    public void setMultiTargetDetThresh(float detThresh) {
        nativeSetMultiTargetDetThresh(detThresh);
    }
    
    // 8.设置关键点分数阈值，默认0.3
    public void setMultiTargetKeypointScoreThresh(float keypointScoreThresh) {
        nativeSetMultiTargetKeypointScoreThresh(keypointScoreThresh);
    }
    
    // 9.设置图像旋转，默认1（90°旋转）
    // 参数说明：0=0°, 1=90°, 2=180°, 3=270°
    public void setMultiTargetRotation(int rotation) {
        nativeSetMultiTargetRotation(rotation);
    }
    
    // 边缘检测参数设置方法
    // 作用：当目标距离图像左右边缘小于此阈值时，判定为边缘目标，不进行补偿
    // 设置较大时，更多目标会被判定为边缘目标，边缘目标消失时补偿更少
    // 设置较小时，只有非常接近左右边缘的目标才会被判定为边缘目标
    // 10.设置边缘检测阈值，默认0.05（距离左右边缘5%以内）
    public void setEdgeThreshold(float threshold) {
        nativeSetEdgeThreshold(threshold);
    }
    
    // 图像裁剪参数设置方法
    // 11.设置图像宽度裁剪比例，默认1.0（不裁剪）
    // 作用：裁剪图像宽度，只保留中心部分
    // 设置1.0时不裁剪，设置0.5时保留中心50%宽度
    public void setImageCropWidthRatio(float ratio) {
        nativeSetImageCropWidthRatio(ratio);
    }
    
    // 12.设置图像高度裁剪比例，默认1.0（不裁剪）
    // 作用：裁剪图像高度，只保留中心部分
    // 设置1.0时不裁剪，设置0.5时保留中心50%高度
    public void setImageCropHeightRatio(float ratio) {
        nativeSetImageCropHeightRatio(ratio);
    }
    
    // 13.设置16:9图像处理方式，默认false（补padding为9:9）
    // 作用：当输入图像为精确16:9比例时的处理方式
    // 默认：false补padding，如果不是16：9的图片格式可以不调用此参数
    // true：裁切为9:9正方形（取较小边，丢弃边缘部分，性能好但可能漏检边缘目标）
    // false：补padding为9:9正方形（取较大边，周围补黑边，保留完整信息但图像更大）
    public void setUseCropFor16_9(boolean useCrop) {
        nativeSetUseCropFor16_9(useCrop);
    }
    
    // 多目标检测+姿态，支持选择目标数量和姿态检测目标
    // 检测接口
    public PoseResult[] detectAndPoseNV21MultiTarget(byte[] nv21, int width, int height) {
        return nativeDetectAndPoseNV21MultiTarget(nativePtr, nv21, width, height);
    }

    // JNI方法声明
    private native long nativeCreate();
    private native void nativeDestroy(long ptr);
    private native boolean nativeInit(long ptr, String detParam, String detBin, String poseParam, String poseBin);
    private native void nativeSetUseGPU(long ptr, boolean useGPU);
    
    
    // 多目标检测参数设置方法
    private native void nativeSetMaxLostFrames(int maxLost);
    private native void nativeSetMaxPersonAreaRatio(float value);
    private native void nativeSetMultiTargetTopN(int value);
    private native void nativeSetMultiTargetSelectedTarget(int value);
    private native void nativeSetMultiTargetUseAreaSort(boolean value);
    private native void nativeSetMultiTargetFixedPoint(float x, float y);
    private native void nativeSetMultiTargetDetThresh(float value);
    private native void nativeSetMultiTargetKeypointScoreThresh(float value);
    private native void nativeSetMultiTargetRotation(int value);
    private native void nativeSetEdgeThreshold(float value);
    private native void nativeSetImageCropWidthRatio(float value);
    private native void nativeSetImageCropHeightRatio(float value);
    private native void nativeSetUseCropFor16_9(boolean value);
    
    // 多目标检测+姿态接口
    // 参数说明：
    // - 使用全局设置参数，可通过以下方法设置：
    //   * setMaxLostFrames(int maxLost): 最大检测丢失帧数，默认10，影响补偿机制
    //   * setMaxPersonAreaRatio(float value): 人体最大面积占比，默认0.8，范围0-1，用于过滤非人体
    //   * setMultiTargetTopN(int topN): 选择目标数量，-1表示选择所有有效目标，>0表示选择前N个目标
    //   * setMultiTargetSelectedTarget(int selectedTarget): 姿态检测目标索引，-1表示对所有选中的目标进行姿态检测，>=0表示只对指定索引的目标进行姿态检测
    //   * setMultiTargetUseAreaSort(boolean useAreaSort): 排序方法，true表示按面积排序，false表示按综合评分排序，建议设置为false
    //   * setMultiTargetFixedPoint(float x, float y): 固定标志点，用于计算综合评分排序，建议设置为图像中心点或最下边中心点
    //   * setMultiTargetDetThresh(float detThresh): 检测阈值，默认0.3
    //   * setMultiTargetKeypointScoreThresh(float keypointScoreThresh): 关键点分数阈值，默认0.3
    //   * setMultiTargetRotation(int rotation): 图像旋转，默认1（90°旋转），0=0°, 1=90°, 2=180°, 3=270°
    //   * setEdgeThreshold(float threshold): 边缘检测阈值，默认0.05（距离左右边缘5%以内）
    //   * setImageCropWidthRatio(float ratio): 图像宽度裁剪比例，默认1.0（不裁剪），范围0.0-1.0
    //   * setImageCropHeightRatio(float ratio): 图像高度裁剪比例，默认1.0（不裁剪），范围0.0-1.0
    //   * setUseCropFor16_9(boolean useCrop): 16:9图像处理方式，默认false（padding模式），true为裁切模式
    // 返回值：PoseResult[] 数组，包含所有选中目标的检测框信息，根据selectedTarget参数决定哪些目标有关键点信息
    // 使用方法：
    // 1. 设置补偿参数：setMaxLostFrames(int maxLost), setMaxPersonAreaRatio(float value)
    // 2. 设置多目标参数：setMultiTargetTopN(int topN), setMultiTargetSelectedTarget(int selectedTarget), setMultiTargetUseAreaSort(boolean useAreaSort), setMultiTargetFixedPoint(float x, float y)
    // 3. 设置检测参数：setMultiTargetDetThresh(float detThresh), setMultiTargetKeypointScoreThresh(float keypointScoreThresh), setMultiTargetRotation(int rotation)
    // 4. 设置边缘检测参数：setEdgeThreshold(float threshold)
    // 5. 设置图像裁剪参数：setImageCropWidthRatio(float ratio), setImageCropHeightRatio(float ratio), setUseCropFor16_9(boolean useCrop)
    // 6. 调用detectAndPoseNV21MultiTarget方法
    // 7. 根据返回值判定哪些目标有关键点信息：if(!Float.isNaN(result[i].angleTrunkX)) 或者if(!Float.isNaN(result[i].angleHeadX)) 或者if(!Float.isNaN(result[i].angleTrunkY)) 或者if(!Float.isNaN(result[i].angleHeadY))
    // 特别说明：
    // 1.之前实测width和height是传进去的byte，在做cv::Mat时需要旋转90°，width和height需要互换。
    // 2.故传入fixedPointX和fixedPointY时，需要传入width和height互换后的值。
    public native PoseResult[] nativeDetectAndPoseNV21MultiTarget(long ptr, byte[] nv21, int width, int height);
} 