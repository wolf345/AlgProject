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
    // 是否使用GPU，需要再init前设置才能生效
    public void setUseGPU(boolean useGPU) {
        nativeSetUseGPU(nativePtr, useGPU);
    }
    
    // 设置补偿机制参数   
    // 1.最大检测丢失帧数，默认10
    //作用：当检测到人体丢失时，最多允许丢失maxLost帧，然后使用上一帧结果
    // 设置较大时，可以容忍更多帧的丢失，但可能会出现跳变
    // 设置较小时，可能会出现跳变
    public void setMaxLostFrames(int maxLost) {
        nativeSetMaxLostFrames(maxLost);
    }
    // 2.最大角度丢失帧数，默认10
    // 作用：当检测到角度NaN时，最多允许丢失maxAngleNan帧，然后使用上一帧结果
    // 设置较大时，可以容忍更多帧的丢失，但可能会出现跳变
    // 设置较小时，可能会出现跳变
    public void setMaxAngleNanFrames(int maxAngleNan) {
        nativeSetMaxAngleNanFrames(maxAngleNan);
    }
    // 3.人体最大面积占比，默认0.8，范围0-1
    //作用：当检测到人体面积占比大于maxPersonAreaRatio时，判定为非人体
    //设置较大时，过滤非人体效果较差
    //设置较小时，过滤非人体效果较好，但是有可能过滤掉人体
    public void setMaxPersonAreaRatio(float value) {
        nativeSetMaxPersonAreaRatio(value);
    }
    // 4.重心跳变阈值，默认50像素，需要根据图片大小调整
    // 作用：当检测到重心跳变大于gravityJumpThreshold时，判定为跳变
    // 设置较大时，距离较近的人体选择效果较差
    // 设置较小时，距离较近的人体选择效果较好
    public void setGravityJumpThreshold(float value) {
        nativeSetGravityJumpThreshold(value);
    }
    // 5.最大允许跳变次数，默认10
    // 作用：当检测到跳变次数小于maxConsecutiveJumps时，判定为跳变
    // 设置较大时，可以容忍更多帧的跳变，但是会出现类似卡顿现象，对于滑板动作可以相对设置大一点
    // 设置较小时，可能会出现跳变，但是不会出现卡顿现象，画面更流畅
    public void setMaxConsecutiveJumps(int value) {
        nativeSetMaxConsecutiveJumps(value);
    }
    
    // 多目标检测参数设置方法
    // 1.设置选择目标数量，默认-1（选择所有目标）
    public void setMultiTargetTopN(int topN) {
        nativeSetMultiTargetTopN(topN);
    }
    
    // 2.设置姿态检测目标索引，默认-1（对所有目标进行姿态检测）
    public void setMultiTargetSelectedTarget(int selectedTarget) {
        nativeSetMultiTargetSelectedTarget(selectedTarget);
    }
    
    // 3.设置排序方法，默认false（使用综合评分排序）
    public void setMultiTargetUseAreaSort(boolean useAreaSort) {
        nativeSetMultiTargetUseAreaSort(useAreaSort);
    }
    
    // 4.设置固定标志点坐标，默认(0,0)
    public void setMultiTargetFixedPoint(float x, float y) {
        nativeSetMultiTargetFixedPoint(x, y);
    }
    
    // 5.设置检测阈值，默认0.3
    public void setMultiTargetDetThresh(float detThresh) {
        nativeSetMultiTargetDetThresh(detThresh);
    }
    
    // 6.设置关键点分数阈值，默认0.3
    public void setMultiTargetKeypointScoreThresh(float keypointScoreThresh) {
        nativeSetMultiTargetKeypointScoreThresh(keypointScoreThresh);
    }
    
    // 7.设置图像旋转，默认1（90°旋转）
    // 参数说明：0=0°, 1=90°, 2=180°, 3=270°
    public void setMultiTargetRotation(int rotation) {
        nativeSetMultiTargetRotation(rotation);
    }
    
    // 边缘检测参数设置方法
    // 设置边缘检测阈值，默认0.05（距离左右边缘5%以内）
    // 作用：当目标距离图像左右边缘小于此阈值时，判定为边缘目标
    // 设置较大时，更多目标会被判定为边缘目标，边缘目标消失时补偿更少
    // 设置较小时，只有非常接近左右边缘的目标才会被判定为边缘目标
    public void setEdgeThreshold(float threshold) {
        nativeSetEdgeThreshold(threshold);
    }
    
    // // 检测+姿态
    // public PoseResult[] detectAndPose(int[] pixels, int width, int height, float detThresh) {
    //     return nativeDetectAndPose(nativePtr, pixels, width, height, detThresh);
    // }
    // // 检测+姿态
    // public PoseResult[] detectAndPoseNV21(byte[] nv21, int width, int height, float detThresh) {
    //     return nativeDetectAndPoseNV21(nativePtr, nv21, width, height, detThresh);
    // }
    // 检测+姿态，主目标
    // public PoseResult[] detectAndPoseNV21MainTarget(byte[] nv21, int width, int height, float detThresh, float keypointScoreThresh) {
    //     return nativeDetectAndPoseNV21MainTarget(nativePtr, nv21, width, height, detThresh, keypointScoreThresh);
    // }

    // 新增：检测+姿态，主目标，使用固定标志点作为角度计算参考点
    public PoseResult[] detectAndPoseNV21MainTargetWithFixedPoint(byte[] nv21, int width, int height, float detThresh, float keypointScoreThresh, float fixedPointX, float fixedPointY) {
        return nativeDetectAndPoseNV21MainTargetWithFixedPoint(nativePtr, nv21, width, height, detThresh, keypointScoreThresh, fixedPointX, fixedPointY);
    }

    // 新增：检测+姿态，主目标，使用Bitmap和固定标志点作为角度计算参考点
    public PoseResult[] detectAndPoseBitmapWithFixedPoint(android.graphics.Bitmap bitmap, float detThresh, float keypointScoreThresh, float fixedPointX, float fixedPointY) {
        return nativeDetectAndPoseBitmapWithFixedPoint(nativePtr, bitmap, detThresh, keypointScoreThresh, fixedPointX, fixedPointY);
    }

    // 新增：多目标检测+姿态，支持选择目标数量和姿态检测目标
    public PoseResult[] detectAndPoseNV21MultiTarget(byte[] nv21, int width, int height) {
        return nativeDetectAndPoseNV21MultiTarget(nativePtr, nv21, width, height);
    }

   
    // JNI方法声明
    private native long nativeCreate();
    private native void nativeDestroy(long ptr);
    private native boolean nativeInit(long ptr, String detParam, String detBin, String poseParam, String poseBin);
    private native void nativeSetUseGPU(long ptr, boolean useGPU);
    
    // 新增的补偿参数设置方法
    // 最大检测丢失帧数，默认10
    private native void nativeSetMaxLostFrames(int maxLost);
    // 最大角度丢失帧数，默认10
    private native void nativeSetMaxAngleNanFrames(int maxAngleNan);
    // 人体最大面积占比，默认0.8，范围0-1
    private native void nativeSetMaxPersonAreaRatio(float value);
    // 重心跳变阈值，默认50像素，需要根据图片大小调整
    private native void nativeSetGravityJumpThreshold(float value); 
    // 最大连续跳变次数，默认10
    private native void nativeSetMaxConsecutiveJumps(int value);
    
    // 多目标检测参数设置方法
    // 1.设置选择目标数量，默认-1（选择所有目标）
    private native void nativeSetMultiTargetTopN(int value);
    // 2.设置姿态检测目标索引，默认-1（对所有目标进行姿态检测）
    private native void nativeSetMultiTargetSelectedTarget(int value);
    // 3.设置排序方法，默认false（使用综合评分排序）
    private native void nativeSetMultiTargetUseAreaSort(boolean value);
    // 4.设置固定标志点坐标，默认(0,0)
    private native void nativeSetMultiTargetFixedPoint(float x, float y);
    // 5.设置检测阈值，默认0.3
    private native void nativeSetMultiTargetDetThresh(float value);
    // 6.设置关键点分数阈值，默认0.3
    private native void nativeSetMultiTargetKeypointScoreThresh(float value);
    // 7.设置图像旋转，默认1（90°旋转）
    // 参数说明：0=0°, 1=90°, 2=180°, 3=270°
    private native void nativeSetMultiTargetRotation(int value);
    
    // 边缘检测相关native方法
    private native void nativeSetEdgeThreshold(float value);
    
    //private native PoseResult[] nativeDetectAndPose(long ptr, int[] pixels, int width, int height, float detThresh);
    //public native PoseResult[] nativeDetectAndPoseNV21(long ptr, byte[] nv21, int width, int height, float detThresh);
    //取返回值是需要判定，用哪个就判定哪个if(!Float.isNaN(result[i].angleTrunkX)) 或者if(!Float.isNaN(result[i].angleAnkleX)) 或者if(!Float.isNaN(result[i].angleTrunkY)) 或者if(!Float.isNaN(result[i].angleAnkleY))
    //public native PoseResult[] nativeDetectAndPoseNV21MainTarget(long ptr, byte[] nv21, int width, int height, float detThresh, float keypointScoreThresh);
    
    // 新增：带固定标志点的姿态检测接口
    // 返回值需要判定：if(!Float.isNaN(result[i].angleTrunkX)) 或者if(!Float.isNaN(result[i].angleHeadX)) 或者if(!Float.isNaN(result[i].angleTrunkY)) 或者if(!Float.isNaN(result[i].angleHeadY))
    public native PoseResult[] nativeDetectAndPoseNV21MainTargetWithFixedPoint(long ptr, byte[] nv21, int width, int height, float detThresh, float keypointScoreThresh, float fixedPointX, float fixedPointY);
    
    // 新增：带固定标志点的Bitmap姿态检测接口
    // 参数说明：
    // - bitmap: Android Bitmap对象
    // - detThresh: 检测阈值
    // - keypointScoreThresh: 关键点分数阈值
    // - fixedPointX, fixedPointY: 固定标志点坐标，用于角度计算参考
    // 返回值：PoseResult[] 数组，包含检测结果和姿态信息
    // 使用方法：
    // 1. 根据返回值判定角度是否有效：if(!Float.isNaN(result[i].angleTrunkX)) 或者if(!Float.isNaN(result[i].angleHeadX)) 或者if(!Float.isNaN(result[i].angleTrunkY)) 或者if(!Float.isNaN(result[i].angleHeadY))
    public native PoseResult[] nativeDetectAndPoseBitmapWithFixedPoint(long ptr, android.graphics.Bitmap bitmap, float detThresh, float keypointScoreThresh, float fixedPointX, float fixedPointY);
    
    // 新增：多目标检测+姿态接口
    // 参数说明：
    // - 使用全局设置参数，可通过以下方法设置：
    //   * setMultiTargetTopN(int topN): 选择目标数量，-1表示选择所有有效目标，>0表示选择前N个目标
    //   * setMultiTargetSelectedTarget(int selectedTarget): 姿态检测目标索引，-1表示对所有选中的目标进行姿态检测，>=0表示只对指定索引的目标进行姿态检测
    //   * setMultiTargetUseAreaSort(boolean useAreaSort): 排序方法，true表示按面积排序，false表示按综合评分排序，建议设置为false
    //   * setMultiTargetFixedPoint(float x, float y): 固定标志点，用于计算综合评分排序，建议设置为图像中心点或最下边中心点
    // 返回值：PoseResult[] 数组，包含所有选中目标的检测框信息，根据selectedTarget参数决定哪些目标有关键点信息
    // 使用方法：
    // 1. 设置补偿参数：setMaxLostFrames(int maxLost), setMaxPersonAreaRatio(float value)
    // 2. 设置多目标参数：setMultiTargetTopN(int topN), setMultiTargetSelectedTarget(int selectedTarget), setMultiTargetUseAreaSort(boolean useAreaSort), setMultiTargetFixedPoint(float x, float y)
    // 3. 调用detectAndPoseNV21MultiTarget方法
    // 4. 根据返回值判定哪些目标有关键点信息：if(!Float.isNaN(result[i].angleTrunkX)) 或者if(!Float.isNaN(result[i].angleHeadX)) 或者if(!Float.isNaN(result[i].angleTrunkY)) 或者if(!Float.isNaN(result[i].angleHeadY))
    // 特别说明：
    // 1.之前实测width和height是传进去的byte，在做cv::Mat时需要旋转90°，width和height需要互换。
    // 2.故传入fixedPointX和fixedPointY时，需要传入width和height互换后的值。
    public native PoseResult[] nativeDetectAndPoseNV21MultiTarget(long ptr, byte[] nv21, int width, int height);
}