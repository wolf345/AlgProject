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
    
    // // 检测+姿态
    // public PoseResult[] detectAndPose(int[] pixels, int width, int height, float detThresh) {
    //     return nativeDetectAndPose(nativePtr, pixels, width, height, detThresh);
    // }
    // // 检测+姿态
    // public PoseResult[] detectAndPoseNV21(byte[] nv21, int width, int height, float detThresh) {
    //     return nativeDetectAndPoseNV21(nativePtr, nv21, width, height, detThresh);
    // }
    // 检测+姿态，主目标
    public PoseResult[] detectAndPoseNV21MainTarget(byte[] nv21, int width, int height, float detThresh, float keypointScoreThresh) {
        return nativeDetectAndPoseNV21MainTarget(nativePtr, nv21, width, height, detThresh, keypointScoreThresh);
    }

    // 新增：检测+姿态，主目标，使用固定标志点作为角度计算参考点
    public PoseResult[] detectAndPoseNV21MainTargetWithFixedPoint(byte[] nv21, int width, int height, float detThresh, float keypointScoreThresh, float fixedPointX, float fixedPointY) {
        return nativeDetectAndPoseNV21MainTargetWithFixedPoint(nativePtr, nv21, width, height, detThresh, keypointScoreThresh, fixedPointX, fixedPointY);
    }

   
    // JNI方法声明
    private native long nativeCreate();
    private native void nativeDestroy(long ptr);
    private native boolean nativeInit(long ptr, String detParam, String detBin, String poseParam, String poseBin);
    private native void nativeSetUseGPU(long ptr, boolean useGPU);
    
    // 新增的补偿参数设置方法
    // 最大检测丢失帧数
    private native void nativeSetMaxLostFrames(int maxLost);
    // 最大角度丢失帧数
    private native void nativeSetMaxAngleNanFrames(int maxAngleNan);
    // 人体最大面积占比
    private native void nativeSetMaxPersonAreaRatio(float value);
    // 重心跳变阈值
    private native void nativeSetGravityJumpThreshold(float value); 
    // 最大连续跳变次数
    private native void nativeSetMaxConsecutiveJumps(int value);
    
    //private native PoseResult[] nativeDetectAndPose(long ptr, int[] pixels, int width, int height, float detThresh);
    //public native PoseResult[] nativeDetectAndPoseNV21(long ptr, byte[] nv21, int width, int height, float detThresh);
    //取返回值是需要判定，用哪个就判定哪个if(!Float.isNaN(result[i].angleTrunkX)) 或者if(!Float.isNaN(result[i].angleAnkleX)) 或者if(!Float.isNaN(result[i].angleTrunkY)) 或者if(!Float.isNaN(result[i].angleAnkleY))
    //public native PoseResult[] nativeDetectAndPoseNV21MainTarget(long ptr, byte[] nv21, int width, int height, float detThresh, float keypointScoreThresh);
    
    // 新增：带固定标志点的姿态检测接口
    // 返回值需要判定：if(!Float.isNaN(result[i].angleTrunkX)) 或者if(!Float.isNaN(result[i].angleHeadX)) 或者if(!Float.isNaN(result[i].angleTrunkY)) 或者if(!Float.isNaN(result[i].angleHeadY))
    public native PoseResult[] nativeDetectAndPoseNV21MainTargetWithFixedPoint(long ptr, byte[] nv21, int width, int height, float detThresh, float keypointScoreThresh, float fixedPointX, float fixedPointY);
}