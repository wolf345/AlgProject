package com.example.posedetect;

public class PoseDetectAPI {
    static {
        System.loadLibrary("pose_detect_jni");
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
    
    // 新增：设置补偿机制参数
    // 最大检测丢失帧数
    public void setMaxLostFrames(int maxLost) {
        nativeSetMaxLostFrames(maxLost);
    }
    // 最大角度丢失帧数
    public void setMaxAngleNanFrames(int maxAngleNan) {
        nativeSetMaxAngleNanFrames(maxAngleNan);
    }
    // 人体最大面积占比
    public void setMaxPersonAreaRatio(float value) {
        nativeSetMaxPersonAreaRatio(value);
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
    
    //private native PoseResult[] nativeDetectAndPose(long ptr, int[] pixels, int width, int height, float detThresh);
    //public native PoseResult[] nativeDetectAndPoseNV21(long ptr, byte[] nv21, int width, int height, float detThresh);
    //取返回值是需要判定，用哪个就判定哪个if(!Float.isNaN(result[i].angleTrunkX)) 或者if(!Float.isNaN(result[i].angleAnkleX)) 或者if(!Float.isNaN(result[i].angleTrunkY)) 或者if(!Float.isNaN(result[i].angleAnkleY))
    public native PoseResult[] nativeDetectAndPoseNV21MainTarget(long ptr, byte[] nv21, int width, int height, float detThresh, float keypointScoreThresh);
}