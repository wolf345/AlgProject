package com.example.handdetect;

import android.graphics.Bitmap;

public class HandDetectorAPI {
    static {
        System.loadLibrary("hand_detector_jni");
    }

    private long nativePtr;

    public HandDetectorAPI() {
        nativePtr = nativeCreate();
    }

    public void destroy() {
        nativeDestroy(nativePtr);
        nativePtr = 0;
    }

    public boolean init(String paramPath, String binPath) {
        System.out.println("HandDetectorAPI.init paramPath=" + paramPath + ", binPath=" + binPath);
        boolean result = nativeInit(nativePtr, paramPath, binPath);
        System.out.println("HandDetectorAPI.init result=" + result);
        return result;
    }

    public void setNumThreads(int numThreads) {
        nativeSetNumThreads(nativePtr, numThreads);
    }

    public void setPowerSave(int powerSave) {
        nativeSetPowerSave(nativePtr, powerSave);
    }

    public void setUseGPU(boolean useGPU) {
        nativeSetUseGPU(nativePtr, useGPU);
    }

    public TargetBox[] detect(Bitmap bitmap, float thresh) {
        int width = bitmap.getWidth();
        int height = bitmap.getHeight();
        int[] pixels = new int[width * height];
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height);
        return nativeDetect(nativePtr, pixels, width, height, thresh);
    }

    private native long nativeCreate();
    private native void nativeDestroy(long ptr);
    private native boolean nativeInit(long ptr, String paramPath, String binPath);
    private native void nativeSetNumThreads(long ptr, int numThreads);
    private native void nativeSetPowerSave(long ptr, int powerSave);
    private native void nativeSetUseGPU(long ptr, boolean useGPU);
    private native TargetBox[] nativeDetect(long ptr, int[] pixels, int width, int height, float thresh);
}