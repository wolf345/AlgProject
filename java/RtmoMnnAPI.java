package com.example.rtmo;

/**
 * RTMO 单阶段人体检测 + 17 关键点（MNN backbone）
 *
 * 模型文件需先拷贝到可读路径（如 getCacheDir()）：
 *   rtmo/deploy/rtmo-t-backbone.mnn
 *   rtmo/deploy/rtmo_dcc_weights.bin
 *
 * detect 返回 float[]：
 *   [0] = 人数 N
 *   每人 56 个值：xmin, ymin, xmax, ymax, score, 17*(x, y, vis)
 */
public class RtmoMnnAPI {
    static {
        System.loadLibrary("MNN");
        System.loadLibrary("MNN_Express");
        System.loadLibrary("rtmo_mnn_api");
    }

    private long nativePtr;

    public RtmoMnnAPI() {
        nativePtr = nativeCreate();
    }

    public void release() {
        if (nativePtr != 0) {
            nativeDestroy(nativePtr);
            nativePtr = 0;
        }
    }

    /** 需在 load 前调用；GPU 需额外加载 libMNN_Vulkan.so */
    public void setUseGPU(boolean useGpu) {
        if (useGpu) {
            System.loadLibrary("MNN_Vulkan");
        }
        nativeSetUseGPU(nativePtr, useGpu);
    }

    public void setNumThreads(int numThreads) {
        nativeSetNumThreads(nativePtr, numThreads);
    }

    /** @return 0 成功 */
    public int load(String mnnPath, String weightsPath) {
        return nativeLoad(nativePtr, mnnPath, weightsPath);
    }

    public float[] detectNV21(byte[] nv21, int width, int height, float scoreThr, float nmsThr) {
        return nativeDetectNV21(nativePtr, nv21, width, height, scoreThr, nmsThr);
    }

    public float[] detectRGBA(byte[] rgba, int width, int height, float scoreThr, float nmsThr) {
        return nativeDetectRGBA(nativePtr, rgba, width, height, scoreThr, nmsThr);
    }

    private native long nativeCreate();
    private native void nativeDestroy(long ptr);
    private native void nativeSetUseGPU(long ptr, boolean useGpu);
    private native void nativeSetNumThreads(long ptr, int numThreads);
    private native int nativeLoad(long ptr, String mnnPath, String weightsPath);
    private native float[] nativeDetectNV21(long ptr, byte[] nv21, int width, int height,
                                            float scoreThr, float nmsThr);
    private native float[] nativeDetectRGBA(long ptr, byte[] rgba, int width, int height,
                                            float scoreThr, float nmsThr);
}
