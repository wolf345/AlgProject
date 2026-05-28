package com.footfall.sdk;

import android.graphics.Bitmap;

/**
 * JNI 封装：对应 native 库 {@code libpeople_counting_api.so}。
 * <p>
 * 使用前将模型从 assets 拷贝到应用可读写目录，再调用 {@link #init(String, String)} 传入绝对路径。
 */
public class footfallEng {
    /** 底层检测器：person_detect_yolofast */
    public static final int BACKEND_YOLOFAST = 0;
    /** 底层检测器：person_detect_nanodet */
    public static final int BACKEND_NANODET = 1;

    static {
        System.loadLibrary("people_counting_api");
    }

    private long nativePtr;

    public footfallEng() {
        nativePtr = nativeCreate();
    }

    public void release() {
        if (nativePtr != 0) {
            nativeDestroy(nativePtr);
            nativePtr = 0;
        }
    }

    /**
     * @param paramPath ncnn .param 绝对路径
     * @param binPath   ncnn .bin 绝对路径
     */
    public boolean init(String paramPath, String binPath) {
        return init(paramPath, binPath, BACKEND_NANODET);
    }

    /**
     * @param paramPath ncnn .param 绝对路径
     * @param binPath   ncnn .bin 绝对路径
     * @param backend   {@link #BACKEND_YOLOFAST} 或 {@link #BACKEND_NANODET}
     */
    public boolean init(String paramPath, String binPath, int backend) {
        return nativeInit(nativePtr, paramPath, binPath, backend);
    }

    /**
     * 对 Bitmap 做人检测（仅 person 类）。
     *
     * @return 与 native 约定一致：{@code result[0]} 为人数 N；之后每 5 个 float 一组：
     * xmin, ymin, xmax, ymax, score。失败返回 null。
     */
    public float[] analyze(Bitmap bitmap) {
        return nativeAnalyzeBitmap(nativePtr, bitmap);
    }

    /**
     * 对连续 BGR 缓冲区做人检测（{@code bgrBuffer.length >= width * height * 3}）。
     *
     * @return 与 {@link #analyze(Bitmap)} 相同布局；失败返回 null。
     */
    public float[] analyze(int width, int height, byte[] bgrBuffer) {
        return nativeAnalyzeBgr(nativePtr, width, height, bgrBuffer);
    }

    private native long nativeCreate();

    private native void nativeDestroy(long ptr);

    private native boolean nativeInit(long ptr, String paramPath, String binPath, int backend);

    private native float[] nativeAnalyzeBitmap(long ptr, Bitmap bitmap);

    private native float[] nativeAnalyzeBgr(long ptr, int width, int height, byte[] bgrBuffer);
}
