package com.footfall.sdk;

/**
 * 人流量 / 人体检测 SDK 的 JNI 封装。
 * <p>
 * 对应 native 库 {@code libpeople_counting_api.so}，底层为 ncnn 人体检测 +
 * 场景帧差（similarity）能力，业务编排由 Android 层负责。
 * <p>
 * <b>初始化</b>：将模型从 assets 拷贝到可读写目录后，调用 {@link #init(String, String)}。
 * <p>
 * <b>10s 门控示例（BGR）</b>：
 * <pre>{@code
 * footfallEng eng = new footfallEng();
 * eng.init(paramPath, binPath);
 * byte[] prevBgr = null;
 *
 * float sim = eng.similarity(w, h, currBgr, 0, 0, prevBgr);
 * if (sim >= 0f && sim < footfallEng.DEFAULT_SCENE_THRESHOLD) {
 *     float[] det = eng.analyze(w, h, currBgr);
 * }
 * prevBgr = currBgr;
 * }</pre>
 */
public class footfallEng {

    /** 底层检测器：person_detect_yolofast */
    public static final int BACKEND_YOLOFAST = 0;
    /** 底层检测器：person_detect_nanodet（默认） */
    public static final int BACKEND_NANODET = 1;

    /** 常用场景门控阈值：similarity >= 此值视为无变化 */
    public static final float DEFAULT_SCENE_THRESHOLD = 0.7f;

    static {
        System.loadLibrary("people_counting_api");
    }

    /** native PeopleCounting 实例指针 */
    private long nativePtr;

    /** 创建 native 实例 */
    public footfallEng() {
        nativePtr = nativeCreate();
    }

    /** 释放 native 实例，释放后不可再调用其他方法 */
    public void release() {
        if (nativePtr != 0) {
            nativeDestroy(nativePtr);
            nativePtr = 0;
        }
    }

    /**
     * 加载模型（默认 NanoDet）。
     *
     * @param paramPath ncnn .param 绝对路径
     * @param binPath   ncnn .bin 绝对路径
     */
    public boolean init(String paramPath, String binPath) {
        return init(paramPath, binPath, BACKEND_NANODET);
    }

    /**
     * 加载模型并指定检测后端。
     *
     * @param backend {@link #BACKEND_YOLOFAST} 或 {@link #BACKEND_NANODET}
     */
    public boolean init(String paramPath, String binPath, int backend) {
        return nativeInit(nativePtr, paramPath, binPath, backend);
    }

    /**
     * 对连续 BGR 缓冲区做人检。
     *
     * @param bgrBuffer 长度须 >= width * height * 3
     * @return {@code [count, xmin, ymin, xmax, ymax, score, ...]}；失败返回 null
     */
    public float[] analyze(int width, int height, byte[] bgrBuffer) {
        return nativeAnalyzeBgr(nativePtr, width, height, bgrBuffer);
    }

    /**
     * 两帧融合相似度（仅计算，不做门控判定）。
     *
     * @param currentBgr  当前帧，长度须 >= currWidth * currHeight * 3
     * @param previousBgr 上一帧；首帧可传 {@code null}（且 prevWidth/prevHeight 为 0）
     * @return 相似度 [0, 1]；首帧无上一帧返回 0；参数无效返回 -1
     */
    public float similarity(int currWidth, int currHeight, byte[] currentBgr,
                            int prevWidth, int prevHeight, byte[] previousBgr) {
        return nativeSimilarityBgr(nativePtr, currWidth, currHeight, currentBgr,
                prevWidth, prevHeight, previousBgr);
    }



    private native long nativeCreate();

    private native void nativeDestroy(long ptr);

    private native boolean nativeInit(long ptr, String paramPath, String binPath, int backend);

    private native float[] nativeAnalyzeBgr(long ptr, int width, int height, byte[] bgrBuffer);

    private native float nativeSimilarityBgr(long ptr, int currWidth, int currHeight,
                                             byte[] currentBgr, int prevWidth, int prevHeight,
                                             byte[] previousBgr);

}
