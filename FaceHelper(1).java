package com.seu.magicfilter.face;

import android.app.Activity;
import android.graphics.Bitmap;

import com.example.handdetect.HandDetectorAPI;
import com.example.handdetect.TargetBox;
import com.sensetime.stmobile.model.STHumanAction;
import com.sensetime.stmobile.utils.STUtils;
import com.seu.magicfilter.R;
import com.seu.magicfilter.apidev.FaceIDListener;
import com.seu.magicfilter.apidev.FaceListener;
import com.seu.magicfilter.apiopen.AIListener;
import com.seu.magicfilter.apiopen.CameraListener;
import com.seu.magicfilter.apiopen.FaceCatchListener;
import com.seu.magicfilter.apiopen.FaceCheckListener;
import com.seu.magicfilter.apiopen.ScreenAIListener;
import com.seu.magicfilter.config.Config;
import com.seu.magicfilter.config.FAConfig;
import com.seu.magicfilter.config.FCConfig;
import com.seu.magicfilter.config.FSConfig;
import com.seu.magicfilter.display.MagicDisplayGroup;
import com.seu.magicfilter.face.cv.FaceDetectorBasic;
import com.seu.magicfilter.face.cv.SEFace;
import com.seu.magicfilter.face.cv.SEHumanAction;
import com.seu.magicfilter.face.http.data.AttributeData;
import com.seu.magicfilter.face.live2d.Live2dView;
import com.seu.magicfilter.utils.AssetBitmapLoader;
import com.seu.magicfilter.utils.BitMapUtils;

import java.util.ArrayList;
import java.util.Arrays;

import General.NetWork.MyNetworkInfo;
import General.System.MyLog;

/**
 * AI识别管理
 *
 * @author HuangYi
 * @link email：95487710@qq.com
 */
public class FaceHelper implements Runnable, FaceListener, FaceIDListener {

    // 1秒钟检测的次数
    private static final int MAX_CHECK_ATTRIBUTE_NUM = 20;
    private long mCurCheckTime = 0;

    private int mLogPrintNum = 0;
    private MagicDisplayGroup mGroup;
    private Activity mContext;
    //摄像头
    private static final int CAMERA_ERR_MAX_NUM = 3;
    private int mCameraErrNum = 0;
    private CameraListener mCameraListener;
    // 预览帧数据存储数组和缓存数组
    private byte[] nv21buffer;
    private boolean mStopTrack;
    private Thread mThread;


    // LIVE2D引擎
    private Live2dView mLive2dView;
    // 人脸识别引擎
    private FaceDetectorBasic mBasic;
    // 动作识别引擎
    private FaceDetectorBasic mActionBasic;
    // 人脸属性引擎
    private FaceAttribute mAttribute;
    // 摄像头截图
    private FaceScreen mFaceScreen;
    // 实物识别引擎
    private FaceObject mFaceObj;
    // 人脸识别标识点
    private FaceMask mFaceMask;


    //肢体识别 新算法
    private HandDetectorAPI handDetectorAPI;
    /**
     * 人脸捕获接口
     */
    private FaceCatchListener mListener;
    private ScreenAIListener sAiListener;
    // 是否联网模式（网络请求）
    public static boolean ISONLINE = true;

    private long fpstime = 0;//帧率
    private int fpsnums = 0;


    public FaceHelper(MagicDisplayGroup mGroup) {

        MyLog.d(Config.class, "int FaceHelper");
        this.mGroup = mGroup;
        this.mContext = mGroup.mContext;
        if (!FAConfig.isAI()) {
            return;
        }
        if (FCConfig.isSenseTS()) {
            MyLog.d(Config.class, "isSenseTS：");
            mBasic = new SEFace(mContext);
            if (FAConfig.isAIFaceHand() || FAConfig.isAIFaceBody()) {
                mActionBasic = new SEHumanAction(mContext);
            }
        } else {
            MyLog.d(Config.class, "SEHumanAction：");
            mBasic = new SEHumanAction(mContext);
        }
        mAttribute = new FaceAttribute(mContext);
        mFaceObj = new FaceObject(mContext);
        if (mContext instanceof FaceCatchListener) {
            this.mListener = (FaceCatchListener) mContext;
        }
        if (FaceScreen.isOpen() || (mListener != null && mListener.isQNLocFace())) {
            MyLog.d(Config.class, "Open FaceScreen");
            boolean isQNLocFace = false;
            if (mListener != null) {
                isQNLocFace = mListener.isQNLocFace();
            }
            mFaceScreen = new FaceScreen(mContext, isQNLocFace);
        }
        if (FAConfig.isAI()) {
            mFaceMask = mGroup.mRootView.findViewById(R.id.face_layout);
        }
        if (mFaceMask != null) {
            mFaceMask.init(mContext, mGroup.mRootView);
            mFaceMask.setListener(this);
            if (mContext instanceof FaceCheckListener) {
                mFaceMask.setListener((FaceCheckListener) mContext);
            }
            // 绘制AI特征接口
            if (mContext instanceof ScreenAIListener) {
                sAiListener = (ScreenAIListener) mContext;
            }
        }
        if (mContext instanceof CameraListener) {
            this.mCameraListener = (CameraListener) mContext;
        }
        int mNetType = MyNetworkInfo.getNetworkInfo(mContext);
        if (mNetType == MyNetworkInfo.NULLNET) {
            ISONLINE = false;
        }
        initHandDetectorAPI();
    }

    private void initHandDetectorAPI() {
        handDetectorAPI = new HandDetectorAPI();
        String optBinFilePath = mContext.getFilesDir().getAbsolutePath() + "/hand_detect_opt_0630.bin";
        String optParamFilePath = mContext.getFilesDir().getAbsolutePath() + "/hand_detect_opt_0630.param";
        boolean isInit = handDetectorAPI.init(optParamFilePath, optBinFilePath);
        MyLog.d(Config.class, "initHandDetectorAPI isInit：" + isInit);
        handDetectorAPI.setUseGPU(true);
    }
    /***
     * 开始人物监测
     *
     * @开始界面侦测人进行互动
     * @结束界面二维码结束
     */
    public void startHumanMonitor() {
        if (mBasic != null)
            mBasic.startHumanMonitor();
        if (mActionBasic != null) {
            mActionBasic.startHumanMonitor();
        }
    }

    public void closeHumanMonitor() {
        if (mBasic != null)
            mBasic.closeHumanMonitor();
        if (mActionBasic != null) {
            mActionBasic.closeHumanMonitor();
        }
    }

    /**
     * 更新live2d配置
     */
    public void initLive2DForAI(Live2dView live2d) {
        if (live2d == null)
            return;
        this.mLive2dView = live2d;
    }


    /**
     * 重置实物识别
     */
    public void resetObj(int faceid) {
        if (mFaceObj != null) {
            mFaceObj.reset(faceid);
        }
        if (mFaceMask != null) {
            mFaceMask.resetObj(faceid);
        }
    }

    /**
     * 恢复资源
     */
    public void onResume() {
        if (!FAConfig.isAI()) {
            MyLog.d(Config.class, "facehelper onResume off");
            return;
        }
        MyLog.d(Config.class, "facehelper onResume on");
        if (mBasic != null) {
            mBasic.onResume();
        }
        if (mActionBasic != null) {
            mActionBasic.onResume();
        }
        mStopTrack = false;
        if (mThread == null) {
            mThread = new Thread(this);
            mThread.start();
        }
    }

    /**
     * 暂停资源
     */
    public void onPause() {
        if (mBasic != null) {
            mBasic.onPause();
        }
        if (mActionBasic != null) {
            mActionBasic.onPause();
        }
    }

    /**
     * 释放资源
     */
    public void onDestroy() {
        mStopTrack = true;
        if (mBasic != null) {
            mBasic.onDestroy();
        }
        if (mAttribute != null) {
            mAttribute.onDestory();
        }
        if (mFaceScreen != null) {
            mFaceScreen.onDestory();
        }
        if (mFaceMask != null) {
            mFaceMask.onDestory();
        }
        if (mActionBasic != null) {
            mActionBasic.onDestroy();
        }
    }

    @Override
    public void run() {
        // TODO Auto-generated method stub
        while (!mStopTrack) {
            byte[] nv21 = mGroup.getRealTimeData();
            boolean enable = AIListener.isEnable();
            if (null == nv21 || !mBasic.isReady() || !enable) {
                try {
                    if (mLogPrintNum % 10 == 0) {
                        mLogPrintNum = 0;
                        if (!enable) {
                            mCameraErrNum = 0;
                            if (mFaceMask != null && mFaceMask.isEnable()) {
                                mFaceMask.hide();
                            }
                            MyLog.d(Config.class, "facehelper ailistener is disable");
                        } else if (mBasic.isReady()) {
                            mCameraErrNum++;
                            MyLog.d(Config.class, "facehelper run nv21 is null");
                            if (mCameraErrNum > CAMERA_ERR_MAX_NUM && mCameraListener != null) {
                                mCameraErrNum = -CAMERA_ERR_MAX_NUM * 1000;
                                mCameraListener.doCameraError(true);
                            }
                        }
                    }
                    mLogPrintNum++;
                    Thread.sleep(100);
                } catch (Exception e) {
                    e.printStackTrace();
                }
                continue;
            }
            nv21buffer = nv21;
            mCameraErrNum = 0;
            byte[] mtemp = null;
            try {
//                MyLog.d(Config.class, "CAMERA_IN_HEIGHT：" + CameraEngine.CAMERA_IN_HEIGHT
//                        + " getCameraBasicHeight：" + CameraEngine.getCameraBasicHeight()
//                        + " CAMERA_IN_WIDTH：" + CameraEngine.CAMERA_IN_WIDTH
//                        + " getCameraBasicWidth：" + CameraEngine.getCameraBasicWidth()
//
//                );
//                int cameraW = CameraEngine.getInstance().getCameraInWidth();
//                int cameraH = CameraEngine.getInstance().getCameraInHeight();
//                if (cameraH != CameraEngine.getCameraBasicHeight()
//                        && cameraW != CameraEngine.getCameraBasicWidth()) {
//                    mtemp = FFConverter.processNV21(nv21buffer, cameraW, cameraH,
//                            CameraEngine.getCameraBasicWidth(),
//                            CameraEngine.getCameraBasicHeight());
//                    mBasic.onFaceRun(mtemp);
//                    if (mActionBasic != null && mActionBasic.isReady()) {
//                        mActionBasic.onFaceRun(mtemp);
//                    }
//                } else {
//                    mtemp = nv21buffer;
//                    mBasic.onFaceRun(nv21buffer);
//                    if (mActionBasic != null && mActionBasic.isReady()) {
//                        mActionBasic.onFaceRun(nv21buffer);
//                    }
//                }

//                AssetBitmapLoader.loadBitmapFromAssetsAsync(mContext, "image/img19.jpg", new AssetBitmapLoader.BitmapCallback() {
//                    @Override
//                    public void onBitmapLoaded(Bitmap bitmap) {
//                        if (bitmap != null) {
//                            MyLog.d(Config.class, "====>AiFps humanActionDetect111====>：" + bitmap);
//                            // 处理加载成功的情况
//                            TargetBox[] targetBox = handDetectorAPI.detect(bitmap, 0.3f);
//                            MyLog.d(Config.class, "====>AiFps humanActionDetect222====>：" + Arrays.toString(targetBox));
////                                MyLog.d(Config.class, "====>AiFps file handDetectorAPI " + "targetBox:==>" + Arrays.toString(targetBox)+ "detect耗时：" + (System.currentTimeMillis() - startTime));
//                        }
//                    }
//                });

//                MyLog.d(Config.class, "====>AiFps file bitmap:nv21buffer==>" + nv21buffer);
//                if (nv21buffer != null) {
//                    long startTime = System.currentTimeMillis();
//                    int cameraW = CameraEngine.getInstance().getCameraInWidth();
//                    int cameraH = CameraEngine.getInstance().getCameraInHeight();
//                    MyLog.d(Config.class, "====>AiFps file bitmap:cameraW" + cameraW);
//                    MyLog.d(Config.class, "====>AiFps file bitmap:cameraH" + cameraH);
////                    mtemp = FFConverter.processNV21ToARGB8888(nv21buffer, cameraW, cameraH,
////                            cameraW,
////                            cameraH);
//                    MyLog.d(Config.class, "====>AiFps file nv21buffer:" + nv21buffer);
                    Bitmap bitmap = new BitMapUtils().bytesToBitmap(mContext, nv21buffer);
//                    Thread.sleep(1000);
//                    MyLog.d(Config.class, "====>AiFps file bitmap:" + bitmap);
                    //保存为 PNG 文件
//                    String filePath = BitmapSaver.saveImage(bitmap);
//                    if (filePath != null) {
//                        MyLog.d(Config.class, "====>AiFps file 图片保存成功:" + filePath);
//                    } else {
//                        MyLog.d(Config.class, "====>AiFps file图片保存失败：");
//                    }
                    TargetBox[] targetBox = handDetectorAPI.detect(bitmap, 0.3f);
//                    MyLog.d(Config.class, "====>AiFps humanActionDetect：" + Arrays.toString(targetBox));
//                    MyLog.d(Config.class, "====>AiFps file handDetectorAPI " + "targetBox:==>" + Arrays.toString(targetBox)+ "detect耗时：" + (System.currentTimeMillis() - startTime));
//                }

            } catch (Exception e) {
                MyLog.d(Config.class, "run onFaceRun：" + e.getMessage());
            }

            if (System.currentTimeMillis() - fpstime > 1000) {
//                MyLog.d(Config.class, "====>AiFps humanActionDetect：" + fpsnums);
                if (sAiListener != null) {
                    sAiListener.onAiDetectorFps(fpsnums);
                }
                fpstime = System.currentTimeMillis();
                fpsnums = 0;
            }
            fpsnums++;

            FaceRect[] faces = getFaces();
            FaceRectHand[] hands = getHands();
            FaceRectBody[] bodys = getBodys();
            try {
                if (mFaceScreen != null) {
                    mFaceScreen.NV21toFile(nv21buffer, faces, bodys);
                }
            } catch (Exception e) {
                MyLog.d(Config.class, "run facescreen error：" + e.getMessage());
            }

            try {
                if (mAttribute != null && AIListener.isEnableAtt()) {
                    mAttribute.NV21toFile(nv21buffer, mtemp, faces, bodys);
                    if (System.currentTimeMillis() - mCurCheckTime < 0
                            || System.currentTimeMillis() - mCurCheckTime >= 1000 / MAX_CHECK_ATTRIBUTE_NUM) {
                        mCurCheckTime = System.currentTimeMillis();
                        mAttribute.reload();
                    }
                }
            } catch (Exception e) {
                MyLog.d(Config.class, "run attribute error：" + e.getMessage());
            }


            try {
                if (mFaceObj != null && AIListener.isEnableObj()) {
                    mFaceObj.NV21toFile(nv21buffer, faces, bodys);
                }
            } catch (Exception e) {
                MyLog.d(Config.class, "run faceobject error：" + e.getMessage());
            }


            try {
                if (mListener != null) {
                    mListener.catchAI(faces, hands, bodys);
                }
            } catch (Exception e) {
                MyLog.d(Config.class, "run catchAI error：" + e.getMessage());
            }

            try {
                if (mFaceMask != null && mFaceMask.isEnable()) {
                    mFaceMask.update(faces, hands, bodys);
                }
            } catch (Exception e) {
                MyLog.d(Config.class, "run FaceMask error：" + e.getMessage());
            }
            try {
                if (mLive2dView != null) {
                    mLive2dView.updateFaces(getFaces());
                }
            } catch (Exception e) {
                MyLog.d(Config.class, "run Live2dView error：" + e.getMessage());
            }

        }
    }


    @Override
    public FaceRect[] getFaces() {
        return mBasic.getFaces();
    }

    @Override
    public FaceRectHand[] getHands() {
        if (mActionBasic != null) {
            return mActionBasic.getHands();
        }
        return mBasic.getHands();
    }

    @Override
    public FaceRectBody[] getBodys() {
        if (mActionBasic != null) {
            return mActionBasic.getBodys();
        }
        return mBasic.getBodys();
    }

    /**
     * 获取具体某个人脸特征点
     */
    @Override
    public FaceRect getFace(int faceid) {
        FaceRect[] mFaces = mBasic.getFaces();
        if (mFaces == null || mFaces.length <= 0)
            return null;
        for (int index = 0; index < mFaces.length; index++) {
            if (mFaces[index] != null && mFaces[index].faceid == faceid && mFaces[index].points != null
                    && mFaces[index].points.length > 0) {
                return mFaces[index];
            }
        }
        return null;
    }

    /**
     * 获得此人脸ID的属性
     */
    @Override
    public AttributeData getAttribute(int mFaceID) {

        if (mAttribute != null) {
            return mAttribute.getAttribute(mFaceID);
        }

        return null;
    }

    /**
     * 获取当前所有属性
     */
    public ArrayList<AttributeData> getAttributes(long spaceT) {
        if (mAttribute != null) {
            return mAttribute.getAttributes(spaceT);
        }
        return new ArrayList<AttributeData>();
    }

    /**
     * 获得关联人ID
     */
    @Override
    public String getPeopleID(int mFaceID) {

        if (mAttribute != null) {
            return mAttribute.getPeopleID(mFaceID);
        }

        return null;
    }

    /**
     * 获得关联人脸地址
     */
    @Override
    public String getPeopleFaceUrl(int mFaceID) {

        if (mAttribute != null) {
            return mAttribute.getPeopleFaceUrl(mFaceID);
        }

        return null;
    }


    /**
     * 获得此人脸ID的离线版对应的FPID
     */
    @Override
    public int getOfflineFpid(int mFaceID) {

        if (mAttribute != null) {
            return mAttribute.getOfflineFpid(mFaceID);
        }
        return -1;
    }

    /**
     * 请求当前人脸截图
     */
    public void requestFaceIDScreenshot(int mFaceID) {

        if (mAttribute != null) {
            mAttribute.requestFaceIDScreenshot(mFaceID);
        }

    }

    /**
     * 请求当前摄像头截图
     */
    public void requestCameraShot() {

        if (mFaceScreen != null) {
            mFaceScreen.requestCameraShot();
        }

    }

    /**
     * 添加文件核对
     */
    public void addFileUploadCheckPeople(int faceid, int fileuploadid) {

        if (mAttribute != null) {
            mAttribute.addFileUploadCheckPeople(faceid, fileuploadid);
        }

    }

    /**
     * 停止人脸扫描（控件隐藏）
     */
    public void stopFaceScan() {
        if (mFaceMask != null) {
            mFaceMask.stopFaceScan();
        }
    }

    /**
     * 暂停人脸扫描（控件不隐藏）
     */
    public void pauseFaceScan() {
        if (mFaceMask != null) {
            mFaceMask.pauseFaceScan();
        }
    }

    /**
     * 恢复人脸扫描
     */
    public void recoveryFaceScan() {
        if (mFaceMask != null) {
            mFaceMask.recoveryFaceScan();
        }
    }

    /**
     * 统筹属性
     */
    public void setDivAtt(int faceid, AttributeData att) {
        if (mFaceMask != null) {
            mFaceMask.setDivAtt(faceid, att);
        }
    }


    /**
     * 背景分割
     */
    public Bitmap getAiSegment(Bitmap bitmap) {

        Bitmap temp = bitmap.copy(Bitmap.Config.ARGB_8888, true);
        MyLog.d(Config.class, "onAiRun wh：" + bitmap.getWidth() + "x" + bitmap.getHeight());
        MyLog.d(Config.class, "onAiRun temp：" + temp.getWidth() + "x" + temp.getHeight());
        Object result = getAiResult(bitmap, false, false, false, true);
        if (result == null) {
            return bitmap;
        }
        STHumanAction st = (STHumanAction) result;
        MyLog.d(Config.class, "onAiRun backGroundScore：" + st.backGroundScore);
        if (st.image == null || st.backGroundScore < FSConfig.getSegmentScore()) {
            //背景分割置信度低
            return bitmap;
        }
        long time = System.currentTimeMillis();
        MyLog.d(Config.class, "onAiRun size：" + st.image.imageData.length + " wh：" + st.image.width + "x" + st.image.height);
        Bitmap src = STUtils.getBitmapForSegment(bitmap, st.image.imageData);
        MyLog.d(Config.class, "onAiRun Bitmap Return Time：" + (System.currentTimeMillis() - time));
        return src;
    }

    /**
     * 运行AI识别，图片流
     */
    public Object getAiResult(Bitmap bitmap, boolean face, boolean hand, boolean body, boolean segment) {
        if (mBasic != null && mBasic instanceof SEHumanAction) {
            return mBasic.onAiRun(bitmap, face, hand, body, segment);
        } else if (mActionBasic != null) {
            return mActionBasic.onAiRun(bitmap, face, hand, body, segment);
        }
        return null;
    }


}
