package com.example.posedetect;

public class PoseDetectExample {
    public static void main(String[] args) {
        // 创建姿态检测API实例
        PoseDetectAPI poseAPI = new PoseDetectAPI();
        
        try {
            // 在初始化前设置参数
            poseAPI.setUseGPU(false);
            
            // 设置补偿机制参数（在初始化前设置）
            poseAPI.setMaxLostFrames(5);        // 设置最大丢失帧数为5帧
            poseAPI.setMaxAngleNanFrames(3);    // 设置最大角度NaN帧数为3帧
            
            // 初始化模型
            boolean initSuccess = poseAPI.init(
                "models/det.param", 
                "models/det.bin", 
                "models/pose.param", 
                "models/pose.bin"
            );
            
            if (!initSuccess) {
                System.out.println("模型初始化失败！");
                return;
            }
            
            // 模拟检测过程
            // 这里应该传入实际的图像数据
            byte[] nv21 = new byte[1920 * 1080 * 3 / 2]; // 示例NV21图像数据
            int width = 1920;
            int height = 1080;
            float detThresh = 0.25f;
            float keypointScoreThresh = 0.1f;
            
            // 执行检测
            PoseResult[] results = poseAPI.nativeDetectAndPoseNV21MainTarget(
                poseAPI.nativePtr, nv21, width, height, detThresh, keypointScoreThresh
            );
            
            // 处理结果
            if (results != null && results.length > 0) {
                PoseResult result = results[0];
                System.out.println("检测到目标: " + result.x + ", " + result.y + ", " + result.w + ", " + result.h);
                
                // 检查角度是否有效
                if (!Float.isNaN(result.angleTrunkX)) {
                    System.out.println("躯干角度X: " + result.angleTrunkX);
                }
                if (!Float.isNaN(result.angleTrunkY)) {
                    System.out.println("躯干角度Y: " + result.angleTrunkY);
                }
                if (!Float.isNaN(result.angleAnkleX)) {
                    System.out.println("脚踝角度X: " + result.angleAnkleX);
                }
                if (!Float.isNaN(result.angleAnkleY)) {
                    System.out.println("脚踝角度Y: " + result.angleAnkleY);
                }
            }
            
        } catch (Exception e) {
            System.err.println("检测过程中发生错误: " + e.getMessage());
            e.printStackTrace();
        } finally {
            // 释放资源
            poseAPI.release();
        }
    }
} 