package com.example.posedetect;

public class PoseDetectMultiTargetExample {
    public static void main(String[] args) {
        // 创建姿态检测API实例
        PoseDetectAPI poseAPI = new PoseDetectAPI();
        
        try {
            // 在初始化前设置参数
            poseAPI.setUseGPU(false);
            
            // 设置补偿机制参数（在初始化前设置）
            poseAPI.setMaxLostFrames(5);        // 设置最大丢失帧数为5帧
            poseAPI.setMaxAngleNanFrames(3);    // 设置最大角度NaN帧数为3帧
            poseAPI.setMaxPersonAreaRatio(0.8f); // 设置最大面积占比为0.8
            poseAPI.setGravityJumpThreshold(50.0f); // 设置重心跳变阈值为50像素
            poseAPI.setMaxConsecutiveJumps(10); // 设置最大连续跳变次数为10
            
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
            
            System.out.println("=== 多目标检测测试 ===");
            
            // 模拟检测过程
            // 这里应该传入实际的图像数据
            byte[] nv21 = new byte[1920 * 1080 * 3 / 2]; // 示例NV21图像数据
            int width = 1920;
            int height = 1080;
            
            // 测试用例1：选择前3个目标，对所有目标进行姿态检测，使用综合评分排序
            System.out.println("\n--- 测试用例1：选择前3个目标，对所有目标进行姿态检测 ---");
            poseAPI.setMultiTargetTopN(3);
            poseAPI.setMultiTargetSelectedTarget(-1);
            poseAPI.setMultiTargetUseAreaSort(false);
            poseAPI.setMultiTargetFixedPoint(960.0f, 540.0f);
            poseAPI.setMultiTargetDetThresh(0.25f);
            poseAPI.setMultiTargetKeypointScoreThresh(0.1f);
            poseAPI.setMultiTargetRotation(1); // 90°旋转
            PoseResult[] results1 = poseAPI.detectAndPoseNV21MultiTarget(
                nv21, width, height
            );
            
            if (results1 != null && results1.length > 0) {
                System.out.println("检测到 " + results1.length + " 个目标");
                for (int i = 0; i < results1.length; i++) {
                    PoseResult result = results1[i];
                    System.out.println("目标 " + (i + 1) + ":");
                    System.out.println("  检测框: (" + result.x + ", " + result.y + ", " + result.w + ", " + result.h + ")");
                    System.out.println("  置信度: " + result.prob);
                    System.out.println("  关键点数量: " + result.keypoints.length / 2);
                    System.out.println("  躯干重心: (" + result.trunkCenterX + ", " + result.trunkCenterY + ")");
                    System.out.println("  头部重心: (" + result.headCenterX + ", " + result.headCenterY + ")");
                    
                    // 检查角度是否有效
                    if (!Float.isNaN(result.angleTrunkX)) {
                        System.out.println("  躯干角度X: " + result.angleTrunkX);
                    }
                    if (!Float.isNaN(result.angleTrunkY)) {
                        System.out.println("  躯干角度Y: " + result.angleTrunkY);
                    }
                    if (!Float.isNaN(result.angleHeadX)) {
                        System.out.println("  头部角度X: " + result.angleHeadX);
                    }
                    if (!Float.isNaN(result.angleHeadY)) {
                        System.out.println("  头部角度Y: " + result.angleHeadY);
                    }
                }
            } else {
                System.out.println("未检测到目标");
            }
            
            // 测试用例2：选择前2个目标，只对第1个目标进行姿态检测，使用面积排序
            System.out.println("\n--- 测试用例2：选择前2个目标，只对第1个目标进行姿态检测 ---");
            poseAPI.setMultiTargetTopN(2);
            poseAPI.setMultiTargetSelectedTarget(0);
            poseAPI.setMultiTargetUseAreaSort(true);
            poseAPI.setMultiTargetFixedPoint(480.0f, 270.0f);
            poseAPI.setMultiTargetDetThresh(0.3f);
            poseAPI.setMultiTargetKeypointScoreThresh(0.15f);
            poseAPI.setMultiTargetRotation(0); // 0°旋转（不旋转）
            PoseResult[] results2 = poseAPI.detectAndPoseNV21MultiTarget(
                nv21, width, height
            );
            
            if (results2 != null && results2.length > 0) {
                System.out.println("检测到 " + results2.length + " 个目标");
                for (int i = 0; i < results2.length; i++) {
                    PoseResult result = results2[i];
                    System.out.println("目标 " + (i + 1) + ":");
                    System.out.println("  检测框: (" + result.x + ", " + result.y + ", " + result.w + ", " + result.h + ")");
                    System.out.println("  置信度: " + result.prob);
                    System.out.println("  关键点数量: " + result.keypoints.length / 2);
                    
                    // 检查是否进行了姿态检测
                    if (result.keypoints.length > 0) {
                        System.out.println("  ✓ 已进行姿态检测");
                    } else {
                        System.out.println("  ✗ 未进行姿态检测");
                    }
                }
            } else {
                System.out.println("未检测到目标");
            }
            
            // 测试用例3：选择所有目标，对所有目标进行姿态检测，使用综合评分排序
            System.out.println("\n--- 测试用例3：选择所有目标，对所有目标进行姿态检测 ---");
            poseAPI.setMultiTargetTopN(-1);
            poseAPI.setMultiTargetSelectedTarget(-1);
            poseAPI.setMultiTargetUseAreaSort(false);
            poseAPI.setMultiTargetFixedPoint(1920.0f, 1080.0f);
            poseAPI.setMultiTargetDetThresh(0.2f);
            poseAPI.setMultiTargetKeypointScoreThresh(0.05f);
            poseAPI.setMultiTargetRotation(2); // 180°旋转
            PoseResult[] results3 = poseAPI.detectAndPoseNV21MultiTarget(
                nv21, width, height
            );
            
            if (results3 != null && results3.length > 0) {
                System.out.println("检测到 " + results3.length + " 个目标");
                for (int i = 0; i < results3.length; i++) {
                    PoseResult result = results3[i];
                    System.out.println("目标 " + (i + 1) + ":");
                    System.out.println("  检测框: (" + result.x + ", " + result.y + ", " + result.w + ", " + result.h + ")");
                    System.out.println("  置信度: " + result.prob);
                    System.out.println("  关键点数量: " + result.keypoints.length / 2);
                }
            } else {
                System.out.println("未检测到目标");
            }
            
            // 测试用例4：选择前5个目标，只对第2个目标进行姿态检测，使用面积排序
            System.out.println("\n--- 测试用例4：选择前5个目标，只对第2个目标进行姿态检测 ---");
            poseAPI.setMultiTargetTopN(5);
            poseAPI.setMultiTargetSelectedTarget(1);
            poseAPI.setMultiTargetUseAreaSort(true);
            poseAPI.setMultiTargetFixedPoint(0.0f, 0.0f);
            poseAPI.setMultiTargetDetThresh(0.35f);
            poseAPI.setMultiTargetKeypointScoreThresh(0.2f);
            poseAPI.setMultiTargetRotation(3); // 270°旋转
            PoseResult[] results4 = poseAPI.detectAndPoseNV21MultiTarget(
                nv21, width, height
            );
            
            if (results4 != null && results4.length > 0) {
                System.out.println("检测到 " + results4.length + " 个目标");
                for (int i = 0; i < results4.length; i++) {
                    PoseResult result = results4[i];
                    System.out.println("目标 " + (i + 1) + ":");
                    System.out.println("  检测框: (" + result.x + ", " + result.y + ", " + result.w + ", " + result.h + ")");
                    System.out.println("  置信度: " + result.prob);
                    System.out.println("  关键点数量: " + result.keypoints.length / 2);
                    
                    // 检查是否进行了姿态检测
                    if (result.keypoints.length > 0) {
                        System.out.println("  ✓ 已进行姿态检测");
                    } else {
                        System.out.println("  ✗ 未进行姿态检测");
                    }
                }
            } else {
                System.out.println("未检测到目标");
            }
            
            System.out.println("\n=== 测试完成 ===");
            
        } catch (Exception e) {
            System.err.println("检测过程中发生错误: " + e.getMessage());
            e.printStackTrace();
        } finally {
            // 释放资源
            poseAPI.release();
        }
    }
} 