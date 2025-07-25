package com.example.posedetect;

public class PoseResult {
    public float x, y, w, h, prob;
    public int[] keypoints;
    public float angleTrunkX;   // 头-躯干重心与地面夹角
    public float angleTrunkY;   // 头-躯干重心与竖直夹角
    public float angleAnkleX;   // 头-脚踝中点与地面夹角
    public float angleAnkleY;   // 头-脚踝中点与竖直夹角
    public float trunkCenterX, trunkCenterY; // 躯干重心
    public float ankleCenterX, ankleCenterY; // 脚踝中点

    public PoseResult(float x, float y, float w, float h, float prob, int[] keypoints,
                      float angleTrunkX, float angleTrunkY, float angleAnkleX, float angleAnkleY,
                      float trunkCenterX, float trunkCenterY, float ankleCenterX, float ankleCenterY) {
        this.x = x; this.y = y; this.w = w; this.h = h; this.prob = prob;
        this.keypoints = keypoints;
        // 躯干角度
        this.angleTrunkX = angleTrunkX;
        this.angleTrunkY = angleTrunkY;
        // 脚踝角度
        this.angleAnkleX = angleAnkleX;
        this.angleAnkleY = angleAnkleY;
        // 躯干重心
        this.trunkCenterX = trunkCenterX;
        this.trunkCenterY = trunkCenterY;
        // 脚踝中点
        this.ankleCenterX = ankleCenterX;
        this.ankleCenterY = ankleCenterY;
    }
}