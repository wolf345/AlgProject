package com.example.posedetect;

public class PoseResult {
    public float x, y, w, h, prob;
    public int[] keypoints;
    public float angleTrunkX;   // 躯干重心夹角X，与固定点夹角X
    public float angleTrunkY;   // 躯干重心夹角Y，与固定点夹角Y
    public float angleHeadX;    // 头部重心夹角X，与固定点夹角X
    public float angleHeadY;    // 头部重心夹角Y，与固定点夹角Y
    public float trunkCenterX, trunkCenterY; // 躯干重心
    public float headCenterX, headCenterY;   // 头部重心

    public PoseResult(float x, float y, float w, float h, float prob, int[] keypoints,
                      float angleTrunkX, float angleTrunkY, float angleHeadX, float angleHeadY,
                      float trunkCenterX, float trunkCenterY, float headCenterX, float headCenterY) {
        this.x = x; this.y = y; this.w = w; this.h = h; this.prob = prob;
        this.keypoints = keypoints;
        // 躯干角度，与固定点夹角X
        this.angleTrunkX = angleTrunkX;
        // 躯干角度，与固定点夹角Y
        this.angleTrunkY = angleTrunkY;
        // 头部角度，与固定点夹角X
        this.angleHeadX = angleHeadX;
        // 头部角度，与固定点夹角Y
        this.angleHeadY = angleHeadY;
        // 躯干重心X
        this.trunkCenterX = trunkCenterX;
        // 躯干重心Y
        this.trunkCenterY = trunkCenterY;
        // 头部重心X
        this.headCenterX = headCenterX;
        // 头部重心Y
        this.headCenterY = headCenterY;
    }
}