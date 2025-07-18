package com.example.posedetect;

public class PoseResult {
    public float x, y, w, h, score;
    public int[] keypoints; // [x1, y1, x2, y2, ...]
    public PoseResult(float x, float y, float w, float h, float score, int[] keypoints) {
        this.x = x; this.y = y; this.w = w; this.h = h; this.score = score; this.keypoints = keypoints;
    }
}