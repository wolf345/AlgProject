#ifndef MEDIAPIPE_GESTURE_CLASSIFIER_H_
#define MEDIAPIPE_GESTURE_CLASSIFIER_H_

/**
 * @file gesture_classifier.h
 * @brief MediaPipe 预置手势分类（基于 21 关键点几何规则）
 *
 * 支持 MediaPipe Gesture Recognizer 的 8 类 canned gestures：
 * None, Closed_Fist, Open_Palm, Pointing_Up, Thumb_Down, Thumb_Up, Victory, ILoveYou
 */

#include "hand_types.h"

class MpGestureClassifier
{
public:
    /**
     * 根据手部关键点分类预置手势。
     * @param hand 含 21 点与 handedness 的手部结果
     * @param score_threshold 低于此分数时返回 None
     */
    MpGestureResult classify(const MpHandResult &hand, float score_threshold = 0.5f) const;
};

#endif
