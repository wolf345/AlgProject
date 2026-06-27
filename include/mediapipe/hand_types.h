#ifndef MEDIAPIPE_HAND_TYPES_H_
#define MEDIAPIPE_HAND_TYPES_H_

/**
 * @file hand_types.h
 * @brief MediaPipe 手部关键点与手势识别公共类型
 *
 * 21 点手部骨架定义与 MediaPipe Hands 一致。
 */

#include <opencv2/core/core.hpp>
#include <string>

/** MediaPipe 手部关键点数量 */
static const int MP_HAND_NUM_LANDMARKS = 21;

/**
 * MediaPipe Gesture Recognizer 预置手势类别
 * @see https://developers.google.com/mediapipe/solutions/vision/gesture_recognizer
 */
enum class MpCannedGesture
{
    None = 0,
    Closed_Fist,
    Open_Palm,
    Pointing_Up,
    Thumb_Down,
    Thumb_Up,
    Victory,
    ILoveYou
};

/** 左右手 */
enum class MpHandedness
{
    Unknown = 0,
    Left,
    Right
};

/** 单个手部关键点（原图像素坐标） */
struct MpHandLandmark
{
    float x = 0.f;
    float y = 0.f;
    float z = 0.f;
};

/** 单只手的检测结果 */
struct MpHandResult
{
    MpHandLandmark landmarks[MP_HAND_NUM_LANDMARKS];
    float score = 0.f;
    MpHandedness handedness = MpHandedness::Unknown;
    /** 手部 ROI 四角（原图像素坐标，用于可视化） */
    cv::Point2f hand_roi[4];
};

/** 手势分类结果 */
struct MpGestureResult
{
    MpHandResult hand;
    MpCannedGesture gesture = MpCannedGesture::None;
    float gesture_score = 0.f;
    std::string gesture_name;
};

/** 手势枚举转字符串 */
const char *mpGestureName(MpCannedGesture gesture);

/** 左右手枚举转字符串 */
const char *mpHandednessName(MpHandedness handedness);

#endif
