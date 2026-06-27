#include "mp_result_converter.h"

#include <algorithm>
#include <cstring>

#include "mediapipe/tasks/c/components/containers/category.h"
#include "mediapipe/tasks/c/components/containers/landmark.h"
#include "mediapipe/tasks/c/vision/gesture_recognizer/gesture_recognizer_result.h"

MpCannedGesture mpGestureFromName(const char *name)
{
    if (name == nullptr)
        return MpCannedGesture::None;
    if (std::strcmp(name, "Closed_Fist") == 0)
        return MpCannedGesture::Closed_Fist;
    if (std::strcmp(name, "Open_Palm") == 0)
        return MpCannedGesture::Open_Palm;
    if (std::strcmp(name, "Pointing_Up") == 0)
        return MpCannedGesture::Pointing_Up;
    if (std::strcmp(name, "Thumb_Down") == 0)
        return MpCannedGesture::Thumb_Down;
    if (std::strcmp(name, "Thumb_Up") == 0)
        return MpCannedGesture::Thumb_Up;
    if (std::strcmp(name, "Victory") == 0)
        return MpCannedGesture::Victory;
    if (std::strcmp(name, "ILoveYou") == 0)
        return MpCannedGesture::ILoveYou;
    return MpCannedGesture::None;
}

MpHandedness mpHandednessFromName(const char *name)
{
    if (name == nullptr)
        return MpHandedness::Unknown;
    if (std::strcmp(name, "Left") == 0)
        return MpHandedness::Left;
    if (std::strcmp(name, "Right") == 0)
        return MpHandedness::Right;
    return MpHandedness::Unknown;
}

void mpConvertOfficialResult(const GestureRecognizerResult &src, int img_w, int img_h,
                             std::vector<MpGestureResult> &out)
{
    out.clear();
    if (img_w <= 0 || img_h <= 0)
        return;

    const uint32_t hand_count = src.gestures_count;
    out.reserve(hand_count);

    for (uint32_t i = 0; i < hand_count; ++i)
    {
        MpGestureResult item;

        if (src.gestures != nullptr && src.gestures[i].categories_count > 0)
        {
            const Category &cat = src.gestures[i].categories[0];
            item.gesture_score = cat.score;
            if (cat.category_name != nullptr)
            {
                item.gesture_name.assign(cat.category_name);
                item.gesture = mpGestureFromName(cat.category_name);
            }
            else
            {
                item.gesture_name = "None";
                item.gesture = MpCannedGesture::None;
            }
        }

        if (src.handedness != nullptr && i < src.handedness_count &&
            src.handedness[i].categories_count > 0)
        {
            item.hand.handedness =
                mpHandednessFromName(src.handedness[i].categories[0].category_name);
            item.hand.score = src.handedness[i].categories[0].score;
        }

        if (src.hand_landmarks != nullptr && i < src.hand_landmarks_count)
        {
            const NormalizedLandmarks &nl = src.hand_landmarks[i];
            const uint32_t lm_count =
                std::min(nl.landmarks_count, static_cast<uint32_t>(MP_HAND_NUM_LANDMARKS));

            float min_x = 1.f;
            float min_y = 1.f;
            float max_x = 0.f;
            float max_y = 0.f;

            for (uint32_t j = 0; j < lm_count; ++j)
            {
                const NormalizedLandmark &lm = nl.landmarks[j];
                item.hand.landmarks[j].x = lm.x * static_cast<float>(img_w);
                item.hand.landmarks[j].y = lm.y * static_cast<float>(img_h);
                item.hand.landmarks[j].z = lm.z;

                min_x = std::min(min_x, lm.x);
                min_y = std::min(min_y, lm.y);
                max_x = std::max(max_x, lm.x);
                max_y = std::max(max_y, lm.y);
            }

            item.hand.hand_roi[0] = cv::Point2f(min_x * img_w, min_y * img_h);
            item.hand.hand_roi[1] = cv::Point2f(max_x * img_w, min_y * img_h);
            item.hand.hand_roi[2] = cv::Point2f(max_x * img_w, max_y * img_h);
            item.hand.hand_roi[3] = cv::Point2f(min_x * img_w, max_y * img_h);
        }

        out.push_back(item);
    }
}
