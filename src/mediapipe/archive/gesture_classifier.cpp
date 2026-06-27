#include "gesture_classifier.h"

#include <cmath>

namespace {

bool isFingerExtended(const MpHandLandmark *lm, int tip_idx, int pip_idx)
{
    return lm[tip_idx].y < lm[pip_idx].y;
}

bool isThumbExtended(const MpHandLandmark *lm, MpHandedness handedness)
{
    const float tip_x = lm[4].x;
    const float ip_x = lm[3].x;
    if (handedness == MpHandedness::Right)
        return tip_x > ip_x;
    if (handedness == MpHandedness::Left)
        return tip_x < ip_x;
    return std::abs(tip_x - ip_x) > std::abs(lm[4].y - lm[3].y);
}

bool isThumbDown(const MpHandLandmark *lm)
{
    return lm[4].y > lm[2].y && lm[4].y > lm[3].y;
}

struct FingerState
{
    bool thumb = false;
    bool index = false;
    bool middle = false;
    bool ring = false;
    bool pinky = false;
};

FingerState computeFingerState(const MpHandResult &hand)
{
    const MpHandLandmark *lm = hand.landmarks;
    FingerState fs;
    fs.thumb = isThumbExtended(lm, hand.handedness);
    fs.index = isFingerExtended(lm, 8, 6);
    fs.middle = isFingerExtended(lm, 12, 10);
    fs.ring = isFingerExtended(lm, 16, 14);
    fs.pinky = isFingerExtended(lm, 20, 18);
    return fs;
}

int countExtended(const FingerState &fs)
{
    return static_cast<int>(fs.thumb) + static_cast<int>(fs.index) + static_cast<int>(fs.middle) +
           static_cast<int>(fs.ring) + static_cast<int>(fs.pinky);
}

} // namespace

MpGestureResult MpGestureClassifier::classify(const MpHandResult &hand, float score_threshold) const
{
    MpGestureResult out;
    out.hand = hand;
    out.gesture = MpCannedGesture::None;
    out.gesture_score = 0.f;
    out.gesture_name = mpGestureName(MpCannedGesture::None);

    if (hand.score < score_threshold)
        return out;

    const FingerState fs = computeFingerState(hand);
    const int extended = countExtended(fs);

    MpCannedGesture gesture = MpCannedGesture::None;
    float conf = 0.f;

    if (extended == 0)
    {
        gesture = MpCannedGesture::Closed_Fist;
        conf = 0.9f;
    }
    else if (extended == 5)
    {
        gesture = MpCannedGesture::Open_Palm;
        conf = 0.85f;
    }
    else if (fs.index && !fs.middle && !fs.ring && !fs.pinky && !fs.thumb)
    {
        gesture = MpCannedGesture::Pointing_Up;
        conf = 0.8f;
    }
    else if (fs.thumb && !fs.index && !fs.middle && !fs.ring && !fs.pinky)
    {
        if (isThumbDown(hand.landmarks))
        {
            gesture = MpCannedGesture::Thumb_Down;
            conf = 0.75f;
        }
        else
        {
            gesture = MpCannedGesture::Thumb_Up;
            conf = 0.8f;
        }
    }
    else if (fs.index && fs.middle && !fs.ring && !fs.pinky && !fs.thumb)
    {
        gesture = MpCannedGesture::Victory;
        conf = 0.8f;
    }
    else if (fs.thumb && fs.index && fs.pinky && !fs.middle && !fs.ring)
    {
        gesture = MpCannedGesture::ILoveYou;
        conf = 0.75f;
    }

    if (conf >= score_threshold)
    {
        out.gesture = gesture;
        out.gesture_score = conf;
        out.gesture_name = mpGestureName(gesture);
    }

    return out;
}
