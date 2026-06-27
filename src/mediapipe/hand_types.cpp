#include "hand_types.h"

const char *mpGestureName(MpCannedGesture gesture)
{
    switch (gesture)
    {
    case MpCannedGesture::None:
        return "None";
    case MpCannedGesture::Closed_Fist:
        return "Closed_Fist";
    case MpCannedGesture::Open_Palm:
        return "Open_Palm";
    case MpCannedGesture::Pointing_Up:
        return "Pointing_Up";
    case MpCannedGesture::Thumb_Down:
        return "Thumb_Down";
    case MpCannedGesture::Thumb_Up:
        return "Thumb_Up";
    case MpCannedGesture::Victory:
        return "Victory";
    case MpCannedGesture::ILoveYou:
        return "ILoveYou";
    default:
        return "None";
    }
}

const char *mpHandednessName(MpHandedness handedness)
{
    switch (handedness)
    {
    case MpHandedness::Left:
        return "Left";
    case MpHandedness::Right:
        return "Right";
    default:
        return "Unknown";
    }
}
