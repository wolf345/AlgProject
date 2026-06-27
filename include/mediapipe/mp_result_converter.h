#ifndef MEDIAPIPE_MP_RESULT_CONVERTER_H_
#define MEDIAPIPE_MP_RESULT_CONVERTER_H_

#include <vector>

#include "hand_types.h"

struct GestureRecognizerResult;

MpCannedGesture mpGestureFromName(const char *name);
MpHandedness mpHandednessFromName(const char *name);

void mpConvertOfficialResult(const GestureRecognizerResult &src, int img_w, int img_h,
                             std::vector<MpGestureResult> &out);

#endif
