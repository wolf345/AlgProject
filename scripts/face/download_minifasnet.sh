#!/usr/bin/env bash
# 下载 Silent-Face-Anti-Spoofing APK 的两路 ncnn 活体模型到 models/face/
# model_1 = MiniFASNetV2，scale 2.7；model_2 = MiniFASNetV1SE，scale 4.0
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="$ROOT/models/face"
BASE="https://cdn.jsdelivr.net/gh/minivision-ai/Silent-Face-Anti-Spoofing-APK@master/engine/src/main/assets/live"
mkdir -p "$DEST"

curl --max-time 60 -fL -o "$DEST/minifasnetv2.param" "$BASE/model_1.param"
curl --max-time 60 -fL -o "$DEST/minifasnetv2.bin" "$BASE/model_1.bin"
curl --max-time 60 -fL -o "$DEST/minifasnetv1se.param" "$BASE/model_2.param"
curl --max-time 60 -fL -o "$DEST/minifasnetv1se.bin" "$BASE/model_2.bin"
ls -lh "$DEST"/minifasnetv2.* "$DEST"/minifasnetv1se.*
