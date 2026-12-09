#!/usr/bin/env bash
# RTMO MNN demo：检测 + 画框/关键点/骨架，保存到图片
# 用法: ./scripts/rtmo/test_rtmo_mnn.sh <image> [output.jpg]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="${BUILD_DIR:-$ROOT/build_person}"
MNN_LIB="$ROOT/3rdparty/mnn_x86/build"
MNN_CL_LIB="$MNN_LIB/source/backend/opencl"
IMG="${1:?用法: $0 <image> [output.jpg]}"
OUT="${2:-$BUILD/output.jpg}"

export LD_LIBRARY_PATH="$MNN_CL_LIB:$MNN_LIB/express:$MNN_LIB:${LD_LIBRARY_PATH:-}"
exec "$BUILD/bin/rtmo/rtmo_mnn_main" "$IMG" "$OUT"
